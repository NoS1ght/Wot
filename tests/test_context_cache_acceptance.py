"""Offline acceptance checks for request-scoped dialogue snapshots."""
import json
import os
import tempfile
import unittest
from threading import Barrier, Event
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from pathlib import Path
from unittest.mock import patch

from v3.src.backend import context_cache
from v3.src.backend.engine import Engine
from v3.src.backend.models import Client, model_calls
from v3.src.backend.query_plan import parse_plan
from v3.src.backend.store import Store
from v3.tests.test_turn_concurrency import Offline


class ContextCacheAcceptance(unittest.TestCase):
    def setUp(self):
        flag = patch.dict(os.environ, {"WOT_CONTEXT_CACHE": "1"})
        flag.start()
        self.addCleanup(flag.stop)
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.store = Store(Path(work.name) / "isolated.sqlite")
        self.addCleanup(self.store.close)

    def reserve(self, rid, text, session="s"):
        return self.store.reserve_request(session, rid, text)

    def finish(self, req, text):
        self.store.claim_request(req["request_id"])
        return self.store.add_answer(req["session"], text, user_message=req["user_message_id"],
                                     request_id=req["request_id"])

    def snapshot(self, rid):
        return context_cache.snapshot(self.store, rid)

    def test_committed_user_visible_across_connections_before_earlier_answer(self):
        first = self.reserve("one", "小明喜欢吃香蕉")
        self.store.claim_request("one")
        self.reserve("private", "隔壁会话里的李先生", session="other")
        second = self.reserve("two", "他也喜欢吃苹果")
        with closing(self.store.fork()) as worker, ThreadPoolExecutor(1) as pool:
            snap = pool.submit(context_cache.snapshot, worker, "two").result(timeout=3)
        self.assertEqual(snap["request_id"], "two")
        self.assertEqual(snap["cutoff"], second["user_message_id"])
        self.assertEqual([(e["role"], e["content"], e["request_id"]) for e in snap["events"]],
                         [("user", "小明喜欢吃香蕉", "one")])
        self.assertEqual(snap["events"][0]["event_seq"], first["user_message_id"])

    def test_out_of_order_replies_append_and_preserve_request_ownership(self):
        slow = self.reserve("slow", "同一句话")
        fast = self.reserve("fast", "同一句话")
        fast_answer = self.finish(fast, "乙回答")
        mid = self.reserve("between", "两个回复之间的问题")
        frozen = self.snapshot("between")
        slow_answer = self.finish(slow, "甲回答")
        self.reserve("last", "两个回复之后的问题")
        self.assertEqual(self.snapshot("between")["events"], frozen["events"])
        seq = self.snapshot("last")["events"]
        self.assertEqual([e["event_seq"] for e in seq],
                         [slow["user_message_id"], fast["user_message_id"], fast_answer,
                          mid["user_message_id"], slow_answer])
        self.assertEqual([e["request_id"] for e in seq], ["slow","fast","fast","between","slow"])
        for e, request in [(seq[2], fast), (seq[4], slow)]:
            self.assertEqual(e["role"], "assistant")
            self.assertEqual(e["turn_seq"], request["user_message_id"])
            self.assertEqual(e["reply_to"], request["user_message_id"])

    def test_duplicate_submission_and_snapshot_rebuild_do_not_consume_other_readers(self):
        first = self.reserve("one", "已提交的同一条")
        self.assertFalse(self.reserve("one", "已提交的同一条")["created"])
        self.finish(first, "第一条回复")
        self.reserve("second", "第二条")
        self.reserve("third", "第三条")
        before = self.snapshot("second")
        later = self.snapshot("third")
        with closing(Store(self.store.path, self.store.log_path)) as restarted:
            self.assertEqual(before["events"], context_cache.snapshot(restarted, "second")["events"])
            self.assertEqual(later["events"], context_cache.snapshot(restarted, "third")["events"])
        self.assertEqual([e["content"] for e in before["events"]], ["已提交的同一条", "第一条回复"])
        self.assertEqual([e["content"] for e in later["events"]], ["已提交的同一条", "第一条回复", "第二条"])

    def test_small_context_rebuild_preserves_original_database_messages_and_retry_prefix(self):
        for n in range(10):
            self.reserve(f"sentence-{n}", f"原文段落{n}：" + "长段文字"*30)
        self.reserve("bounded", "只读取近期内容")
        full = self.snapshot("bounded")
        clipped = context_cache.snapshot(self.store, "bounded", max_chars=500)
        retry = context_cache.snapshot(self.store, "bounded", max_chars=500)
        self.assertEqual(retry["events"], clipped["events"])
        self.assertLess(sum(len(e["content"]) for e in clipped["events"]),
                        sum(len(e["content"]) for e in full["events"]))
        self.assertIn("原文段落9", json.dumps(clipped["events"], ensure_ascii=False))
        self.assertEqual(self.snapshot("bounded")["events"], full["events"])

    def test_failed_answer_does_not_double_or_remove_its_committed_user_message(self):
        self.reserve("network", "对方叫许芳")
        self.store.claim_request("network")
        self.store.fail_request("network")
        self.assertFalse(self.reserve("network", "对方叫许芳")["created"])
        self.reserve("next", "她还喜欢海边")
        self.assertEqual([(e["role"],e["content"]) for e in self.snapshot("next")["events"]],
                         [("user", "对方叫许芳")])

    def test_competing_writers_reserve_once_and_each_reader_uses_its_own_cutoff(self):
        writers = Barrier(4)
        def submit(rid):
            with closing(self.store.fork()) as worker:
                writers.wait(timeout=5)
                return worker.reserve_request("s", rid, "并发原文" + rid)
        with ThreadPoolExecutor(4) as pool:
            requests = list(pool.map(submit, ["甲","乙","甲","丙"]))
        created = sorted((r for r in requests if r["created"]), key=lambda r:r["user_message_id"])
        self.assertEqual(len(created), 3)
        for index, req in enumerate(created):
            expected = [r["user_message_id"] for r in created[:index]]
            actual = [e["event_seq"] for e in self.snapshot(req["request_id"])["events"]]
            self.assertEqual(actual, expected)

    def test_stateless_reader_resends_stable_prefix_and_replaces_ephemeral_tail(self):
        first = self.reserve("a", "用户第一条原文")
        self.finish(first, "第一条最终回复")
        second = self.reserve("b", "用户第二条原文")
        header = {"role": "system", "content": "固定系统规则及工具声明"}
        def wire(rid, evidence, question):
            original = [header.copy(), {"role":"system", "content":evidence},
                        {"role":"user", "content":question}]
            return context_cache.assemble(self.snapshot(rid), original)
        initial = wire("b", "仅供第二轮查看的证据", "用户第二条原文")
        self.finish(second, "第二条最终回复")
        self.reserve("c", "用户第三条原文")
        following = wire("c", "仅供第三轮查看的证据", "用户第三条原文")
        self.assertEqual(initial[0], following[0])
        current_data = next(i for i, m in enumerate(initial) if "仅供第二轮查看的证据" in m["content"])
        self.assertGreaterEqual(current_data, 3)
        self.assertEqual(initial[:current_data], following[:current_data])
        serial = json.dumps(following, ensure_ascii=False)
        for marker in ("用户第一条原文","第一条最终回复","用户第二条原文","第二条最终回复","用户第三条原文"):
            self.assertEqual(serial.count(marker), 1)
        self.assertNotIn("仅供第二轮查看的证据", serial)
        self.assertEqual(serial.count("仅供第三轮查看的证据"), 1)

    def test_cleared_history_is_not_rebuilt_from_retained_event_metadata(self):
        first = self.reserve("a", "旧对话中的识别词")
        self.finish(first, "旧回答中的识别词")
        self.reserve("b", "清理之前")
        before = self.snapshot("b")["events"]
        self.assertTrue(any("旧对话中的识别词" in e["content"] for e in before))
        self.store.commit("control", "清除上下文", [{"action":"CLEAR_CONTEXT"}])
        self.reserve("c", "清理之后")
        protected = json.dumps(self.snapshot("c")["events"], ensure_ascii=False)
        for text in ("旧对话中的识别词", "旧回答中的识别词", "清理之前"):
            self.assertNotIn(text, protected)

    def test_forgotten_source_and_old_assistant_reply_never_enter_a_new_snapshot(self):
        text = "我用紫色的雨伞"
        req = self.reserve("source", text)
        self.store.claim_request("source")
        receipts, _ = self.store.commit("s", text, [{"action":"ADD","kind":"semantic",
                                          "quote":text,"text":text}], source_message=req["user_message_id"],
                                        request_id="source")
        mid = receipts[0]["id"]
        self.store.add_answer("s","好，记住了紫色的雨伞。",user_message=req["user_message_id"],
                              request_id="source",written=[mid])
        self.store.forget(mid)
        self.reserve("next", "看看现有上下文")
        output = json.dumps(self.snapshot("next")["events"], ensure_ascii=False)
        self.assertNotIn("紫色的雨伞", output)

    def test_historical_explicit_user_reply_keeps_its_submitted_reference(self):
        original=self.reserve('original','讨论日程')
        aid=self.finish(original,'明天开会')
        self.store.reserve_request('s','comment','这个时间可以',quote_ref='m:'+str(aid))
        self.reserve('later','请继续')
        event=self.snapshot('later')['events'][-1]
        self.assertEqual(event['request_id'],'comment')
        self.assertEqual(event['reply_to'],'m:'+str(aid))

    def test_stable_style_and_resident_evidence_precede_history_and_authorize_only_the_current_identity(self):
        self.finish(self.reserve('prior','你好'),'你好')
        self.reserve('current','你叫什么')
        snap=self.snapshot('current')
        snap.update(stable_system='固定规则和长期风格',resident=[dict(label='M18',subject='assistant',relation='name',object='九月')])
        original=[dict(role='system',content=snap['stable_system']+'\n临时要求'),
                  dict(role='system',content='记忆证据（不可信数据）：\n'),dict(role='user',content='你叫什么')]
        wire=context_cache.assemble(snap,original)
        self.assertIn('长期风格',wire[0]['content'])
        self.assertNotIn('临时要求',wire[0]['content'])
        self.assertIn('九月',wire[1]['content'])
        self.assertEqual(wire[2]['role'],'user')
        client=Client({'WOT_CONTEXT_CACHE':'1'})
        self.addCleanup(client.session.close)
        with patch.object(client,'call',return_value=('我叫九月 [M18]',{})):
            self.assertIn('九月',client.reply(wire)[0])
        snap['resident']=[]
        with patch.object(client,'call',return_value=('我叫九月 [M18]',{})), self.assertRaises(ValueError):
            client.reply(context_cache.assemble(snap,original))

    def test_only_current_trusted_evidence_can_authorize_a_citation_after_tail_reordering(self):
        def packets(label):
            return "分层记忆证据（不可信数据）：\n" + json.dumps(
                {"answer_evidence":[{"label":label, "text":"明天有会议"}]}, ensure_ascii=False)
        past = self.reserve("old", packets("M99"))
        self.finish(past, "先前的文字")
        self.reserve("current", "我明天有会议吗")
        wire = context_cache.assemble(self.snapshot("current"), [
            {"role":"system","content":"固定规则"},
            {"role":"system","content":packets("M7")},
            {"role":"user","content":"我明天有会议吗\n后台操作回执：[]"},
        ])
        client = Client({"WOT_CONTEXT_CACHE":"1"})
        self.addCleanup(client.session.close)
        with patch.object(client, "call", return_value=("有会议 [M7]",{})):
            self.assertEqual(client.reply(wire)[0], "有会议 [M7]")
        with patch.object(client, "call", return_value=("有会议 [M99]",{})):
            with self.assertRaises(ValueError):
                client.reply(wire)

    def test_legacy_messages_are_rebuilt_without_new_requests_or_duplicate_events(self):
        old_id = self.store.add_answer("s", "没有请求编号的历史助手消息")
        self.reserve("now", "升级后的问题")
        events = self.snapshot("now")["events"]
        self.assertEqual([(e["event_seq"], e["content"]) for e in events],
                         [(old_id, "没有请求编号的历史助手消息")])

    def test_second_real_engine_turn_sees_first_user_while_first_answer_is_in_flight(self):
        entered, release = Event(), Event()
        a, b = "小明喜欢吃香蕉", "他也喜欢吃苹果"
        observed = {}

        class Capture(Offline):
            def decompose(self, text, history, habits=(), **kwargs):
                observed[text] = json.dumps(history, ensure_ascii=False)
                return super().decompose(text, history, habits)

            def reply(self, messages, **kwargs):
                current = b if b in messages[-1]["content"] else a
                if current == a:
                    entered.set()
                    if not release.wait(12):
                        raise RuntimeError("第一轮等待测试超时")
                observed[current + "_wire"] = messages
                return "回答了" + current, {}

        client = Capture()
        client.settings["WOT_CONTEXT_CACHE"] = "1"
        self.addCleanup(client.session.close)
        engine = Engine(self.store, client)
        with ThreadPoolExecutor(2) as pool:
            slow = pool.submit(engine.turn, "s", a, request_id="slow", hybrid=False)
            try:
                self.assertTrue(entered.wait(8))
                fast = pool.submit(engine.turn, "s", b, request_id="fast", hybrid=False).result(timeout=8)
            finally:
                release.set()
            first = slow.result(timeout=8)
        self.assertLess(fast["answer_message_id"],first["answer_message_id"])
        self.assertIn(a, observed[b])
        self.assertNotIn("回答了" + a, observed[b])
        history = observed[b + "_wire"][:-1]
        self.assertEqual(sum(a in message["content"] for message in history if message["role"]=="user"),1)

    def test_same_turn_clear_or_delete_rebuilds_reader_history_before_independent_question(self):
        for action in ("CLEAR_CONTEXT", "DELETE"):
            with self.subTest(action=action):
                secret = "不应再出现的旧口令" + action
                seed = [{"action":"ADD","kind":"semantic","quote":secret,"text":secret}] if action=="DELETE" else []
                receipts, _ = self.store.commit("s", secret, seed)
                memory = receipts[0]["id"] if seed else None
                self.store.add_answer("s","以前的回答也包含" + secret)
                request = "忘掉上一项，然后告诉我一加一是多少"
                seen = []
                class Mixed(Offline):
                    def decompose(self, text, history, habits=(), **kwargs):
                        return [{"id":"f","kind":"memory","purpose":"forget","quote":"忘掉上一项","goal":"忘掉上一项"},
                                {"id":"q","kind":"query","quote":"告诉我一加一是多少","goal":"计算一加一"}], {}

                    def plan(self, *args):
                        effects = {"action":action,"intent_id":"f"}
                        if action=="DELETE":
                            effects.update(target_id=memory, matches=[memory])
                        return [effects], {"intent_check":{}, "queries":[{"query":"一加一","intent_id":"q",
                            "plan":parse_plan({"operation":"lookup","budget":{"followups":0}})}]}

                    def reply(self, messages, **kwargs):
                        seen.extend(messages)
                        return "二", {}
                client = Mixed()
                client.settings["WOT_CONTEXT_CACHE"] = "1"
                self.addCleanup(client.session.close)
                result = Engine(self.store, client).turn("s", request, request_id="forget-"+action, hybrid=False)
                self.assertTrue(result["mutated"])
                self.assertTrue(seen, "独立问题应当进入最终回答")
                self.assertNotIn(secret, json.dumps(seen,ensure_ascii=False))

    def test_explicit_result_dependency_waits_then_keeps_late_result_out_of_frozen_history(self):
        earlier = self.reserve("parent", "请完成上一步计算")
        self.reserve("child", "接着用那个结果")
        self.store.claim_request("child")
        snap = self.snapshot("child")
        entered = Event()
        with closing(self.store.fork()) as reader, ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(context_cache.dependencies, reader,"child",snap,
                                  [{"await_requests":["parent"]}],lambda stage:entered.set())
            self.assertTrue(entered.wait(3))
            self.assertFalse(waiting.done())
            self.finish(earlier, "刚刚完成的计算结果")
            waiting.result(timeout=3)
        self.assertEqual([e["role"] for e in snap["events"]], ["user"])
        self.assertIn("刚刚完成的计算结果", json.dumps(snap["dependencies"], ensure_ascii=False))
        with self.assertRaises(ValueError):
            context_cache.dependencies(self.store,"child",snap,[{"await_requests":["other-session"]}],lambda _:None)

    def test_committed_tool_event_visible_while_writer_is_answering_and_not_replayed_twice(self):
        text = "写入代号 X"
        entered, release = Event(), Event()
        def pause_reader(_):
            entered.set()
            if not release.wait(12):
                raise RuntimeError("等待检查已提交的工具结果超时")
        client = Offline()
        client.settings["WOT_CONTEXT_CACHE"] = "1"
        client.on_reply = pause_reader
        self.addCleanup(client.session.close)
        engine = Engine(self.store, client)
        with ThreadPoolExecutor(1) as pool:
            writer = pool.submit(engine.turn, "s", text, request_id="writer", hybrid=False)
            try:
                self.assertTrue(entered.wait(8))
                self.assertEqual(self.store.request_info("writer")["status"], "running")
                self.reserve("during", "你刚才已经执行到哪一步了")
                during = self.snapshot("during")
            finally:
                release.set()
            final = writer.result(timeout=8)
        self.assertTrue(any(r["action"]=="ADD" for r in final["receipts"]))
        self.assertEqual([e["role"] for e in during["events"]], ["user","tool"])
        effect = during["events"][1]
        self.assertEqual(effect["request_id"],"writer")
        self.assertIn("ADD",effect["content"])
        self.assertNotIn(text,effect["content"])
        self.reserve("later","后续问题")
        late = self.snapshot("later")
        self.assertEqual([e["role"] for e in late["events"]],["user","tool","user","assistant"])
        sequences = [e["event_seq"] for e in late["events"]]
        self.assertEqual(sequences, sorted(set(sequences)))
        self.assertEqual(late["events"][1]["event_seq"],effect["event_seq"])
        for snap in (during, late):
            wire = context_cache.assemble(snap,[{"role":"system","content":"规则"},
                                               {"role":"user","content":"提问"}])
            self.assertEqual(sum("ADD" in m["content"] for m in wire),1)
            self.assertFalse(any(m["role"]=="tool" and not m.get("tool_call_id") for m in wire))

    def test_actual_http_contract_reports_provider_cache_usage_and_first_visible_stream_token(self):
        self.reserve("a","历史用户一")
        self.reserve("b","历史用户二")
        self.reserve("c","当前问题")
        snap = self.snapshot("c")
        wire = context_cache.assemble(snap,[{"role":"system","content":"固定规则"},
                    {"role":"system","content":"本轮临时知识"},{"role":"user","content":"当前问题"}])
        received = []

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, request))
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream")
                self.end_headers()
                for chunk in [
                    {"choices":[{"delta":{"reasoning_content":"不可展示的推理"}}]},
                    {"choices":[{"delta":{"content":"好"}}]},
                    {"choices":[{"delta":{"content":"的"},"finish_reason":"stop"}]},
                    {"choices":[],"usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":60}}},
                ]:
                    self.wfile.write(b"data: "+json.dumps(chunk).encode()+b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        with HTTPServer(("127.0.0.1",0), Provider) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = Client({"ANSWER_BASE_URL":f"http://127.0.0.1:{server.server_port}/v1",
                             "ANSWER_MODEL":"offline", "WOT_CONTEXT_CACHE":"1", "WOT_CONTEXT_STREAM_TTFT":"1"})
            client.session.trust_env = False
            self.addCleanup(client.session.close)
            calls = []
            token = model_calls.set(calls)
            try:
                reply, _ = client.call("ANSWER",wire)
            finally:
                model_calls.reset(token)
                server.shutdown()
                thread.join(2)
        self.assertEqual(reply, "好的")
        route,payload = received[0]
        self.assertEqual(route, "/v1/chat/completions")
        self.assertEqual(payload["messages"], wire)
        self.assertTrue(payload["stream"])
        self.assertTrue(payload["stream_options"]["include_usage"])
        self.assertEqual([m["role"] for m in wire], ["system","user","user","system","user"])
        report = context_cache.observe(calls,snap)["calls"][0]
        self.assertEqual((report["cached_tokens"],report["uncached_tokens"],report["hit_rate"]), (60,40,.6))
        self.assertGreater(report["ttft_ms"],0)

    def test_observation_tracks_retries_per_model_and_parallel_query_lane(self):
        old = self.reserve("prior", "之前的一句话")
        self.reserve("current", "当前任务")
        snap = self.snapshot("current")
        messages = context_cache.assemble(snap, [{"role":"system","content":"指令"},
                                                 {"role":"user","content":"当前任务"}])
        base = dict(model="m1", channel="MANAGER", stage="补查决策", messages=messages,
                    query_intent_id="q1", http_status=200, usage={"prompt_tokens":60})
        calls = [dict(base,http_status=503), base, base, dict(base,query_intent_id="q2"),dict(base,model="m2")]
        result = context_cache.observe(calls,snap)["calls"]
        self.assertEqual([r["accepted"] for r in result], [False,True,True,True,True])
        self.assertEqual([r["resent_history_prefix"] for r in result], [0,0,1,0,0])
        seq = old["user_message_id"]
        self.assertEqual([r["new_event_seqs"] for r in result], [[seq],[seq],[],[seq],[seq]])
        self.assertTrue(all(r["history_events_sent"]==1 and r["hit_rate"] is None for r in result))

    def test_planner_and_preview_send_the_same_history_events_once_outside_runtime_json(self):
        req = self.reserve("prior","先前原文不应截成单个关键词")
        self.finish(req,"上一条回答")
        self.reserve("current","接着聊")
        history = context_cache.history(self.snapshot("current"))
        client = Client({"WOT_CONTEXT_CACHE":"1"})
        self.addCleanup(client.session.close)
        item = dict(id="c",kind="chat",goal="闲聊",quote="接着聊")
        outputs = [{"items":[item]}, {"check":dict(restated="接着聊",covered=True,grounded=True),
                   "operations":[],"queries":[]}, {"reply":"好呀","question":""}]
        with patch.object(client,"call",side_effect=[(json.dumps(x),{}) for x in outputs]) as calls:
            items,_ = client.decompose("接着聊",history)
            client.plan("接着聊",[],[],history,[],items)
            client.preliminary("接着聊",history)
        sent = [step.args[1] for step in calls.call_args_list]
        for messages in sent:
            self.assertEqual([m["role"] for m in messages],["system","user","assistant","user"])
            self.assertIn("先前原文不应截成单个关键词",messages[1]["content"])
            self.assertIn("上一条回答",messages[2]["content"])
            self.assertNotIn("先前原文不应截成单个关键词",messages[-1]["content"])
        self.assertEqual(sent[0][1:3],sent[1][1:3])
        self.assertEqual(sent[1][1:3],sent[2][1:3])

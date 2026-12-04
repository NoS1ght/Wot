"""Offline contracts for the optional foreground router and idle memory worker."""
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v3.src.backend import async_memory, relation_catalog, write_jobs
from v3.src.backend.engine import Engine
from v3.src.backend.models import Client
from v3.src.backend.store import Store


class AsyncMemoryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'isolated.sqlite3'
        self.store = Store(self.path)
        self.addCleanup(self.store.close)
        self.settings = {'WOT_ASYNC_MEMORY': '1', 'WOT_MEMORY_IDLE_SECONDS': '0'}
        self.client = Client(self.settings)
        self.addCleanup(self.client.session.close)

    def complete(self, request_id, text, session='daily'):
        request = self.store.reserve_request(session, request_id, text)
        self.store.claim_request(request_id)
        source = request['user_message_id']
        self.store.add_answer(session, '收到。', user_message=source, request_id=request_id)
        return source

    @staticmethod
    def fact(request_id, quote, subject, value):
        return {
            'action': 'ADD', 'kind': 'semantic', 'intent_id': request_id,
            'text': quote, 'quote': quote, 'search_terms': [subject, value],
            'facts': [{'subject': subject, 'relation': '喜欢', 'object': value,
                       'quote': quote, 'verified': True, 'basis_id': request_id}],
        }

    def outcomes(self, *decisions):
        raw = json.dumps({'decisions': list(decisions)}, ensure_ascii=False)
        return patch.object(self.client, 'call', return_value=(raw, {}))

    def run_idle(self, store=None):
        return async_memory.run_once(store or self.store, self.client, self.settings)

    def apply_pending(self, store=None):
        store = store or self.store
        pending = store.db.execute("SELECT job_key FROM memory_write_jobs WHERE state='pending' ORDER BY rowid").fetchall()
        for job in pending:
            receipts, _ = write_jobs.apply(store, job['job_key'], foreground=False)
            self.assertTrue(receipts)
            self.assertNotEqual(receipts[0]['action'], 'OPERATION_FAILED', receipts)

    def test_chat_bypasses_decomposition_and_retrieval(self):
        reply = '嗯，你继续说。'
        engine = Engine(self.store, self.client)
        with (patch.object(self.client, 'call', side_effect=[('{"mode":"chat"}',{}),(reply,{})]) as calls,
              patch.object(self.client, 'decompose', side_effect=AssertionError('unexpected planning')),
              patch.object(engine.index, 'search', side_effect=AssertionError('unexpected retrieval'))):
            result = engine.turn('daily', '我现在就想聊聊天', hybrid=False, request_id='chat')
        self.assertEqual(result['answer'], reply)
        self.assertEqual(calls.call_args.args[0],'ANSWER')
        self.assertTrue(calls.call_args.kwargs['tools'])
        self.assertEqual(self.store.request_info('chat')['status'], 'completed')
        self.assertEqual(self.store.memories(), [])
        with self.outcomes() as calls:
            self.run_idle()
            calls.assert_not_called()

    def test_foreground_explicit_fact_has_receipt_before_return(self):
        quote = '小青喜欢散步'
        fact = self.fact('i1', quote, '小青', '散步')
        req = '请记住，' + quote
        item = dict(id='i1', kind='memory', purpose='assert', quote=quote, goal=quote)
        plan = dict(check=dict(covered=True, grounded=True, restated=req), operations=[fact], queries=[])
        output = [dict(items=[item]), plan]
        with patch.object(self.client, 'call', side_effect=[(json.dumps(step), {}) for step in output] + [('记住了。', {})]):
            result = Engine(self.store, self.client).turn('daily', req, hybrid=False, request_id='explicit')
        self.assertEqual([r['text'] for r in self.store.memories()], [quote])
        self.assertTrue(any(r['action'] == 'ADD' for r in result['receipts']))
        with self.outcomes() as calls:
            self.run_idle()
            calls.assert_not_called()

    def test_plain_text_router_response_is_corrected_before_memory_lookup(self):
        reply='这是一个通用知识问题。'
        with (patch.object(self.client,'call',side_effect=[(reply,{}),
                ('{"mode":"chat"}',{}),(reply,{})]) as calls,
              patch.object(self.client,'decompose',side_effect=AssertionError('unexpected memory lookup'))):
            result=Engine(self.store,self.client).turn('daily','这个词的起源是什么？',hybrid=False,request_id='repair')
        self.assertEqual(result['metrics']['memory_route'],'chat')
        self.assertEqual(calls.call_count,3)

    def test_foreground_service_starts_preview_after_routing(self):
        from v3.src.backend.service import SecretaryService
        from v3.src.backend.models import call_stage
        quote='用户喜欢下棋'
        fact=self.fact('i1',quote,'用户','下棋')
        def model(_client,channel,messages):
            stage=(call_stage.get() or ('',))[0]
            if stage=='意图拆解':
                return json.dumps({'items':[dict(id='i1',kind='memory',purpose='assert',quote=quote,goal=quote)]}),{}
            if stage=='管理规划':
                return json.dumps(dict(check=dict(covered=True,grounded=True,restated=quote),operations=[fact],queries=[])),{}
            if stage=='对话与记忆路由':raise AssertionError('显式记忆不应先走普通路由')
            return '已记下。',{}
        with patch('v3.src.backend.models.config',return_value=self.settings), patch.object(Client,'call',model), closing(
                SecretaryService(self.path.parent/'foreground-runtime')) as service, patch.object(service,'_generate_preview') as preview:
            result=service.turn('session','请记住，'+quote,hybrid=False,request_id='foreground-preview')
            self.assertTrue(result['receipts'])
            service._preview_pool.submit(lambda:None).result()
            preview.assert_called_once()

    def test_implicit_fact_replies_before_storing_and_replayed_request_stays_single(self):
        quote = '乔行喜欢画速写'
        reply = '他最近都在画什么？'
        engine = Engine(self.store, self.client)
        with (patch.object(self.client, 'call', side_effect=[('{"mode":"defer"}',{}),(reply,{})]) as router,
              patch.object(self.client, 'plan', side_effect=AssertionError('deferred work entered the foreground'))):
            first = engine.turn('daily', quote, hybrid=False, request_id='implicit')
            second = engine.turn('daily', quote, hybrid=False, request_id='implicit')
            self.assertEqual(first['answer'], reply)
            self.assertEqual(second['answer'], reply)
            self.assertEqual([call.args[0] for call in router.call_args_list],['MANAGER','ANSWER'])
        self.assertEqual(self.store.memories(), [])
        fact = self.fact('implicit', quote, '乔行', '画速写')
        with self.outcomes({'request_id': 'implicit', 'operations': [fact]}) as calls:
            self.run_idle()
            self.run_idle()
            calls.assert_called_once()
        self.apply_pending()
        self.assertEqual([r['text'] for r in self.store.memories()], [quote])

    def test_batch_uses_real_context_keeps_each_source_and_resumes_once(self):
        a = '若安喜欢黑巧克力'
        b = '他也喜欢薄荷茶'
        self.complete('past', '若安是我的室友')
        uid_a = self.complete('a', a)
        uid_b = self.complete('b', b)
        self.complete('other', '另一个会话的内容', session='other')
        for rid in ('a', 'a', 'b'):
            async_memory.enqueue(self.store, rid)
        self.assertEqual(self.store.memories(), [])
        with closing(Store(self.path)) as reopened, self.outcomes(
                {'request_id': 'a', 'operations': [self.fact('a', a, '若安', '黑巧克力')]},
                {'request_id': 'b', 'operations': [self.fact('b', b, '若安', '薄荷茶')]}) as calls:
            self.run_idle(reopened)
            calls.assert_called_once()
            body = calls.call_args.args[1][-1]['content']
            for fragment in (a, b, '若安是我的室友'):
                self.assertIn(fragment, body)
            self.assertNotIn('另一个会话的内容', body)
            self.apply_pending(reopened)
            sources = {m['text']: reopened.evidence(m['id'])[0]['message_id'] for m in reopened.memories()}
            self.assertEqual(sources, {a: uid_a, b: uid_b})
            async_memory.enqueue(reopened, 'b')
            self.run_idle(reopened)
            calls.assert_called_once()

    def test_idle_delay_and_foreground_activity_defer_provider_calls(self):
        self.complete('a', '聊完了')
        async_memory.enqueue(self.store, 'a')
        with self.outcomes({'request_id': 'a', 'operations': []}) as calls:
            delayed = dict(self.settings, WOT_MEMORY_IDLE_SECONDS='3600')
            async_memory.run_once(self.store, self.client, delayed)
            calls.assert_not_called()
            self.store.reserve_request('other', 'busy', '需要即时处理的事')
            self.run_idle()
            calls.assert_not_called()
            self.store.claim_request('busy')
            self.run_idle()
            calls.assert_not_called()
            self.store.fail_request('busy')
            self.run_idle()
            calls.assert_called_once()
            self.assertEqual(self.store.memories(), [])

    def test_retry_after_provider_failure_is_durable(self):
        quote = '梓桐喜欢滑冰'
        uid = self.complete('r1', quote)
        async_memory.enqueue(self.store, 'r1')
        with patch.object(self.client, 'call', side_effect=RuntimeError('provider offline')):
            self.run_idle()
        self.assertEqual(self.store.memories(), [])
        state = self.store.db.execute('SELECT attempts,due FROM idle_memory_jobs WHERE request_id=?', ('r1',)).fetchone()
        self.assertGreater(state['attempts'], 0)
        self.assertGreater(state['due'], 0)
        with closing(Store(self.path)) as reopened:
            with self.outcomes({'request_id': 'r1', 'operations': [self.fact('r1', quote, '梓桐', '滑冰')]}) as calls:
                self.run_idle(reopened)
                calls.assert_not_called()
                # Advance the durable retry schedule without sleeping for real time.
                with reopened.db:
                    reopened.db.execute('UPDATE idle_memory_jobs SET due=0 WHERE request_id=?', ('r1',))
                self.run_idle(reopened)
                self.run_idle(reopened)
                calls.assert_called_once()
            self.apply_pending(reopened)
            memory, = reopened.memories()
            self.assertEqual(reopened.evidence(memory['id'])[0]['message_id'], uid)

    def test_slow_model_does_not_lock_out_user_or_commit_preempted_work(self):
        quote = '童安喜欢游泳'
        self.complete('idle', quote)
        async_memory.enqueue(self.store, 'idle')
        entered, release = threading.Event(), threading.Event()
        response = {'decisions': [{'request_id': 'idle', 'operations': [self.fact('idle', quote, '童安', '游泳')]}]}
        def slow_call(*_):
            entered.set()
            self.assertTrue(release.wait(8), 'a writer blocked behind background inference')
            return json.dumps(response), {}
        with (closing(Store(self.path)) as worker, ThreadPoolExecutor(2) as pool,
              patch.object(self.client, 'call', side_effect=slow_call)):
            future = pool.submit(self.run_idle, worker)
            try:
                self.assertTrue(entered.wait(4))
                foreground = pool.submit(self.store.reserve_request, 'daily', 'new', '先帮我看一下')
                self.assertTrue(foreground.result(timeout=3)['created'])
            finally:
                release.set()
            future.result(timeout=4)
        self.assertEqual(self.store.memories(), [])

    def test_deleted_session_is_never_sent_back_to_the_provider(self):
        self.complete('gone', '这是要删除的对话')
        async_memory.enqueue(self.store, 'gone')
        self.store.delete_session('daily')
        with self.outcomes() as calls:
            self.run_idle()
            calls.assert_not_called()
        self.assertEqual(self.store.memories(), [])

    def test_context_quote_cannot_be_misattributed_to_the_new_source(self):
        history = '雨晴喜欢月季'
        self.complete('history', history)
        self.complete('current', '今天先聊到这')
        async_memory.enqueue(self.store, 'current')
        misattributed = self.fact('current', history, '雨晴', '月季')
        with self.outcomes({'request_id': 'current', 'operations': [misattributed]}):
            self.assertFalse(self.run_idle())
        self.apply_pending()
        self.assertEqual(self.store.memories(), [])
        job = self.store.db.execute("SELECT state,attempts FROM idle_memory_jobs WHERE request_id='current'").fetchone()
        self.assertEqual((job['state'], job['attempts']), ('pending', 1))

    def test_deleting_session_while_model_is_running_discards_stale_response(self):
        quote = '映月喜欢古筝'
        self.complete('gone', quote)
        async_memory.enqueue(self.store, 'gone')
        entered, release = threading.Event(), threading.Event()
        def delayed(*_):
            entered.set()
            self.assertTrue(release.wait(8))
            return json.dumps({'decisions': [{'request_id': 'gone', 'operations': [
                self.fact('gone', quote, '映月', '古筝')]}]}), {}
        with (closing(self.store.fork()) as worker, ThreadPoolExecutor(1) as pool,
              patch.object(self.client, 'call', side_effect=delayed)):
            future = pool.submit(self.run_idle, worker)
            try:
                self.assertTrue(entered.wait(3))
                self.store.delete_session('daily')
            finally:
                release.set()
            self.assertFalse(future.result(timeout=4))
        self.apply_pending()
        self.assertEqual(self.store.memories(), [])

    def test_second_worker_cannot_claim_the_same_source_during_inference(self):
        quote = '夏雨喜欢射箭'
        self.complete('one', quote)
        async_memory.enqueue(self.store, 'one')
        entered, release = threading.Event(), threading.Event()
        chosen = {'request_id': 'one', 'operations': [self.fact('one', quote, '夏雨', '射箭')]}
        def wait_for_peer(*_):
            entered.set()
            self.assertTrue(release.wait(8))
            return json.dumps({'decisions': [chosen]}), {}
        with (closing(Store(self.path)) as worker, ThreadPoolExecutor(2) as pool,
              patch.object(self.client, 'call', side_effect=wait_for_peer) as calls):
            first = pool.submit(self.run_idle, worker)
            try:
                self.assertTrue(entered.wait(4))
                second = pool.submit(self.run_idle)
                self.assertFalse(second.result(timeout=3))
            finally:
                release.set()
            first.result(timeout=5)
            calls.assert_called_once()
        self.apply_pending()
        self.assertEqual([r['text'] for r in self.store.memories()], [quote])

    def test_suggested_update_keeps_old_value_and_waits_for_conflict_confirmation(self):
        old = '梦圆喜欢散步'
        saved = self.store.commit('archive', old, [self.fact('old', old, '梦圆', '散步')])[0][0]['id']
        new = '现在梦圆喜欢跑步'
        self.complete('new', new)
        async_memory.enqueue(self.store, 'new')
        proposed = dict(self.fact('new', new, '梦圆', '跑步'), action='UPDATE', matches=[saved], target_id=saved)
        with self.outcomes({'request_id': 'new', 'operations': [proposed]}):
            self.assertTrue(self.run_idle())
        job = self.store.db.execute("SELECT * FROM memory_write_jobs WHERE request_id='new'").fetchone()
        self.assertEqual(job['state'], 'compare')
        with patch.object(self.client,'call',return_value=('{"decision":"conflict"}', {})):
            write_jobs.compare_after_reply(self.store, self.client, job)
        self.assertEqual(self.store.pending_changes('daily')['choices'][0]['op']['target_id'], saved)
        self.assertEqual([m['text'] for m in self.store.memories()], [old])

    def test_worker_reclaims_an_expired_lease_after_a_restart(self):
        self.complete('r', '这个先放一放')
        async_memory.enqueue(self.store, 'r')
        with self.store.db:
            self.store.db.execute("UPDATE idle_memory_jobs SET state='running',lease='old-worker',due=0")
        with closing(Store(self.path)) as worker, self.outcomes({'request_id': 'r', 'operations': []}) as calls:
            self.assertTrue(self.run_idle(worker))
            self.assertFalse(self.run_idle(worker))
            calls.assert_called_once()
        self.assertEqual(self.store.memories(), [])

    def test_unrelated_correction_revalidates_pending_sources_in_new_epoch(self):
        old = '李岚喜欢绿茶'
        quote = '阿若喜欢排球'
        old_id = self.store.commit('archive', old, [self.fact('old', old, '李岚', '绿茶')])[0][0]['id']
        self.complete('unrelated', quote)
        async_memory.enqueue(self.store, 'unrelated')
        epoch_before = self.store.epoch()
        correction = '李岚喜欢红茶'
        edit = dict(self.fact('edit', correction, '李岚', '红茶'), action='UPDATE', target_id=old_id)
        self.store.commit('archive', correction, [edit])
        self.assertGreater(self.store.epoch(), epoch_before)
        with self.outcomes({'request_id': 'unrelated', 'operations': [self.fact('unrelated', quote, '阿若', '排球')]}):
            self.assertTrue(self.run_idle())
        self.apply_pending()
        self.assertEqual({r['text'] for r in self.store.memories()}, {correction, quote})

    def test_slow_relation_review_does_not_hold_the_sqlite_writer(self):
        # An unrecognized predicate is saved provisionally before the remote judge has a chance to run.
        quote = '岩风喜欢天文'
        self.complete('rel', quote)
        async_memory.enqueue(self.store, 'rel')
        decision = {'request_id': 'rel', 'operations': [self.fact('rel', quote, '岩风', '天文')]}
        with self.outcomes(decision):
            self.assertTrue(self.run_idle())
        self.apply_pending()
        self.assertTrue(self.store.db.execute('SELECT 1 FROM relation_review').fetchone())
        entered, release = threading.Event(), threading.Event()
        def slow_judge(*_):
            entered.set()
            self.assertTrue(release.wait(8))
            return dict(id=None, alias=False, uncertain=False, description='偏好')
        with closing(self.store.fork()) as worker, ThreadPoolExecutor(2) as pool:
            worker.db.relation_encoder = lambda lines: np.ones((len(lines), 1), dtype=np.float32)
            worker.db.relation_judge = slow_judge
            future = pool.submit(relation_catalog.review_one, worker)
            try:
                self.assertTrue(entered.wait(3), 'the real relation provider was not invoked')
                new_request = pool.submit(self.store.reserve_request, 'new-session', 'r2', '你好')
                self.assertTrue(new_request.result(timeout=2)['created'])
            finally:
                release.set()
            future.result(timeout=4)

    def test_applying_handed_off_fact_allows_frontend_to_reserve_during_any_relation_io(self):
        quote = '明瑞喜欢轻音乐'
        self.complete('insert', quote)
        async_memory.enqueue(self.store, 'insert')
        with self.outcomes({'request_id': 'insert', 'operations': [self.fact('insert', quote, '明瑞', '轻音乐')]}):
            self.assertTrue(self.run_idle())
        key, = self.store.db.execute("SELECT job_key FROM memory_write_jobs WHERE request_id='insert'").fetchone()
        started_or_done, release = threading.Event(), threading.Event()
        def slow_judge(*_):
            started_or_done.set()
            self.assertTrue(release.wait(8))
            return dict(id=None, alias=False, uncertain=False, description='偏好')
        with closing(self.store.fork()) as worker, ThreadPoolExecutor(2) as pool:
            worker.db.relation_encoder = lambda lines: np.ones((len(lines), 1), dtype=np.float32)
            worker.db.relation_judge = slow_judge
            work = pool.submit(write_jobs.apply, worker, key, foreground=False)
            work.add_done_callback(lambda _: started_or_done.set())
            try:
                self.assertTrue(started_or_done.wait(4))
                new_request = pool.submit(self.store.reserve_request, 'new-session', 'r2', '新的问题')
                self.assertTrue(new_request.result(timeout=2)['created'])
            finally:
                release.set()
            receipts, _ = work.result(timeout=4)
            self.assertNotEqual(receipts[0]['action'], 'OPERATION_FAILED')

    def test_desktop_submission_shows_natural_reply_then_background_stores_fact(self):
        from v3.src.backend.models import call_stage
        from v3.src.backend.service import SecretaryService
        from v3.tests.test_html_desktop import local_api
        quote = '林倩喜欢写生'
        stages = []
        release = threading.Event()
        def send(_client, _channel, _messages, **options):
            if _channel=='ANSWER':
                self.assertTrue(options['tools'])
                stages.append('自动回答')
                return '她喜欢画哪类场景？',{}
            stage = call_stage.get()[0]
            stages.append(stage)
            if stage == '对话与记忆路由':
                reply = {'mode': 'defer', 'reply': '她喜欢画哪类场景？'}
            elif stage == '闲时记忆整理':
                self.assertTrue(release.wait(8))
                reply = {'decisions': [{'request_id': 'desktop', 'operations': [
                    self.fact('desktop', quote, '林倩', '写生')]}]}
            else:
                raise AssertionError(f'unexpected model call: {stage}')
            return json.dumps(reply), {}
        with (patch('v3.src.backend.models.config', return_value=self.settings),
              patch.object(Client, 'call', send),
              closing(SecretaryService(self.path.parent/'desktop-runtime')) as service,
              local_api(service) as http):
            headers = {'Content-Type': 'application/json', 'X-Wot-Client': 'desktop'}
            payload = dict(session='desktop', epoch=service.epoch(), request_id='desktop', text=quote,
                           options={'hybrid': False})
            try:
                http.request('POST', '/api/turn', json.dumps(payload), headers)
                response = http.getresponse()
                self.assertEqual(response.status, 200, response.read())
                until = time.monotonic()+6
                while time.monotonic()<until:
                    http.request('GET','/api/state?session=desktop')
                    state = json.loads(http.getresponse().read())
                    if '她喜欢画哪类场景？' in [m.get('s') for m in state.get('messages', [])]:
                        break
                    time.sleep(.05)
                else:
                    self.fail('no natural foreground answer')
                self.assertFalse(any(m['id'].startswith('p:') for m in state['messages']))
                self.assertEqual(service.memories(), [])
            finally:
                release.set()
            until = time.monotonic()+12
            while time.monotonic()<until and not service.memories():
                time.sleep(.1)
            self.assertEqual([m['text'] for m in service.memories()], [quote])
            self.assertEqual(stages, ['对话与记忆路由','自动回答','闲时记忆整理'])


if __name__ == '__main__':
    unittest.main()

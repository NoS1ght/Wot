"""Concurrent chat integration tests using real engines and an offline model transport."""
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from v3.src.backend.models import Client
from v3.src.backend.service import SecretaryService


SLOW = '请慢慢查观测记录的标记。'
FAST = '请快速查观测记录的标记。'
WRITE = '观测记录的标记是青色。'
SESSION = '并发测试会话'


class OfflineModel:
    """Block a chosen model request without delaying other model clients."""
    def __init__(self):
        self.slow_reader = threading.Event()
        self.release_reader = threading.Event()
        self.writer_plan = threading.Event()
        self.release_writer = threading.Event()
        self.fast_reader = threading.Event()
        self.counts = Counter()
        self.reader_inputs = {}
        self.planner_history = {}
        self.lock = threading.Lock()

    def release(self):
        self.release_reader.set()
        self.release_writer.set()

    def call(self, client, channel, messages):
        if channel == 'MANAGER':
            payload = json.loads(messages[1]['content'])
            if 'text' in payload:
                text = payload['text']
                item = dict(id='i', kind='query', quote=text, goal=text)
                if text == WRITE:
                    item.update(kind='memory', purpose='assert')
                output = dict(items=[item])
            else:
                text = payload['current_user_message']
                with self.lock:
                    self.planner_history[text] = [row['text'] for row in
                                                  payload['recent_dialogue'] + payload['raw_candidates']]
                operations, queries = [], []
                if text == WRITE:
                    self.writer_plan.set()
                    if not self.release_writer.wait(15):
                        raise AssertionError('write planning gate was not released')
                    fact = dict(subject='观测记录', relation='标记', object='青色',
                                quote=text, verified=True, basis_id='i')
                    operations.append(dict(action='ADD', intent_id='i', text=text, quote=text,
                                           kind='semantic', facts=[fact]))
                else:
                    queries.append(dict(intent_id='i', query='观测记录', plan=dict(
                        operation='lookup', entities=['观测记录'], requested_fields=['标记'],
                        budget={'followups':0})))
                output = dict(check=dict(restated=text, covered=True, grounded=True),
                              operations=operations, queries=queries)
            return json.dumps(output, ensure_ascii=False), {}
        if channel != 'ANSWER':
            raise AssertionError(f'unexpected model channel {channel}')
        text = messages[-1]['content'].split('\n', 1)[0]
        with self.lock:
            self.counts[text] += 1
            self.reader_inputs[text] = messages[1]['content']
        if text == SLOW:
            self.slow_reader.set()
            if not self.release_reader.wait(15):
                raise AssertionError('slow reader gate was not released')
        if text == FAST:
            self.fast_reader.set()
        packets = [json.loads(line) for line in messages[1]['content'].splitlines()[1:]]
        if packets:
            answer = f"{text} 查到的标记是青色 [{packets[0]['label']}]。"
        else:
            answer = f'{text} 没有找到标记。'
        return answer, {}


class ConcurrentChatTests(unittest.TestCase):
    def setUp(self):
        runtime = tempfile.TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        self.runtime = Path(runtime.name)
        model = self.model = OfflineModel()
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch('v3.src.backend.models.config', return_value={
            'MEMORY_EVIDENCE_TIERS':'off', 'MEMORY_EVIDENCE_FILTER':'all'}))
        def call(client, channel, messages):
            return model.call(client, channel, messages)
        patches.enter_context(patch.object(Client, 'call', call))
        self.service = SecretaryService(self.runtime)
        self.addCleanup(self.service.close)
        self.addCleanup(self.model.release)

    def seed(self):
        store = self.service._store
        receipts, _ = store.commit('历史会话', WRITE, [dict(
            action='ADD', kind='semantic', text=WRITE, quote=WRITE,
            facts=[dict(subject='观测记录', relation='标记', object='青色', quote=WRITE)])])
        return receipts[0]['id']

    def submit(self, text, key=None):
        key = key or str(uuid4())
        self.assertEqual(self.service.submit_turn(SESSION, text, hybrid=False, request_id=key), key)
        return key

    def finish(self, key, status='done'):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            _, jobs = self.service.chat_view(SESSION)
            job = next((row for row in jobs if row['request_id'] == key), {})
            if job.get('status') in ('done','error'):
                self.assertEqual(job['status'], status, job)
                return job
            time.sleep(.01)
        self.fail(f'request {key} did not reach {status}')

    def test_fast_reply_publishes_first_with_durable_request_pairing_and_idempotence(self):
        self.seed()
        slow = self.submit(SLOW)
        self.assertTrue(self.model.slow_reader.wait(8), 'first engine did not enter the reader')
        _, running = self.service.chat_view(SESSION)
        self.assertTrue(any(j['request_id']==slow and j['status']=='running' and j['text']==SLOW
                            for j in running))
        self.submit(SLOW, slow)
        with self.assertRaises(ValueError):
            self.submit(FAST, slow)
        fast = self.submit(FAST)
        fast_job = self.finish(fast)
        self.assertFalse(self.model.release_reader.is_set())
        self.assertFalse(any(SLOW in row for row in self.model.planner_history[FAST]))
        history, jobs = self.service.chat_view(SESSION)
        self.assertIn(fast_job['answer_id'], {m['id'] for m in history if m['role']=='assistant'})
        self.assertNotEqual(next(j for j in jobs if j['request_id']==slow)['status'], 'done')
        self.model.release_reader.set()
        slow_job = self.finish(slow)
        self.submit(SLOW, slow)
        self.submit(FAST, fast)
        history, _ = self.service.chat_view(SESSION)
        self.assertEqual(len(history), 4)
        displayed = {m['id']: m['request_id'] for m in history}
        self.assertLess(slow_job['user_id'], fast_job['user_id'])
        self.assertLess(fast_job['answer_id'], slow_job['answer_id'])
        self.assertEqual(self.model.counts, Counter({SLOW:1, FAST:1}))
        path = self.runtime / 'data' / 'live.sqlite3'
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
            for key, prompt, job in ((slow,SLOW,slow_job),(fast,FAST,fast_job)):
                pair = db.execute('SELECT user_message_id,answer_message_id FROM turn_requests '
                                  'WHERE request_id=? AND session=?', (key, SESSION)).fetchone()
                self.assertEqual(pair, (job['user_id'],job['answer_id']))
                self.assertEqual([displayed[mid] for mid in pair], [key,key])
                user, reply = (db.execute('SELECT role,text FROM messages WHERE id=?', (mid,)).fetchone()
                               for mid in pair)
                self.assertEqual(user, ('user',prompt))
                self.assertEqual(reply, ('assistant',self.service.turn_result(SESSION,key)['answer']))
                self.assertIn(prompt,reply[1])
                self.assertIsNone(self.service.turn_result('另一会话',key))

    def test_forgetting_during_inference_does_not_publish_old_answer_or_source_trace(self):
        mid = self.seed()
        slow = self.submit(SLOW)
        self.assertTrue(self.model.slow_reader.wait(8))
        self.assertIn('青色', self.model.reader_inputs[SLOW])
        self.service.forget(mid)
        self.model.release_reader.set()
        deadline = time.monotonic() + 8
        while self.service._store.request_info(slow)['status'] in ('queued','running'):
            self.assertLess(time.monotonic(), deadline, 'stale request did not terminate')
            time.sleep(.01)
        info = self.service._store.request_info(slow)
        self.assertEqual(info['status'], 'failed')
        self.assertIsNone(info['answer_message_id'])
        self.assertIsNone(self.service.turn_result(SESSION,slow))
        history, _ = self.service.chat_view(SESSION)
        self.assertFalse(any(m['role']=='assistant' and '青色' in m['text'] for m in history))
        with closing(sqlite3.connect((self.runtime/'logs'/'turns.sqlite3').as_uri()+'?mode=ro',
                                    uri=True)) as db:
            self.assertFalse(any('青色' in row[0] for row in db.execute('SELECT trace FROM turn_context')))

    def test_query_submitted_during_an_earlier_write_sees_committed_value(self):
        writer = self.submit(WRITE)
        self.assertTrue(self.model.writer_plan.wait(8), 'writer has not entered the planning call')
        reader = self.submit(FAST)
        self.assertFalse(self.model.fast_reader.wait(.25),
                         'reader reached the answer model before the earlier write committed')
        self.model.release_writer.set()
        self.finish(writer)
        self.finish(reader)
        self.assertIn('青色',self.model.reader_inputs[FAST])
        result = self.service.turn_result(SESSION,reader)
        self.assertIn('青色',result['answer'])
        self.assertTrue(result['ids'])

    def test_abandoned_earlier_request_cannot_block_later_reads(self):
        self.seed()
        store = self.service._store
        abandoned = str(uuid4())
        store.reserve_request(SESSION,abandoned,WRITE)
        # Simulate a worker which stopped after reserving a possible write.
        with store.lock, store.db:
            store.db.execute("UPDATE turn_requests SET status='running',owner_pid=? WHERE request_id=?",
                             (2**31-1,abandoned))
        try:
            fast = self.submit(FAST)
            self.finish(fast)
            self.assertEqual(store.request_info(abandoned)['status'], 'failed')
            self.assertIn('青色',self.model.reader_inputs[FAST])
        finally:
            # A broken gate must not leave executor shutdown waiting forever.
            store.fail_request(abandoned)

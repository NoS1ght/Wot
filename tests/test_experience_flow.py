"""Exercise the parallel preview, live clarifications, reader cutoff and privacy epoch."""
import json
import tempfile
import threading
import time
import unittest
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

from v3.src.backend import engine, models
from v3.src.backend.service import SecretaryService
from v3.tests.test_concurrent_chat import OfflineModel, SESSION, WRITE


QUESTION = '观测记录的标记是什么？'
OTHER = '请从观测记录查一下颜色。'
EARLY = '请只用「晨星限定」这四个字作为前缀。'
LATE = '再补充，请用「落潮限定」收尾。'
PREVIEW = '你可以先把观测标记与当日记录对照。'
ASK = '希望先看哪项观测？'


class ExperienceFlowTests(unittest.TestCase):
    def setUp(self):
        self.key = 'original'
        self.preview_entered = threading.Event()
        self.release_preview = threading.Event()
        self.lookup_done = threading.Event()
        self.release_lookup = threading.Event()
        self.reader_entered = threading.Event()
        self.release_reader = threading.Event()
        self.reader_inputs = {}
        self.calls = Counter()
        self.preview_inputs = {}
        self.lock = threading.Lock()
        manager = OfflineModel()
        real_queries = engine.run_queries

        def query(*args, **kwargs):
            if models.active_request.get() != self.key:
                return real_queries(*args, **kwargs)
            # Start AND finish an actual database retrieval with the preview still open.
            self.require(self.preview_entered)
            outcome = real_queries(*args, **kwargs)
            self.lookup_done.set()
            self.require(self.release_lookup)
            return outcome

        def call(client, channel, messages):
            if channel == 'MANAGER':
                if (models.call_stage.get() or ('',))[0]=='补充条件核对':
                    return json.dumps({'action':'use_existing'}), {}
                return manager.call(client, channel, messages)
            if channel == 'PREVIEW':
                payload = json.loads(messages[-1]['content'])
                text = payload['current_message']
                self.preview_inputs[text] = payload
                if text == QUESTION:
                    self.preview_entered.set()
                    self.require(self.release_preview)
                    reply, question = PREVIEW, ASK
                else:
                    reply, question = '我会先核对记录。', '你关心哪一项？'
                return json.dumps(dict(reply=reply, question=question), ensure_ascii=False), {}
            self.assertEqual(channel, 'ANSWER')
            rid = models.active_request.get()
            content = '\n'.join(m['content'] for m in messages)
            with self.lock:
                self.reader_inputs[rid] = content
                self.calls[rid] += 1
            if rid == self.key:
                self.reader_entered.set()
                self.require(self.release_reader)
            packets = [json.loads(line) for line in messages[1]['content'].splitlines()[1:]]
            prefix = '晨星限定，' if EARLY in content else ''
            answer = prefix + '查到的标记是青色'
            if packets:
                answer += f" [{packets[0]['label']}]"
            return answer + '。', {}

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(models, 'config', return_value={
            'ANSWER_MODEL': 'fixture', 'ANSWER_BASE_URL': 'https://fixture.invalid',
            'MEMORY_EVIDENCE_FILTER': 'all', 'MEMORY_EVIDENCE_TIERS': 'off'}))
        patches.enter_context(patch.object(models.Client, 'call', call))
        patches.enter_context(patch.object(engine, 'run_queries', query))
        self.service = SecretaryService(tmp.name)
        self.addCleanup(self.service.close)
        for gate in (self.release_reader, self.release_lookup, self.release_preview):
            self.addCleanup(gate.set)
        receipts, _ = self.service._store.commit('历史会话', WRITE, [dict(
            action='ADD', kind='semantic', text=WRITE, quote=WRITE,
            facts=[dict(subject='观测记录', relation='标记', object='青色', quote=WRITE)])])
        self.memory = receipts[0]['id']

    def require(self, gate):
        self.assertTrue(gate.wait(8), 'test gate did not open')

    def wait_job(self, rid, predicate):
        deadline = time.monotonic() + 8
        job = {}
        while time.monotonic() < deadline:
            _, jobs = self.service.chat_view(SESSION)
            job = next((j for j in jobs if j['request_id'] == rid), {})
            if predicate(job):
                return job
            if job.get('status') == 'error':
                self.fail(str(job))
            time.sleep(.01)
        self.fail(f'{rid} did not reach expected state: {job}')

    def start_overlap(self):
        self.service.submit_turn(SESSION, QUESTION, hybrid=False, request_id=self.key)
        self.require(self.lookup_done)
        self.assertFalse(self.release_preview.is_set())
        self.assertFalse(self.reader_entered.is_set())
        # The preliminary answer receives conversation only, before the stored evidence returns.
        self.assertNotIn('青色', json.dumps(self.preview_inputs[QUESTION], ensure_ascii=False))
        self.release_preview.set()
        pending = self.wait_job(self.key, lambda job: job.get('preview') == PREVIEW)
        self.assertEqual(pending['clarifying_question'], ASK)
        self.assertEqual(pending['status'], 'running')
        self.assertFalse(self.release_lookup.is_set())
        self.assertIsNone(self.service.turn_result(SESSION, self.key))

    def clarify(self, text, submission):
        return self.service.submit_clarification(SESSION, self.key, text, submission_id=submission)

    def test_overlap_early_and_late_clarifications_stay_bound_to_their_request(self):
        self.start_overlap()
        self.assertEqual(self.clarify(EARLY, 'early')['mode'], 'integrated')
        self.assertEqual(self.clarify(EARLY, 'early')['mode'], 'integrated')
        # A sibling in the same conversation finishes while the original remains open.
        sibling = 'sibling'
        self.service.submit_turn(SESSION, OTHER, hybrid=False, request_id=sibling)
        self.wait_job(sibling, lambda job: job.get('status') == 'done')
        self.assertNotIn(EARLY, self.reader_inputs[sibling])
        self.assertNotIn(PREVIEW, self.reader_inputs[sibling])
        self.release_lookup.set()
        self.require(self.reader_entered)
        content = self.reader_inputs[self.key]
        for item in (PREVIEW, ASK, EARLY, '青色'):
            self.assertIn(item, content)
        self.assertNotIn(LATE, content)
        late = self.clarify(LATE, 'late')
        child = late['followup_id']
        self.assertEqual(late['mode'], 'followup')
        self.assertTrue(child)
        self.assertNotIn(child, (sibling, self.key))
        self.assertEqual(self.clarify(LATE, 'late')['followup_id'], child)
        self.release_reader.set()
        parent = self.wait_job(self.key, lambda job: job.get('status') == 'done')
        follow = self.wait_job(child, lambda job: job.get('status') == 'done')
        self.assertEqual(follow['parent_id'], self.key)
        self.assertNotEqual(parent['answer_id'], follow['answer_id'])
        self.assertEqual([c['text'] for c in parent['clarifications']], [EARLY, LATE])
        self.assertIn(QUESTION, self.reader_inputs[child])
        self.assertIn(LATE, self.reader_inputs[child])
        self.assertEqual(self.calls, Counter({self.key: 1, sibling: 1, child: 1}))
        result = self.service.turn_result(SESSION, self.key)
        self.assertIn('晨星限定', result['answer'])
        self.assertIn('青色', result['answer'])
        self.assertEqual(result['answer_message_id'], parent['answer_id'])
        self.assertIn(self.memory, result['ids'])
        self.assertIn(result['answer'],self.reader_inputs[child])

    def test_forget_invalidates_pending_clarification_and_an_inflight_reader(self):
        self.start_overlap()
        self.clarify(EARLY, 'private')
        self.release_lookup.set()
        self.require(self.reader_entered)
        self.assertIn(EARLY, self.reader_inputs[self.key])
        self.service.forget(self.memory)
        self.release_reader.set()
        # The epoch can hide a stale job before its worker has actually shut down.
        deadline = time.monotonic() + 8
        store = self.service._store
        while store.request_info(self.key)['status'] in ('queued', 'running'):
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        self.assertEqual(store.request_info(self.key)['status'], 'failed')
        self.assertIsNone(self.service.turn_result(SESSION, self.key))
        with self.assertRaises(ValueError):
            self.clarify(LATE, 'after-forget')
        with store.lock:
            self.assertFalse(store.request_experience(SESSION, self.key))
            self.assertIsNone(store.db.execute('SELECT 1 FROM turn_clarifications WHERE request_id=?',
                                               (self.key,)).fetchone())
            traces = [r[0] for r in store.db.execute('SELECT trace FROM logs.turn_context')]
        visible = json.dumps(self.service.chat_view(SESSION), ensure_ascii=False)
        for secret in (EARLY, PREVIEW, '青色'):
            self.assertNotIn(secret, visible)
            self.assertFalse(any(secret in trace for trace in traces))

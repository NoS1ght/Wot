"""Offline regression of version-bound deferred extraction. Each test owns its SQLite file."""
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from v3.src.backend import derive_queue, representations
from v3.src.backend.models import Client
from v3.src.backend.retrieval import Index
from v3.src.backend.service import SecretaryService
from v3.src.backend.store import Store


def extraction(items):
    return [dict(id=item['id'], search_terms=['针叶植物'], facts=[
        dict(subject='样本', relation='类别', object='云杉', quote='云杉')]) for item in items]


class DerivationTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/'test.sqlite3'
        self.store=Store(self.path)
        self.addCleanup(self.store.close)
        self.client=Mock(spec=Client)
        self.client.derive.side_effect=extraction
        self.worker=derive_queue.DerivationWorker(self.store,self.client)

    def write(self, *, facts=None, terms=None, action='ADD', target=None):
        op=dict(action=action, kind='semantic', text='样本是云杉', quote='样本是云杉')
        if facts is not None:op.update(facts=facts,search_terms=terms or [])
        if target:op['target_id']=target
        receipts,_=self.store.commit('s','样本是云杉；附注在另一条记忆中。',[op])
        return receipts[-1]['id']

    def test_unenriched_write_readable_then_restart_and_index_refresh(self):
        mid=self.write()
        ix=Index(self.store)
        selected,_=ix.search('云杉',hybrid=False)
        self.assertIn(mid,[r['id'] for r in selected])
        original_revision=self.store.revision()
        self.assertEqual(representations.excerpts(self.store.db,mid)[0]['quote'],'样本是云杉')
        with closing(Store(self.path)) as reopened:
            worker=derive_queue.DerivationWorker(reopened,self.client)
            self.assertEqual(worker.run_once(),1)
            self.assertEqual(worker.run_once(),0)
            self.assertEqual(reopened.revision(),original_revision+1)
        ix.sync(hybrid=False)
        self.assertIn('针叶植物',ix.rows[0]['index_text'])
        self.assertEqual(self.client.derive.call_args.args[0][0]['quote'],'样本是云杉')
        self.assertNotIn('附注',str(self.client.derive.call_args))
        rep=representations.representation(self.store.db,mid)
        self.assertEqual(rep['facts'][0]['quote'],'云杉')
        self.assertEqual(rep['status'],'ready')

    def test_ready_core_and_qualifiers_survive_background_additions(self):
        core=dict(subject='采集员',relation='观察',object='样本',quote='样本',condition='实验期间')
        mid=self.write(facts=[core])
        before=representations.representation(self.store.db,mid)['facts']
        self.assertEqual(self.worker.run_once(),1)
        after=representations.representation(self.store.db,mid)
        self.assertTrue(all(f in after['facts'] for f in before))
        self.assertTrue(any(f['relation']=='类别' and f['quote']=='云杉' for f in after['facts']))
        self.assertIn('针叶植物',after['search_terms'])
        self.assertEqual(self.write(facts=[core]),mid)
        self.assertEqual(self.worker.run_once(),0)

    def test_no_model_call_when_complete(self):
        mid=self.write(facts=[dict(subject='样本',relation='类别',object='云杉',quote='云杉')],terms=['云杉'])
        self.assertEqual(self.worker.run_once(),0)
        self.client.derive.assert_not_called()
        self.assertIsNone(self.store.db.execute(
            'SELECT state FROM derivation_jobs WHERE revision_id=?',(mid,)).fetchone())

    def test_concurrent_forget_and_no_duplicate_claim_while_provider_is_blocked(self):
        mid=self.write()
        started, release=threading.Event(),threading.Event()
        def blocked(items):
            started.set()
            if not release.wait(5):
                raise AssertionError('foreground could not acquire store lock')
            return extraction(items)
        self.client.derive.side_effect=blocked
        with ThreadPoolExecutor(1) as pool,closing(Store(self.path)) as other:
            future=pool.submit(self.worker.run_once)
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(derive_queue.DerivationWorker(other,self.client).run_once(),0)
                self.store.forget(mid)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=4),0)
        self.assertEqual(self.client.derive.call_count,1)
        self.assertEqual(representations.excerpts(self.store.db,mid),[])
        self.assertEqual(self.store.db.execute(
            'SELECT COUNT(*) FROM memory_facts WHERE revision_id=?',(mid,)).fetchone()[0],0)

    def test_superseded_revision_cannot_accept_stale_results(self):
        mid=self.write()
        def changed(items):
            self.write(action='UPDATE',target=mid)
            return extraction(items)
        self.client.derive.side_effect=changed
        self.assertEqual(self.worker.run_once(),0)
        self.assertEqual([r['id'] for r in self.store.memories()],[mid+1])
        self.assertEqual(representations.representation(self.store.db,mid+1)['facts'],[])
        self.client.derive.side_effect=extraction
        self.assertEqual(self.worker.run_once(),1)

    def test_same_revision_content_change_invalidates_inflight_extraction(self):
        mid=self.write()
        def edit_while_running(items):
            # Simulate metadata repair by a second writer, retaining the revision id.
            with self.store.db:
                self.store.db.execute("UPDATE memories SET content_hash='corrected' WHERE id=?", (mid,))
            return extraction(items)
        self.client.derive.side_effect=edit_while_running
        self.assertEqual(self.worker.run_once(),0)
        self.assertEqual(self.store.db.execute('SELECT state FROM derivation_jobs').fetchone()[0],'pending')
        self.assertEqual(representations.representation(self.store.db,mid)['facts'],[])
        self.client.derive.side_effect=extraction
        self.assertEqual(self.worker.run_once(),1)

    def test_expiry_during_inference_drops_result_before_periodic_expiry_scan(self):
        mid=self.write()
        def expire_while_running(items):
            with self.store.db:
                self.store.db.execute("UPDATE memories SET expires_at='2000-01-01T00:00:00Z' WHERE id=?", (mid,))
            return extraction(items)
        self.client.derive.side_effect=expire_while_running
        self.assertEqual(self.worker.run_once(),0)
        self.assertEqual(representations.representation(self.store.db,mid)['facts'],[])
        self.assertIsNone(self.store.db.execute('SELECT 1 FROM derivation_jobs').fetchone())

    def test_bad_payload_limited_retries_and_explicit_recovery(self):
        mid=self.write()
        self.client.derive.side_effect=lambda batch:[dict(id=mid,search_terms=['bad'],
            facts=[dict(subject='a',relation='b',object='c',quote='无此依据')])]
        for attempt in range(1,self.worker.MAX_ATTEMPTS+1):
            self.assertEqual(self.worker.run_once(),0)
            self.assertEqual(self.worker.run_once(),0)  # persisted backoff
            self.assertEqual(self.client.derive.call_count,attempt)
            with self.store.db:self.store.db.execute('UPDATE derivation_jobs SET available_at=0')
        self.assertEqual(self.store.db.execute('SELECT state FROM derivation_jobs').fetchone()[0],'failed')
        self.assertEqual(representations.representation(self.store.db,mid)['facts'],[])
        with self.store.db:
            self.assertTrue(derive_queue.retry(self.store.db,mid))
        self.client.derive.side_effect=extraction
        self.assertEqual(self.worker.run_once(),1)

    def test_retries_isolate_failed_batch_members(self):
        good=self.write()
        extra=dict(action='ADD',kind='semantic',text='雪松',quote='雪松')
        bad=self.store.commit('s','雪松',[extra])[0][0]['id']
        sizes=[]
        def derive(items):
            sizes.append(len(items))
            if any(item['id']==bad for item in items):
                raise ValueError('one malformed extraction')
            return extraction(items)
        self.client.derive.side_effect=derive
        self.assertEqual(self.worker.run_once(),0)
        with self.store.db:self.store.db.execute('UPDATE derivation_jobs SET available_at=0')
        self.assertEqual(self.worker.run_once(),1)
        self.assertEqual(self.worker.run_once(),0)
        self.assertEqual(sizes,[2,1,1])
        self.assertEqual(representations.representation(self.store.db,good)['status'],'ready')
        self.assertEqual(self.store.db.execute('SELECT state FROM derivation_jobs WHERE revision_id=?',(bad,)).fetchone()[0],'pending')

    def test_abandoned_lease_is_recovered_by_new_worker(self):
        self.write()
        self.assertTrue(self.worker._claim(time.time()-self.worker.LEASE_SECONDS-10,'old-process'))
        with closing(Store(self.path)) as other:
            self.assertEqual(derive_queue.DerivationWorker(other,self.client).run_once(),1)
        self.client.derive.assert_called_once()

    def test_service_automatically_resumes_queued_writes(self):
        root=Path(self.directory.name)/'runtime'
        with closing(Store(root/'data/live.sqlite3',root/'logs/turns.sqlite3')) as seed:
            seed.commit('s','是云杉',[dict(action='ADD',kind='semantic',text='样本类别',quote='是云杉')])
        cfg={'MANAGER_MODEL':'offline','MANAGER_BASE_URL':'https://unused.invalid'}
        with patch('v3.src.backend.service.models.config',return_value=cfg), \
             patch('v3.src.backend.service.models.Client',return_value=self.client), \
             patch.object(derive_queue.DerivationWorker,'IDLE_SECONDS',0), \
             patch.object(Store,'schedule_review'):
            service=SecretaryService(root)
        with closing(service._store) as running:
            end=time.monotonic()+3
            state=''
            while time.monotonic()<end:
                with running.lock:
                    state=running.db.execute('SELECT state FROM derivation_jobs').fetchone()[0]
                if state=='done':break
                time.sleep(.02)
            self.assertEqual(state,'done')
            self.assertEqual(representations.representation(running.db,1)['facts'][0]['quote'],'云杉')

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v3.src.backend.engine import Engine
from v3.src.backend.models import Client, before_model_use
from v3.src.backend.query_plan import parse_plan
from v3.src.backend.retrieval import Index
from v3.src.backend.store import Store


class Offline(Client):
    def __init__(self):
        super().__init__({})
        self.on_intent=lambda text:None
        self.on_plan=lambda text,candidates:None
        self.on_reply=lambda text:None

    def decompose(self,text,history,habits=()):
        self.on_intent(text)
        item=dict(id='q',kind='query',quote=text,goal=text)
        if text.startswith('写入'):
            item.update(id='w',kind='memory',purpose='assert')
        return [item],{}

    def plan(self,text,candidates,raw,history,tasks,items,*args):
        self.on_plan(text,candidates)
        if items[0]['kind']=='memory':
            return [dict(action='ADD',intent_id='w',kind='semantic',text=text,quote=text,
                         facts=[dict(subject='我',relation='代号',object='X',quote=text,basis_id='w',verified=True)])],dict(queries=[],intent_check={})
        return [],dict(intent_check={},queries=[dict(intent_id='q',query=text,
            plan=parse_plan(dict(operation='lookup',requested_fields=[],budget={'followups':0})))])

    def reply(self,messages):
        text=messages[-1]['content']
        self.on_reply(text)
        return '答：'+text.splitlines()[0],{}


class TurnConcurrencyTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'main.db'
        self.store=Store(self.path,Path(tmp.name)/'logs'/'turns.sqlite3')
        self.addCleanup(self.store.close)

    def test_shared_engine_direct_calls_overlap_and_out_of_order_answers_keep_their_trace(self):
        both_read=threading.Barrier(2)
        fast_done=threading.Event()
        client=Offline()
        client.on_intent=lambda _:both_read.wait(timeout=5)
        def respond(text):
            if '先问' in text:
                self.assertTrue(fast_done.wait(5))
        client.on_reply=respond
        engine=Engine(self.store,client)
        one=self.store.reserve_request('s','one','先问')
        two=self.store.reserve_request('s','two','后问')
        self.assertLess(one['user_message_id'],two['user_message_id'])
        self.assertTrue(one['created'])
        self.assertFalse(self.store.reserve_request('s','one','先问')['created'])
        with ThreadPoolExecutor(2) as pool:
            later=pool.submit(engine.turn,'s','后问',request_id='two',hybrid=False)
            early=pool.submit(engine.turn,'s','先问',request_id='one',hybrid=False)
            try:
                b=later.result(timeout=9)
            finally:
                fast_done.set()
            a=early.result(timeout=8)
        self.assertLess(b['answer_message_id'],a['answer_message_id'])
        self.assertEqual((a['answer'],b['answer']),('答：先问','答：后问'))
        for req,result in [(one,a),(two,b)]:
            row=self.store.request_info(req['request_id'])
            self.assertEqual((row['status'],row['user_message_id'],row['answer_message_id']),
                             ('completed',req['user_message_id'],result['answer_message_id']))
        traces=[json.loads(r[0]) for r in self.store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id')]
        self.assertEqual([(t['request_id'],t['input']) for t in traces],[('two','后问'),('one','先问')])
        replay=engine.turn('s','先问',request_id='one',hybrid=False)
        self.assertEqual(replay['answer_message_id'],a['answer_message_id'])
        self.assertEqual(len(self.store.history('s')),4)

    def test_pending_writer_releases_reader_after_commit_and_records_wait_separately(self):
        writer_plans=threading.Event();release=threading.Event();waiting=threading.Event()
        stages=[];visible=[]
        client=Offline()
        def on_plan(text,candidates):
            if text.startswith('写入'):
                writer_plans.set()
                self.assertTrue(release.wait(6))
            else:
                visible.extend(r['text'] for r in candidates)
        client.on_plan=on_plan
        def progress(label):
            if label.startswith('等待前一条'):
                waiting.set()
            stages.append(label)
        engine=Engine(self.store,client)
        self.store.reserve_request('s','write','写入代号 X')
        self.store.reserve_request('s','read','查代号')
        with ThreadPoolExecutor(2) as pool:
            w=pool.submit(engine.turn,'s','写入代号 X',request_id='write',hybrid=False)
            self.assertTrue(writer_plans.wait(4))
            r=pool.submit(engine.turn,'s','查代号',request_id='read',hybrid=False,progress=progress)
            try:
                self.assertTrue(waiting.wait(4))
            finally:
                release.set()
            w.result(timeout=6);r.result(timeout=6)
        self.assertIn('写入代号 X',visible)
        self.assertEqual(stages.count('等待前一条消息的写入结果'),1)

    def test_revocation_while_reading_invalidates_answer_and_its_log(self):
        self.store.commit('seed','私密事实',[dict(action='ADD',kind='semantic',quote='私密事实',text='私密事实')])
        in_reply=threading.Event();release=threading.Event();client=Offline()
        def respond(text):
            in_reply.set()
            self.assertTrue(release.wait(5))
        client.on_reply=respond
        with closing(self.store.fork()) as worker,ThreadPoolExecutor(1) as pool:
            task=pool.submit(Engine(worker,client).turn,'s','查私密事实',request_id='revoked',hybrid=False)
            self.assertTrue(in_reply.wait(5))
            try:
                self.store.forget(1)
            finally:
                release.set()
            with self.assertRaises(RuntimeError):task.result(timeout=4)
        req=self.store.request_info('revoked')
        self.assertEqual((req['status'],req['answer_message_id']),('failed',None))
        self.assertFalse(self.store.db.execute('SELECT 1 FROM logs.turn_context').fetchone())
        self.assertFalse(self.store.history('s'))

    def test_inflight_encoding_cannot_recreate_revoked_vector(self):
        for word in ('密语','无关项'):
            self.store.commit('seed',word,[dict(action='ADD',kind='semantic',quote=word,text=word)])
        started=threading.Event();release=threading.Event()
        class Delayed:
            def encode(s,texts,**kwargs):
                if not started.is_set():
                    started.set()
                    self.assertTrue(release.wait(5))
                return np.repeat([[1.,0.]],len(texts),axis=0)
        with closing(self.store.fork()) as worker,ThreadPoolExecutor(1) as pool:
            task=pool.submit(Index(worker,embedder=Delayed()).search,'测试')
            self.assertTrue(started.wait(4))
            try:self.store.forget(1)
            finally:release.set()
            rows,_=task.result(timeout=4)
        self.assertEqual([r['id'] for r in rows],[2])
        self.assertFalse(self.store.db.execute('SELECT 1 FROM embeddings WHERE memory_id=1').fetchone())

    def test_pre_dispatch_guard_and_failed_process_recovery(self):
        self.store.reserve_request('s','abandoned','旧消息')
        self.store.db.execute('UPDATE turn_requests SET owner_pid=2147483647')
        self.store.db.commit()
        self.assertEqual(self.store.recover_abandoned('s'),1)
        self.assertEqual(self.store.request_info('abandoned')['status'],'failed')
        self.store.reserve_request('s','alive','新消息')
        self.assertEqual(self.store.recover_abandoned('s'),0)
        self.store.claim_request('alive')
        self.store.commit('control','清理',[dict(action='CLEAR_CONTEXT')])
        client=Client(dict(ANSWER_BASE_URL='https://example.invalid',ANSWER_MODEL='mock'))
        guard=before_model_use.set(lambda:self.store.guard_request('alive'))
        try:
            with patch.object(client.session,'post',side_effect=AssertionError('stale dispatch')) as transport:
                with self.assertRaisesRegex(RuntimeError,'来源权限'):
                    client.call('ANSWER',[dict(role='user',content='旧原文')])
                transport.assert_not_called()
        finally:
            before_model_use.reset(guard)

    def test_pending_choice_uses_submission_order_when_replies_finish_in_reverse(self):
        a=self.store.reserve_request('s','slow','旧问题')
        b=self.store.reserve_request('s','fast','新问题')
        self.store.claim_request('slow');self.store.claim_request('fast')
        new_choice=[{'logical':2,'title':'新的待确认事项'}]
        self.store.add_answer('s','新选择',user_message=b['user_message_id'],choices=new_choice,request_id='fast')
        self.store.add_answer('s','旧选择',user_message=a['user_message_id'],
                              choices=[{'logical':1,'title':'过时的事项'}],request_id='slow')
        self.assertEqual(self.store.pending_changes('s')['choices'],new_choice)
        self.store.reserve_request('s','confirmation','对')
        self.store.reserve_request('s','another','另一个问题')
        self.store.claim_request('confirmation');self.store.claim_request('another')
        self.assertEqual(self.store.pending_changes('s','confirmation')['choices'],new_choice)
        self.assertIsNone(self.store.pending_changes('s','another'))

    def test_early_request_schema_upgrades_once_and_forks_keep_the_log_path(self):
        self.store.reserve_request('s','early','保留')
        with self.store.db:
            self.store.db.execute('ALTER TABLE turn_requests DROP COLUMN snapshot_ready')
        with closing(Store(self.path,self.store.log_path)) as root:
            self.assertEqual(root.request_info('early')['snapshot_ready'],0)
            with patch('v3.src.backend.provenance.migrate',side_effect=AssertionError('fork must not migrate')):
                with closing(root.fork()) as child:
                    self.assertIsNot(child.db,root.db)
                    self.assertEqual(child.log_path,root.log_path)
                    self.assertFalse(child.reserve_request('s','early','保留')['created'])

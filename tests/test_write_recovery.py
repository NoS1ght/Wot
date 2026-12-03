import json
import sqlite3
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v3.src.backend import relation_catalog, write_jobs
from v3.src.backend.models import Client
from v3.src.backend.store import Store


class WriteRecoveryTests(unittest.TestCase):
    def test_extended_quote_only_allows_declared_source_chain(self):
        from v3.src.backend.models import quote_supported
        items={key:dict(id=key,quote=quote,context_refs=refs) for key,quote,refs in
               [('a','甲交给我钥匙',[]),('b','我们约好布置展厅',['a']),('c','并准备茶',['b'])]}
        self.assertTrue(quote_supported('甲交给我钥匙，我们约好布置展厅，并准备茶',items['c'],items))
        self.assertFalse(quote_supported('甲交给我钥匙，他说茶过期了，我们约好布置展厅，并准备茶',items['c'],items))

    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/'isolated.db'
        self.store=Store(self.path)
        self.addCleanup(self.store.close)
        self.text='我完成了报告。我喜欢热茶。'
        self.uid=self.store.reserve_request('test','r',self.text)['user_message_id']
        self.store.claim_request('r')
        self.op=dict(action='ADD',intent_id='i',kind='semantic',text='我喜欢热茶',quote='我喜欢热茶',
            facts=[dict(subject='我',relation='enjoys',object='热茶',quote='我喜欢热茶')])

    def queue(self,*groups):
        return write_jobs.enqueue(self.store,'test','r',self.uid,groups)

    def compare(self,verdict):
        from v3.src.backend.transcript import page
        old='我原先喜欢冰茶'
        mid=self.store.commit('old',old,[dict(self.op,text=old,quote=old,facts=[])])[0][0]['id']
        proposed=dict(self.op,action='UPDATE',target_id=mid,matches=[mid])
        key,=write_jobs.enqueue(self.store,'test','r',self.uid,[[proposed]],state='compare')
        self.store.add_answer('test','已收到',[],[],self.uid,request_id='r')
        row=self.store.db.execute('select * from memory_write_jobs where job_key=?',(key,)).fetchone()
        client=Client({})
        with patch.object(client,'call',return_value=(json.dumps({'decision':verdict}),{})):
            write_jobs.compare_after_reply(self.store,client,row)
            write_jobs.compare_after_reply(self.store,client,row)
        client.session.close()
        return mid,key,page(self.store.db,'test')[0]

    def test_post_reply_comparison_asks_once_then_accepts_user_confirmation(self):
        from v3.src.backend.engine import Engine
        mid,key,bubbles=self.compare('conflict')
        self.assertEqual(len(bubbles),3)
        self.assertIn('我原先喜欢冰茶',bubbles[-1]['s'])
        self.assertIn('我喜欢热茶',bubbles[-1]['s'])
        self.assertEqual(self.store.memories()[0]['id'],mid)
        client=Client({})
        self.addCleanup(client.session.close)
        result=Engine(self.store,client).turn('test','确认',hybrid=False)
        self.assertTrue(result['mutated'])
        self.assertEqual([r['text'] for r in self.store.memories()],['我喜欢热茶'])

    def test_post_reply_compatible_keeps_both_without_question(self):
        mid,key,bubbles=self.compare('compatible')
        self.assertEqual(len(bubbles),2)
        write_jobs.apply(self.store,key,foreground=False)
        self.assertEqual(len(self.store.memories()),2)

    def test_model_refusal_does_not_lose_source_and_later_equivalence_merges(self):
        db=self.store.db
        db.relation_encoder=lambda texts:np.ones((len(texts),1),dtype='float32')
        db.relation_judge=lambda *args: (_ for _ in ()).throw(RuntimeError('transport unavailable'))
        key,=self.queue([self.op])
        first,_=write_jobs.apply(self.store,key,foreground=True)
        self.assertEqual(first[0]['action'],'ADD')
        rid=db.execute('SELECT relation_id FROM relation_review').fetchone()[0]
        target=db.execute("INSERT INTO relation_catalog(name,description) VALUES('likes','偏好')").lastrowid
        db.commit()
        db.relation_judge=lambda *args:dict(id=target,alias=True)
        self.assertTrue(relation_catalog.review_one(self.store))
        fact=db.execute('SELECT f.relation_id,f.qualifiers,q.quote FROM fact_entries f JOIN quoted_ranges q ON q.id=f.ref_id').fetchone()
        self.assertEqual((fact[0],json.loads(fact[1])['original_relation'],fact[2]),(target,'enjoys','我喜欢热茶'))
        self.assertEqual(tuple(db.execute('SELECT * FROM relation_redirect').fetchone()),(rid,target))
        self.assertEqual(relation_catalog.resolve(db,'enjoys',{}),(target,'likes'))

    def test_description_optional(self):
        client=Client({})
        self.addCleanup(client.session.close)
        with patch.object(client,'call',return_value=('{"id":null,"alias":false}',{})):
            self.assertEqual(relation_catalog.judge(client,'new_relation',{},[])['description'],'new relation')

    def test_restart_replays_once_and_local_failure_does_not_rollback_other_group(self):
        bad=dict(self.op,intent_id='broken',quote='不是本轮原句')
        a,b=self.queue([bad],[self.op])
        self.assertEqual(write_jobs.apply(self.store,a,foreground=True)[0][0]['action'],'OPERATION_FAILED')
        self.store.fail_request('r')
        with closing(Store(self.path)) as reopened:
            receipt,_=write_jobs.apply(reopened,b,foreground=False)
            self.assertEqual(write_jobs.apply(reopened,b,foreground=False)[0],receipt)
            self.assertEqual(reopened.db.execute('SELECT count(*) FROM memories').fetchone()[0],1)
            self.assertEqual(dict(reopened.db.execute('SELECT state,count(*) FROM memory_write_jobs GROUP BY state')),
                             {'review':1,'done':1})
            reopened.delete_session('test')
            self.assertFalse(reopened.db.execute('SELECT 1 FROM memory_write_jobs').fetchone())

    def test_worker_automatically_resumes_a_committed_checkpoint(self):
        key,=self.queue([self.op])
        self.store.fail_request('r')
        client=Client({})
        self.addCleanup(client.session.close)
        with closing(Store(self.path)) as restarted:
            worker=write_jobs.Recovery(restarted,client)
            try:
                until=time.monotonic()+8
                while time.monotonic()<until:
                    state=restarted.db.execute('SELECT state FROM memory_write_jobs WHERE job_key=?',(key,)).fetchone()[0]
                    if state=='done':break
                    time.sleep(.05)
                self.assertEqual(state,'done')
                self.assertEqual(len(restarted.memories()),1)
            finally:
                worker.close()

    def test_changed_temporary_ids_do_not_duplicate_a_journal_effect(self):
        first,=self.queue([self.op])
        second,=self.queue([dict(self.op,intent_id='new_split_id')])
        self.assertEqual(first,second)
        write_jobs.apply(self.store,first,foreground=True)
        write_jobs.apply(self.store,second,foreground=True)
        self.assertEqual(len(self.store.memories()),1)

    def test_busy_writer_waits_and_dependency_failure_is_atomic(self):
        key,=self.queue([self.op])
        with closing(sqlite3.connect(self.path)) as blocker,closing(self.store.fork()) as worker,ThreadPoolExecutor(1) as pool:
            worker.db.execute('PRAGMA busy_timeout=10')
            blocker.execute('BEGIN IMMEDIATE')
            job=pool.submit(write_jobs.apply,worker,key,foreground=True)
            time.sleep(.12)
            self.assertFalse(job.done())
            self.assertEqual(self.store.db.execute('SELECT count(*) FROM memories').fetchone()[0],0)
            blocker.commit()
            self.assertEqual(job.result(timeout=4)[0][0]['action'],'ADD')
        left=dict(self.op,intent_id='p',text='我完成了报告',quote='我完成了报告',facts=[])
        right=dict(self.op,intent_id='child',quote='无此原文')
        groups=write_jobs.components([left,right],{'p':{},'child':{'depends_on':['p']}})
        self.assertEqual(len(groups),1)
        dependent,=self.queue(*groups)
        self.assertEqual(write_jobs.apply(self.store,dependent,foreground=True)[0][0]['action'],'OPERATION_FAILED')
        self.assertEqual(len(self.store.memories()),1)

    def test_target_revalidated_after_wait(self):
        record=self.store.commit('old','约好提交报告',[dict(action='ADD',kind='episode',state='plan',
                text='约好提交报告',quote='约好提交报告')])[0][0]['id']
        op=dict(action='PLAN_STATUS',intent_id='s',target_id=record,status='completed',quote='我完成了报告')
        key,=self.queue([op])
        self.store.commit('other','书面版已经交了',[dict(op,status='submitted',quote='书面版已经交了')])
        self.assertEqual(write_jobs.apply(self.store,key,foreground=True)[0][0]['action'],'OPERATION_FAILED')
        self.assertEqual(self.store.db.execute('SELECT status FROM current_plan_status').fetchone()[0],'submitted')

    def test_unrelated_planned_resources_do_not_wait_for_other_turn(self):
        self.store.wait_for_prior_effects('r',resources={'revision:1'})
        with closing(self.store.fork()) as worker,ThreadPoolExecutor(1) as pool:
            worker.reserve_request('test','other','另一条计划')
            worker.claim_request('other')
            pool.submit(worker.wait_for_prior_effects,'other',resources={'revision:2'}).result(timeout=2)
            worker.reserve_request('test','same','同一条计划')
            worker.claim_request('same')
            future=pool.submit(worker.wait_for_prior_effects,'same',resources={'revision:1'})
            time.sleep(.12)
            self.assertFalse(future.done())
            self.store.request_phase('r','ready')
            future.result(timeout=2)

    def test_reextract_failed_assertion_without_losing_original_source(self):
        item=dict(id='i',kind='memory',purpose='assert',quote=self.op['quote'],goal=self.op['text'])
        key,=write_jobs.enqueue(self.store,'test','r',self.uid,[[item]],state='replan')
        self.store.fail_request('r')
        row=self.store.db.execute('SELECT * FROM memory_write_jobs WHERE job_key=?',(key,)).fetchone()
        client=Client({})
        self.addCleanup(client.session.close)
        with patch.object(client,'plan',return_value=([dict(self.op,slot='tea')],{})):
            write_jobs.retry_fact(self.store,client,row)
        receipt,_=write_jobs.apply(self.store,key,foreground=False)
        self.assertEqual(self.store.evidence(receipt[0]['id'])[0]['message_id'],self.uid)
        self.assertEqual(self.store.memories()[0]['slot'],'tea')
        self.assertEqual(write_jobs.apply(self.store,key,foreground=False)[0],receipt)
        self.assertEqual(len(self.store.memories()),1)

    def test_slot_recovery_rechecks_current_value_in_transaction(self):
        item=dict(id='i',kind='memory',purpose='assert',quote=self.op['quote'],goal=self.op['text'])
        key,=write_jobs.enqueue(self.store,'test','r',self.uid,[[item]],state='replan')
        self.store.add_answer('test','已收到',[],[],self.uid,request_id='r')
        def job():
            return self.store.db.execute('SELECT * FROM memory_write_jobs WHERE job_key=?',(key,)).fetchone()
        client=Client({})
        self.addCleanup(client.session.close)
        op=dict(self.op,slot='tea')
        with patch.object(client,'plan',return_value=([op],{})):
            write_jobs.retry_fact(self.store,client,job())
        self.assertEqual(job()['state'],'pending')
        old='我喜欢冷茶'
        old_op=dict(op,text=old,quote=old,facts=[dict(op['facts'][0],object='冷茶',quote=old)])
        mid=self.store.commit('other',old,[old_op])[0][0]['id']
        receipt,changed=write_jobs.apply(self.store,key,foreground=False)
        self.assertFalse(changed)
        self.assertEqual(receipt[0]['action'],'REVIEW_QUEUED')
        self.assertEqual(job()['state'],'compare')
        self.assertEqual(json.loads(job()['payload'])['operations'][0]['target_id'],mid)
        self.assertEqual([r['text'] for r in self.store.memories()],[old])

    def test_referring_fact_uses_local_quote_with_separate_subject_source(self):
        from v3.src.backend.models import narrow_fact_quotes,operation_problem
        ref='阿宁来了'
        local='不吃香菜'
        text=ref+'，喜欢喝茶，'+local
        item=dict(id='p',kind='memory',purpose='assert',quote=local,context_refs=['s'],triple=['阿宁','不吃','香菜'])
        items={'s':dict(id='s',quote=ref),'p':item}
        fact=dict(subject='阿宁',relation='不吃',object='香菜',basis_id='p',verified=True,quote=text)
        for obj,expected in [('茶',text),('香菜',local)]:
            op=dict(action='ADD',intent_id='p',quote=text,facts=[dict(fact,object=obj)])
            narrow_fact_quotes(op,items,text)
            self.assertEqual(op['facts'][0]['quote'],expected)
            self.assertEqual(operation_problem(op,items,set(),set()) is None,obj=='香菜')

    def test_recovered_slot_update_is_compared_and_independent_add_can_commit(self):
        old='我喜欢冷茶'
        stored=dict(self.op,slot='tea',text=old,quote=old,facts=[dict(self.op['facts'][0],object='冷茶',quote=old)])
        mid=self.store.commit('old',old,[stored])[0][0]['id']
        item=dict(id='i',kind='memory',purpose='assert',quote=self.text,goal='记下陈述')
        key,=write_jobs.enqueue(self.store,'test','r',self.uid,[[item]],state='replan')
        self.store.add_answer('test','收到',[],[],self.uid,request_id='r')
        proposed=dict(self.op,action='UPDATE',slot='tea',target_id=mid,matches=[mid])
        done='我完成了报告'
        separate=dict(self.op,text=done,quote=done,facts=[dict(subject='我',relation='完成',object='报告',quote=done)])
        client=Client({})
        self.addCleanup(client.session.close)
        row=self.store.db.execute('SELECT * FROM memory_write_jobs WHERE job_key=?',(key,)).fetchone()
        with patch.object(client,'plan',return_value=([proposed,separate],{})):
            write_jobs.retry_fact(self.store,client,row)
        jobs=dict(self.store.db.execute('SELECT state,job_key FROM memory_write_jobs'))
        self.assertEqual(jobs['compare'],key)
        write_jobs.apply(self.store,jobs['pending'],foreground=False)
        self.assertEqual({r['text'] for r in self.store.memories()},{old,done})

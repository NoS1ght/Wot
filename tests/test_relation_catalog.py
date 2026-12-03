import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from v3.src.backend import query_plan, relation_catalog as catalog, representations
from v3.src.backend.retrieval import Index
from v3.src.backend.store import Store


class RelationReplay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name) / 'isolated.sqlite')
        self.addCleanup(self.store.close)
        self.db = self.store.db
        self.mid = self.write('preferred_address','用户','请称呼我为用户')
        self.db.relation_encoder = lambda texts: np.ones((len(texts),1),dtype=np.float32)
        self.db.relation_judge = Mock(side_effect=self.decide)

    def decide(self,name,context,rows):
        hit = next((r for r in rows if r['name']=='preferred_address'),None)
        equivalent = name in ('address_as','称谓') and hit
        return dict(id=hit['id'] if equivalent else None,alias=name=='address_as',description=name)

    def write(self,name,value,quote,target=None,condition=None):
        fact=dict(subject='用户',relation=name,object=value,quote=quote,condition=condition)
        op=dict(action='UPDATE' if target else 'ADD',kind='semantic',slot='',text=quote,
                quote=quote,facts=[fact])
        if target:
            op['target_id']=target
        receipts,_=self.store.commit('session',quote,[op])
        return receipts[-1]['id']

    def test_lookup_and_followup_are_read_only_then_update_reuses_id(self):
        plan=dict(operation='lookup',entities=['用户'],requested_fields=['address_as'],
                  filters=dict(subject='用户',relation='address_as'),time_constraints=[],view='current',
                  completeness='sufficient',evidence_detail='facts',ambiguities=[],subqueries=[],budget={})
        for question in ('以前我让你怎么称呼我','我的称呼偏好'):
            _,out=query_plan.execute(self.store,Index(self.store),plan,question,False,[],None)
            self.assertEqual(out['exact_ids'],[self.mid])
        self.assertFalse(self.db.execute('SELECT * FROM relation_alias').fetchall())
        mid=self.write('address_as','why','请称呼我为why',self.mid)
        old,new=[representations.representation(self.db,i)['facts'][0] for i in (self.mid,mid)]
        self.assertEqual(old['relation_id'],new['relation_id'])
        self.assertEqual(new['object'],'why')
        calls=self.db.relation_judge.call_count
        self.assertEqual(catalog.resolve(self.db,'address_as',''),(old['relation_id'],'preferred_address'))
        self.assertEqual(calls,self.db.relation_judge.call_count)

    def test_identical_inflight_judgments_are_shared_only_within_this_turn(self):
        entered, release = Event(), Event()
        def decide(*args):
            entered.set()
            self.assertTrue(release.wait(3))
            return dict(id=None, alias=False)
        self.db.relation_judge = Mock(side_effect=decide)
        args = (self.db, '属性', '问题', [dict(id=1, name='关系')])
        with catalog.request_judgments(), ThreadPoolExecutor(2) as pool:
            first = pool.submit(copy_context().run, catalog.query_judgment, *args)
            self.assertTrue(entered.wait(3))
            second = pool.submit(copy_context().run, catalog.query_judgment, *args)
            release.set()
            self.assertEqual(first.result(), second.result())
            catalog.query_judgment(*args)
            self.assertEqual(self.db.relation_judge.call_count, 1)
            catalog.query_judgment(self.db, args[1], '另一语境', args[3])
            catalog.query_judgment(*args[:3], [dict(id=1, name='另一个关系')])
        with catalog.request_judgments():
            catalog.query_judgment(*args)
        self.assertEqual(self.db.relation_judge.call_count, 4)

    def test_failed_judgment_can_be_retried(self):
        self.db.relation_judge.side_effect = [RuntimeError('temporary'), dict(id=None,alias=False)]
        with catalog.request_judgments():
            self.assertIsNone(catalog.resolve(self.db,'new','q'))
            self.assertIsNone(catalog.resolve(self.db,'new','q'))
            self.assertIsNone(catalog.resolve(self.db,'new','q'))
        self.assertEqual(self.db.relation_judge.call_count, 2)

    def test_direction_conditions_and_contextual_alias(self):
        a=self.write('lends_to','林','周一借给林',condition='周一')
        b=self.write('borrows_from','林','周一找林借',condition='周一')
        c=self.write('lends_to','林','周六借给林',condition='周六')
        self.assertEqual(len({a,b,c}),3)
        facts=[representations.representation(self.db,i)['facts'][0] for i in (a,b,c)]
        self.assertNotEqual(facts[0]['relation_id'],facts[1]['relation_id'])
        self.assertEqual(facts[0]['relation_id'],facts[2]['relation_id'])
        self.write('称谓','甲','信里请叫我甲')
        self.assertFalse(self.db.execute("SELECT * FROM relation_alias WHERE alias='称谓'").fetchall())

    def test_unknown_predicate_expands_without_registering_or_counting_unverified_hits(self):
        before=self.db.total_changes
        plan=dict(operation='aggregate',entities=['用户'],requested_fields=[],
                  filters=dict(subject='用户',relation='unknown_predicate',function='count'),
                  time_constraints=[],view='current',completeness='complete',evidence_detail='facts',
                  ambiguities=[],subqueries=[],budget={})
        _,out=query_plan.execute(self.store,Index(self.store),plan,'有几条',False,[],None)
        self.assertEqual(out['hits'],[self.mid])
        self.assertEqual(out['coverage'],'partial')
        self.assertNotIn('aggregate',out)
        self.assertEqual(self.db.total_changes,before)

    def test_existing_facts_are_migrated_once_without_model_calls(self):
        with self.db:
            self.db.execute('ALTER TABLE fact_entries DROP COLUMN relation_id')
            self.db.execute('DROP TABLE relation_alias')
            self.db.execute('DROP TABLE relation_review')
            self.db.execute('DROP TABLE relation_redirect')
            self.db.execute('DROP TABLE relation_catalog')
        catalog.install(self.db)
        first=representations.representation(self.db,self.mid)['facts'][0]
        catalog.install(self.db)
        self.assertEqual(first,representations.representation(self.db,self.mid)['facts'][0])
        self.assertIsInstance(first['relation_id'],int)
        self.db.relation_judge.assert_not_called()

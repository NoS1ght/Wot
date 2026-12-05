import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v3.src.backend.engine import Engine
from v3.src.backend.evidence import ordinary_fact_query, recall_summary
from v3.src.backend.models import Client
from v3.src.backend.query_plan import parse_plan
from v3.src.backend.retrieval import QWEN_MODEL, QWEN_QUERY_PREFIX, curve_cutoff, merge_query_scores
from v3.src.backend.store import Store


class DualLookupTests(unittest.TestCase):
    def test_two_cuts_then_union_no_second_cut_or_weak_padding(self):
        ids=[1,2,3,4]
        a=dict(zip(ids,[.72,.68,.42,.21]))
        b=dict(zip(ids,[.18,.76,.23,.63]))
        ranked,r=merge_query_scores(ids,[('a',a),('b',b)],lambda _: (2,'test'),.4)
        self.assertEqual(ranked,[2,1,4])
        self.assertEqual([v['effective_ids'] for v in r['lanes']],[[1,2],[2,4]])
        self.assertEqual(r['fallback_ids'],[])
        ranked,r=merge_query_scores(ids,[('a',a),('b',b)],lambda _: (1,'test'),.75)
        self.assertEqual(ranked,[2])
        self.assertEqual(r['fallback_ids'],[])

    def test_weak_union_and_empty_population(self):
        ids=list(range(1,6))
        ranked,r=merge_query_scores(ids, [('a',dict(zip(ids,[.31,.20,.11,.1,0]))),
            ('b',dict(zip(ids,[0,.29,.33,.28,.02])))],curve_cutoff,.4)
        self.assertEqual(ranked,[3,1,2])
        self.assertEqual(r['fallback_ids'],ranked)
        self.assertEqual(r['effective_count'],0)
        self.assertIn('有效召回 0 条，保底补入 3 条',recall_summary(r,len(ranked)))
        self.assertEqual(merge_query_scores([], [('a',{})],curve_cutoff,.4)[0],[])

    def test_plan_dependencies_keep_the_followup_workflow(self):
        q=dict(intent_id='q',query='改写',plan=parse_plan({'operation':'lookup'}))
        items={'q':dict(quote='问题',kind='query')}
        self.assertTrue(ordinary_fact_query(q,items))
        self.assertFalse(ordinary_fact_query(q,{**items,'t':dict(kind='task',depends_on=['q'])}))
        for change in ({'subqueries':[{'id':'x'}]},{'completeness':'complete'},{'view':'history'},
                       {'operation':'relation'},{'evidence_detail':'raw'}):
            self.assertFalse(ordinary_fact_query(dict(q,plan={**q['plan'],**change}),items))

    def test_engine_sends_batched_query_then_only_checks_joint_top_three(self):
        self.check_weak_candidates(direct=False)

    def test_direct_route_delivers_weak_candidates_without_classifying_them(self):
        self.check_weak_candidates(direct=True)

    def check_weak_candidates(self,direct):
        text='设备是什么颜色'
        rewrite='设备 配色'
        embedded=[]
        class Vectors:
            def encode(self,texts,**kwargs):
                embedded.append(list(texts))
                vectors=[]
                for t in texts:
                    if t.startswith(QWEN_QUERY_PREFIX):
                        vectors.append([1,0,0] if t==QWEN_QUERY_PREFIX+text else [0,1,0])
                    else:
                        mid=int(t.split()[0])
                        x,y=[(.31,.10),(.20,.29),(.11,.33),(.10,.28),(.05,.02)][mid-1]
                        vectors.append([x,y,np.sqrt(1-x*x-y*y)])
                return np.array(vectors,dtype='float32')
        with tempfile.TemporaryDirectory() as folder,closing(Store(Path(folder)/'s.db')) as db:
            for i in range(1,6):
                s=str(i)
                db.commit('old',s,[dict(action='ADD',kind='semantic',text=s,quote=s)])
            client=Client(dict(MANAGER_BASE_URL='http://offline.invalid',MANAGER_MODEL='fixture',MEMORY_EVIDENCE_TIERS='on'))
            if direct:
                client.settings['WOT_DUAL_DIRECT']='1'
            client.settings['WOT_RELEVANCE_PROVIDER']='local'
            self.addCleanup(client.session.close)
            app=Engine(db,client,QWEN_MODEL,Vectors())
            q=dict(intent_id='q',query=rewrite,plan=parse_plan(dict(operation='lookup',requested_fields=['颜色'])))
            checked=[]
            def call(channel,msgs):
                if channel=='EVIDENCE':
                    batch=json.loads(msgs[-1]['content'])['candidates']
                    self.assertTrue(all(c['weak_candidate'] for c in batch))
                    checked.append([c['id'] for c in batch])
                    return json.dumps(dict(keep=[],drop=checked[-1],uncertain=[])),{}
                self.assertEqual(channel,'ANSWER')
                return '目前未查到。',{}
            with patch.object(client,'decompose',return_value=([dict(id='q',kind='query',quote=text,goal=text)],{})), patch.object(
                    client,'plan',return_value=([],dict(queries=[q],intent_check={}))), patch.object(client,'call',side_effect=call), patch.object(
                    client,'review',side_effect=AssertionError('不应补查')), patch.object(client,'evidence_focus',side_effect=AssertionError('不应二次筛选')):
                result=app.turn('test',text,hybrid=True,evidence_filter_mode='fast')
            if direct:
                self.assertEqual(checked,[])
                self.assertEqual(set(result['ids']),{3,1,2})
                self.assertEqual(result['metrics']['filter_batches'],0)
                self.assertEqual(result['metrics']['filter_status'],'skipped_direct')
                self.assertEqual(result['metrics']['answer_evidence_count'],0)
            else:
                self.assertEqual(checked,[[3,1,2]])
                self.assertEqual(result['ids'],[])
            self.assertEqual(result['metrics']['effective_count'],0)
            self.assertIn([QWEN_QUERY_PREFIX+text,QWEN_QUERY_PREFIX+rewrite],embedded)

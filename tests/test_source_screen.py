import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from v3.src.backend.evidence_filter import select_evidence
from v3.src.backend.models import Client
from v3.src.backend.source_screen import consolidate, example_groups, grounded_packets, neighboring_candidates, read_spans, scoped_exact_ids
from v3.src.backend.evidence import run
from v3.src.backend.query_plan import parse_plan
from v3.src.backend.retrieval import Index, source_retrieval
from v3.src.backend.store import Store


class SourceScreenTests(unittest.TestCase):
    def setUp(self):
        self.client = Client({'MANAGER_MODEL':'offline','MANAGER_BASE_URL':'https://offline.invalid'})
        self.packets = {i: ({'id':i,'text':f'summary {i}'}, {'label':f'M{i}'}) for i in (1,2,3)}
        self.spans = {i:[dict(message_id=i,quote=f'original {i}',recorded='2026-01-01')] for i in self.packets}

    def test_verified_excerpt_reaches_reader_and_neighbor_can_be_recovered(self):
        calls = []
        def call(channel, messages):
            self.assertEqual(channel, 'EVIDENCE')
            q = json.loads(messages[1]['content'])
            calls.append(q)
            if len(calls)==1:
                self.assertNotIn('original', messages[1]['content'])
                val = dict(keep=[1],uncertain=[],drop=[2,3])
            elif len(calls)==2:
                self.assertEqual([c['id'] for c in q['candidates']], [1,2])
                val = dict(evidence=[dict(id=1,question=1,role='direct',ref=1,point='action'),
                                     dict(id=2,question=1,role='bridge',anchor='original 2',point='referent')], other=[])
            else:
                val = dict(groups=[dict(question=1,point='identified action',ids=[1,2])],omit=[])
            return json.dumps(val),{}
        with patch.object(self.client,'call',side_effect=call):
            kept, audit = select_evidence(self.client,['who?'],self.packets,mode='source',
                    source_reader=lambda ids:{i:self.spans[i] for i in ids}, neighbor_reader=lambda seeds:{2})
        self.assertEqual(kept,{1,2})
        self.assertEqual(audit['source_review']['extra_neighbors'],[2])
        evidence=[(self.packets[i][0],json.dumps(self.packets[i][1])) for i in sorted(kept)]
        items=grounded_packets(evidence,audit['source_review'])
        excerpt=json.loads(items[1][1])['checked_excerpts'][0]
        self.assertEqual((excerpt['role'], excerpt['quote'], excerpt['origins'][0]['message_id']),('bridge','original 2',2))

    def test_invalid_excerpt_and_invalid_duplicate_do_not_remove_candidates(self):
        def bad_span(ch, msgs):
            payload=json.loads(msgs[1]['content'])
            if 'spans' in payload['candidates'][0]:
                return json.dumps(dict(evidence=[dict(id=1,question=1,role='direct',anchor='invented quote',point='p')],other=[2,3])),{}
            return '{"keep":[1,2,3],"uncertain":[],"drop":[]}',{}
        with patch.object(self.client,'call',side_effect=bad_span):
            found,a=select_evidence(self.client,['q'],self.packets,mode='source',source_reader=lambda ids:self.spans)
        self.assertEqual(found,set(self.packets))
        self.assertEqual(a['status'],'partial')
        items=[dict(id=i,question=1) for i in (1,2)]
        with patch.object(self.client,'call',return_value=('{"groups":[],"omit":[{"id":1,"why":"duplicate","basis":"same","covered_by":2},{"id":2,"why":"duplicate","basis":"same","covered_by":1}]}',{})):
            with self.assertRaises(ValueError):
                consolidate(self.client,['q'],items)

    def test_positive_group_overrides_duplicate_and_missing_decision_stays_visible(self):
        claims=[dict(id=i,question=1) for i in (1,2,3)]
        response=dict(groups=[dict(question=1,point='statement',ids=[1])],
                      omit=[dict(id=1,why='duplicate',basis='same entry',covered_by=1),
                            dict(id=2,why='duplicate',basis='same source',covered_by=1)])
        with patch.object(self.client, 'call', return_value=(json.dumps(response),{})):
            verdict,_=consolidate(self.client,['question'],claims)
        self.assertEqual(verdict['conflicting_keep'],[1])
        self.assertEqual(verdict['undecided_keep'],[3])
        self.assertEqual([r['id'] for r in verdict['omit']],[2])

    def test_single_bridge_that_only_identifies_the_entity_does_not_answer_a_different_field(self):
        replies = [
            {'keep':[1],'uncertain':[],'drop':[]},
            {'evidence':[{'id':1,'question':1,'role':'bridge','ref':1,'point':'identifies entity'}],'other':[]},
            {'groups':[{'question':1,'point':'required attribute unknown','answers_field':False,'ids':[1]}],'omit':[]}]
        with patch.object(self.client,'call',side_effect=[(json.dumps(r),{}) for r in replies]):
            kept,audit=select_evidence(self.client,['what is the interval?'],{1:self.packets[1]},
                                      mode='source',source_reader=lambda ids:{1:self.spans[1]})
        self.assertEqual(kept,set())
        self.assertEqual(audit['source_review']['unresolved_only'],[1])

    def test_example_and_list_treat_independent_answers_differently(self):
        groups=[dict(question=1,ids=[1],point='first'),dict(question=1,ids=[2,3],point='second')]
        evidence=[dict(question=1,id=i,role='direct',origins=[dict(message_id=i)]) for i in (1,2,3)]
        plan={'evidence_need':{'shape':'example','slots':['one illustration']}}
        selected,alternatives=example_groups([plan],groups,evidence)
        self.assertEqual((selected,alternatives),([groups[1]],[groups[0]]))
        for other in [{'evidence_need':{'shape':'list','slots':['items']}},
                      dict(plan,plan={'completeness':'complete'}),
                      {'evidence_need':{'shape':'example','slots':['item','reason']}}]:
            self.assertEqual(example_groups([other],groups,evidence),(groups,[]))

    def test_reader_is_scoped_to_revision_excerpt_date_and_session(self):
        with tempfile.TemporaryDirectory() as tmp,closing(Store(Path(tmp)/'case.db')) as s:
            for session,r in [('a','alpha'),('a','second'),('b','elsewhere')]:
                s.commit(session, r+' hidden suffix',[dict(action='ADD',text=r,quote=r,kind='semantic')])
            self.assertEqual(neighboring_candidates(s.db,self.packets,[1]),{1,2})
            spans=read_spans(s.db,self.packets,[1,2])
            self.assertEqual([x['quote'] for x in spans[1]],['alpha'])
            self.packets[1][1]['as_of']='1900-01-01'
            self.assertEqual(read_spans(s.db,self.packets,[1])[1],[])
            s.forget(2)
            with self.assertRaises(RuntimeError):
                read_spans(s.db,self.packets,[2])

    def test_ambiguous_field_hits_are_reviewed_and_scoped_perspectives_share_filters(self):
        facts = {i: ({'id':i},{'facts':[dict(subject=name,relation='owner',object='Lee')]})
                 for i,name in [(1,'North A'),(2,'South A')]}
        outcome = dict(operation='lookup',exact_ids=[1,2],answer_status='found')
        self.assertEqual(scoped_exact_ids(dict(entities=['A','North'],requested_fields=['owner']),outcome,facts),set())
        self.assertEqual(scoped_exact_ids(dict(entities=['North A'],requested_fields=['owner']),outcome,facts),{1})
        with tempfile.TemporaryDirectory() as tmp, closing(Store(Path(tmp)/'case.db')) as st:
            for day in ('2099-06-01','2099-07-01'):
                text = day+' pickup'
                st.commit('s',text,[dict(action='ADD',kind='episode',state='plan',quote=text,text=text,
                                         event_start=day,event_end=day)])
            index = Index(st)
            plan = parse_plan(dict(operation='lookup', requested_fields=['missing'],
                                  time_constraints=[dict(role='event', start='2099-06-01',end='2099-06-01')]))
            plan['_perspectives'] = ['who arranged the pickup','who arranged the pickup']
            with source_retrieval(True), patch.object(self.client,'review',return_value={'action':'finish'}):
                rows,stats,_=run(st,index,self.client,plan,'pickup',False,(),{},None,None)
            extra=[s for s in stats['steps'] if s['phase']=='语义查询视角']
            self.assertEqual(len(extra),1)
            self.assertEqual({r['id'] for r in rows},{1})

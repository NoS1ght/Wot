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

    def test_invalid_excerpts_remain_pending_and_circular_duplicates_are_rejected(self):
        def bad_span(ch, msgs):
            payload=json.loads(msgs[1]['content'])
            if 'spans' in payload['candidates'][0]:
                return json.dumps(dict(evidence=[dict(id=1,question=1,role='direct',anchor='invented quote',point='p')],other=[2,3])),{}
            return '{"keep":[1,2,3],"uncertain":[],"drop":[]}',{}
        with patch.object(self.client,'call',side_effect=bad_span):
            found,a=select_evidence(self.client,['q'],self.packets,mode='source',source_reader=lambda ids:self.spans)
        self.assertEqual(found,set())
        self.assertEqual(set(a['pending_ids']),set(self.packets))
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

    def test_distinguishes_substantive_qualification_from_unrelated_counterclaim(self):
        submitted=[]
        def call(channel,messages):
            data=json.loads(messages[1]['content'])
            if 'disputed' in data:
                submitted.extend(data['disputed'])
                return json.dumps(dict(decisions=[dict(question=1,id=2,qualifies=True,point='tried once'),
                                                  dict(question=1,id=3,qualifies=False,point='another topic')])),{}
            if 'evidence' in data:
                return json.dumps(dict(groups=[dict(question=1,ids=[1],point='answer')],
                    omit=[dict(id=i,why='wrong_relation',basis='unrelated') for i in (2,3)])),{}
            if 'spans' in data['candidates'][0]:
                return json.dumps(dict(evidence=[dict(question=1,id=i,role='direct' if i==1 else 'counter',
                                                       ref=1,point='qualified claim') for i in (1,2,3)],other=[])),{}
            return json.dumps(dict(keep=[1,2,3],uncertain=[],drop=[])),{}
        with patch.object(self.client,'call',side_effect=call):
            kept,audit=select_evidence(self.client,['q'],self.packets,mode='source',source_reader=lambda ids:self.spans)
        self.assertEqual(submitted,[[1,2],[1,3]])
        self.assertEqual(kept,{1,2})
        self.assertEqual(audit['status'],'complete')
        grounded=grounded_packets([(self.packets[2][0],'{}')],audit['source_review'])
        self.assertEqual(json.loads(grounded[0][1])['checked_excerpts'][0]['use'],'qualification')

    def test_malformed_group_retries_smaller_groups_without_releasing_unchecked_items(self):
        self.spans[1] = [dict(message_id=6,quote='the list'),dict(message_id=7,quote='the list')]
        self.spans[2] = [dict(message_id=8,quote='I tried it',previous_message=7)]
        self.spans[3] = [dict(message_id=9,quote='unrelated',previous_message=8)]
        calls = []
        def reply(channel,messages):
            data=json.loads(messages[1]['content'])
            if 'evidence' in data:
                return json.dumps({'groups':[dict(question=1,point='tried the list',ids=[1,2])],'omit':[]}),{}
            cards=data['candidates']
            ids=[c['id'] for c in cards]
            if 'spans' not in cards[0]:
                return json.dumps({'keep':ids,'uncertain':[],'drop':[]}),{}
            calls.append(ids)
            if len(ids)==3:
                return '{}',{}
            if 2 in ids:
                self.assertEqual(data['context_quotes'],{'7':['the list']})
                self.assertEqual(next(c for c in cards if c['id']==2)['previous_context'],{'8':7})
                self.assertEqual(next(c for c in cards if c['id']==3)['previous_context'],{'9':8})
            rows=[dict(id=i,question=1,role='direct',ref=2 if i==1 else 1,point='claim') for i in ids if i<=2]
            return json.dumps({'evidence':rows,'other':[i for i in ids if i>2]}),{}
        with patch.object(self.client,'call',side_effect=reply):
            kept,log=select_evidence(self.client,['q'],self.packets,mode='source',source_reader=lambda ids:self.spans)
        self.assertEqual(kept,{1,2})
        self.assertEqual(log['status'],'complete')
        batches=log['source_review']['batches']
        self.assertEqual(log['source_review']['format_splits'],[calls[0]])
        first=next(row for batch in batches for row in batch['evidence'] if row['id']==1)
        self.assertEqual([o['message_id'] for o in first['origins']],[7])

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

    def test_counter_must_contradict_the_requested_field(self):
        replies=[
            {'keep':[1],'uncertain':[],'drop':[]},
            {'evidence':[dict(id=1,question=1,role='counter',ref=1,point='different property')],'other':[]},
            {'groups':[dict(question=1,point='requested field missing',answers_field=False,ids=[1])],'omit':[]}]
        with patch.object(self.client,'call',side_effect=[(json.dumps(r),{}) for r in replies]):
            kept,audit=select_evidence(self.client,['requested field'],{1:self.packets[1]},mode='source',
                                       source_reader=lambda ids:{1:self.spans[1]})
        self.assertEqual(kept,set())
        self.assertEqual(audit['status'],'complete')

    def test_single_direct_candidate_can_hold_a_partial_field_or_the_wrong_field(self):
        for partial in (True,False):
            replies=[dict(keep=[1],uncertain=[],drop=[]),
                     dict(evidence=[dict(id=1,question=1,role='direct',ref=1,point='source claim')],other=[]),
                     dict(groups=[dict(question=1,ids=[1],answers_field=False,partial_field=partial,
                                       point='field assessment')],omit=[])]
            with self.subTest(partial=partial),patch.object(self.client,'call',side_effect=[(json.dumps(r),{}) for r in replies]):
                kept,audit=select_evidence(self.client,['requested field'],{1:self.packets[1]},mode='source',
                                           source_reader=lambda ids:{1:self.spans[1]})
                self.assertEqual(kept,{1} if partial else set())
                self.assertEqual(audit['status'],'complete')
                if partial:
                    result=grounded_packets([(self.packets[1][0],'{}')],audit['source_review'])
                    self.assertEqual(json.loads(result[0][1])['checked_excerpts'][0]['coverage'],'partial')

    def test_unavailable_source_reviewer_releases_only_protected_evidence(self):
        with patch.object(self.client,'call',side_effect=RuntimeError('service unavailable')):
            kept,audit=select_evidence(self.client,['q'],self.packets,protected=[1],mode='source',
                                        source_reader=lambda ids:{i:self.spans[i] for i in ids})
        self.assertEqual(kept,{1})
        self.assertEqual(audit['pending_ids'],[2,3])
        self.assertEqual(audit['status'],'partial')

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

    def test_previous_context_does_not_cross_a_forgotten_intervening_turn(self):
        with tempfile.TemporaryDirectory() as tmp,closing(Store(Path(tmp)/'case.db')) as st:
            ids=[]
            for phrase in ('first statement','withdrawn statement','the next day'):
                receipts,_=st.commit('session',phrase,[dict(action='ADD',kind='semantic',text=phrase,quote=phrase)])
                ids.append(receipts[0]['id'])
            st.forget(ids[1])
            current={i:self.packets[i] for i in (ids[0],ids[2])}
            def reply(channel,messages):
                body=json.loads(messages[1]['content'])
                if 'origins' in body:
                    self.assertEqual(body['context_quotes'],{})
                    self.assertTrue(all('previous_context' not in c for c in body['candidates']))
                    return json.dumps(dict(evidence=[],other=list(current))),{}
                return json.dumps(dict(keep=list(current),uncertain=[],drop=[])),{}
            with patch.object(self.client,'call',side_effect=reply):
                _,audit=select_evidence(self.client,['q'],current,mode='source',
                    source_reader=lambda wanted:read_spans(st.db,current,wanted))
            self.assertEqual(audit['status'],'complete')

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

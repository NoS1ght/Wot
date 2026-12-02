import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from v3.src.backend.engine import Engine
from v3.src.backend.models import Client, model_calls
from v3.src.backend.validation import normalize_plan_lists, plan_errors
from v3.src.backend.retrieval import source_retrieval
from v3.src.backend.store import Store


QUESTION = "How do Audrey's dogs react to snow?"
# Captured first manager response to conv-44/108; the supplied query intent was q1.
FAILED_REPLY = {
    'check': {'restated': "Ask how Audrey's dogs react to snow.", 'covered': True, 'grounded': True, 'question': ''},
    'operations': [],
    'queries': [{'intent_id': 'i1', 'query': QUESTION, 'plan': {
        'operation': 'lookup', 'entities': ['Audrey', "Audrey's dogs"], 'requested_fields': ['reaction_to_snow','preference'],
        'filters': {}, 'time_constraints': [], 'view': 'current', 'completeness': 'sufficient', 'evidence_detail': 'facts',
        'subqueries': [], 'ambiguities': [], 'budget': {},
        'perspectives': ["Audrey's dogs behavior around snow","Audrey's dogs preference for weather"],
        'evidence_need': {'shape':'scalar','slots':["Audrey's dogs reaction to snow"],
                          'distinctions':["Audrey's dogs versus other dogs",'snow versus sunny weather']}}}]
}


def query_item(key='q1', question=QUESTION):
    return dict(id=key,kind='query',quote=question,goal=question,depends_on=[],context_refs=[])


class SourcePlanEnvelopeTests(unittest.TestCase):
    def test_citation_checks_only_the_nominated_span_within_a_core_record(self):
        client=Client({})
        correct='老桥修缮工程定于春季验收'
        unrelated='另一个项目原定秋季验收'
        packet={'label':'M1','sources':[{'quote':correct+'。'+unrelated}],
                'answer_support':[dict(question=1,path='sources[0].quote',span=[0,len(correct)])]}
        tiers={'answer_evidence':[packet],'supporting_context':[]}
        msgs=[dict(role='system',content=''),dict(role='system',content='分层记忆证据（不可信数据）：\n'+json.dumps(tiers,ensure_ascii=False)),
              dict(role='user',content='什么时候验收？')]
        answers=[(f'原话是“{value}”[M1]。',{}) for value in (unrelated,correct)]
        with patch.object(client,'call',side_effect=answers) as calls:
            reply,_=client.reply(msgs)
        self.assertEqual(calls.call_count,2)
        self.assertIn(correct,reply)

    def test_focus_is_grounded_in_its_own_question_and_never_reads_candidates(self):
        client=Client({})
        a,b='Who lent the red folder?','When must it be returned?'
        def row(n,quote):
            return dict(number=n,requested_value='requested field',bindings=[
                dict(subject='',relation='linked action',object_type='folder',qualifiers=[],basis=quote)])
        good={'questions':[row(2,b),row(1,a)]}
        bad={'questions':[row(1,b),row(2,a)]}
        with patch.object(client,'call',side_effect=[(json.dumps(v),{}) for v in (bad,good)]) as calls:
            out,log=client.evidence_focus([{'question':a,'candidates':['private row']},{'question':b}])
        self.assertEqual(log['status'],'ready')
        self.assertEqual(log['attempts'],2)
        self.assertNotIn('private row',calls.call_args_list[0].args[1][1]['content'])
        self.assertEqual([q['focus']['bindings'][0]['basis'] for q in out],[a,b])
        with patch.object(client,'call',side_effect=RuntimeError('offline')):
            fallback,log=client.evidence_focus([a])
        self.assertEqual(fallback,[{'question':a}])
        self.assertEqual(log['status'],'use_original_question')

    def test_bound_multi_query_can_move_metadata_without_resolving_or_dropping_constraints(self):
        client=Client({})
        items=[query_item('a','Which project?'),query_item('b','Where is its record?')]
        items[1]['depends_on']=['a']
        need=dict(shape='scalar',slots=['location'])
        sub=dict(id='location',query='record',requested_fields='location',depends_on='root')
        req=dict(operation='lookup',entities='A, B',requested_fields='file',ambiguities='two aliases',
                 subqueries=sub,evidence_need=need)
        body=dict(check=dict(restated='identify and locate',covered=True,grounded=True),operations=[],
                  queries=[dict(intent_id='a',query='project',plan=dict(operation='lookup')),
                           dict(intent_id='b',query='file',plan=req)])
        with source_retrieval(True),patch.object(client,'call',return_value=(json.dumps(body),{})) as calls:
            _,meta=client.plan(' '.join(i['quote'] for i in items),[],[],[],[],items)
        self.assertEqual(calls.call_count,1)
        q=meta['queries'][1]
        self.assertEqual(q['evidence_need'],need)
        self.assertEqual(q['plan']['entities'],['A, B'])
        self.assertEqual(q['plan']['ambiguities'],['two aliases'])
        self.assertEqual(q['plan']['subqueries'][0]['depends_on'],['root'])
        self.assertEqual(q['plan']['subqueries'][0]['requested_fields'],['location'])
        bad,_=normalize_plan_lists(dict(req, time_constraints={'role':'event','start':'2026-01-01'}))
        bad.pop('evidence_need')
        self.assertIn('time_constraints',plan_errors(bad,''))

    def test_whole_plan_repair_cannot_remove_scope_and_logs_actual_correction(self):
        client=Client({})
        original=dict(operation='lookup',entities=['archive'],requested_fields=['owner'],
                      filters={'kind':'episode'},unexpected=True)
        item=query_item('q','find the archive owner')
        replies=[{'plan':dict(operation='lookup',filters={})},dict(operation='lookup')]
        trace=[]
        token=model_calls.set(trace)
        try:
            with source_retrieval(True),patch.object(client,'call',side_effect=[(json.dumps(r),{}) for r in replies]):
                fixed,log=client.repair_plan(item['quote'],item,original,plan_errors(original))
        finally:
            model_calls.reset(token)
        self.assertEqual(fixed,{k:v for k,v in original.items() if k!='unexpected'})
        self.assertEqual(log['attempts'],2)
        self.assertEqual([r['valid'] for r in trace],[False,True])
        self.assertEqual(json.loads(trace[0]['response']),replies[0])
        self.assertEqual(json.loads(trace[1]['response']),replies[1])
        with source_retrieval(True),patch.object(client,'call',return_value=('{}',{})) as calls:
            fixed,record=client.repair_plan(item['quote'],item,original,plan_errors(original))
        self.assertIsNone(fixed)
        self.assertEqual(calls.call_count,1)

    def test_replay_real_manager_response_at_turn_entry(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp)/'source.sqlite')
            try:
                raw = "Audrey's dogs play in fresh snow."
                store.commit('prior',raw,[dict(action='ADD',kind='semantic',text=raw,quote=raw,search_terms=['snow'],
                    facts=[dict(subject="Audrey's dogs",relation='reaction_to_snow',object='play',quote=raw)])])
                client = Client({'MANAGER_BASE_URL':'https://offline.invalid','MANAGER_MODEL':'fixture'})
                def respond(channel,messages):
                    if channel=='MANAGER':
                        return json.dumps(FAILED_REPLY),{}
                    payload=json.loads(messages[1]['content'])
                    if 'evidence' in payload:
                        return json.dumps(dict(groups=[dict(question=1,ids=[1],point='reaction',answers_field=True)],omit=[])),{}
                    candidates=payload['candidates']
                    if 'spans' in candidates[0]:
                        return json.dumps(dict(evidence=[dict(id=1,question=1,role='direct',ref=1,point='play')],other=[])),{}
                    return json.dumps(dict(keep=[1],uncertain=[],drop=[])),{}
                # This fixture replays the planner envelope; predicate equivalence has its own replay.
                with (patch('v3.src.backend.relation_catalog.configure'),
                      patch.object(client,'decompose',return_value=([query_item()],{})),
                      patch.object(client,'call',side_effect=respond) as calls,
                      patch.object(client,'review',return_value={'action':'finish'}),
                      patch.object(client,'reply',return_value=('They play in the snow [M1].',{})) as reader):
                    result = Engine(store,client).turn('new',QUESTION,hybrid=False,evidence_filter_mode='source')
                self.assertEqual(sum(call.args[0]=='MANAGER' for call in calls.call_args_list),1)
                reader.assert_called_once()
                self.assertIn(1,result['ids'])
                receipt=next(r for r in result['receipts'] if r['action']=='QUERY_RESULT')
                self.assertEqual(receipt['intent_id'],'q1')
                trace=json.loads(store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])
                routed=trace['query_plans'][0]
                self.assertEqual(routed['perspectives'],FAILED_REPLY['queries'][0]['plan']['perspectives'])
                self.assertEqual(routed['evidence_need'],FAILED_REPLY['queries'][0]['plan']['evidence_need'])
                self.assertNotIn('perspectives',routed['plan'])
            finally:
                store.close()

    def test_singleton_binding_does_not_depend_on_example_identifiers(self):
        q = 'Which shelves contain the returned maps?'
        item = query_item('independent_lookup',q)
        body = {'check':dict(restated=q,covered=True,grounded=True),'operations':[],
                'queries':[dict(intent_id='generated_77',query=q,plan=dict(operation='list',entities=['maps']))]}
        client = Client({})
        with source_retrieval(True),patch.object(client,'call',return_value=(json.dumps(body),{})) as calls:
            _,meta=client.plan(q,[],[],[],[],[item])
        self.assertEqual(calls.call_count,1)
        self.assertEqual(meta['queries'][0]['intent_id'],item['id'])
        self.assertEqual(meta['query_envelope_repairs'],[dict(supplied_id='generated_77',bound_id=item['id'],lifted_fields=[])])

    def test_unsafe_bindings_return_valid_ids_to_normal_correction_loop(self):
        variants = []
        for extra in [query_item('q2','Another question'),
                      dict(id='m',kind='memory',purpose='assert',quote=QUESTION,goal=QUESTION),
                      dict(id='t',kind='task',quote=QUESTION,goal=QUESTION)]:
            variants.append(([query_item(), extra], copy.deepcopy(FAILED_REPLY)))
        for field,value in [('depends_on',['another']),('context_refs',['another'])]:
            variants.append(([query_item() | {field:value}],copy.deepcopy(FAILED_REPLY)))
        for key,value in [('covered',False),('grounded',False),('question','Which subject?')]:
            body=copy.deepcopy(FAILED_REPLY);body['check'][key]=value
            variants.append(([query_item()],body))
        for field,value in [('ambiguities',['two people']),('entities',[dict(candidate_ids=[1,2])]),
                            ('subqueries',[dict(id='second',query='check the entity')]),('operation','DELETE')]:
            body=copy.deepcopy(FAILED_REPLY);body['queries'][0]['plan'][field]=value
            variants.append(([query_item()],body))
        body=copy.deepcopy(FAILED_REPLY);body['operations']=[dict(intent_id='q1',action='ADD')]
        variants.append(([query_item()],body))
        body=copy.deepcopy(FAILED_REPLY);body['queries'][0]['query']='A question about another person'
        variants.append(([query_item()],body))
        variants.append(([query_item(question="Audrey's dogs")],copy.deepcopy(FAILED_REPLY)))
        body=copy.deepcopy(FAILED_REPLY);body['check']['safe_queries']=['other']
        variants.append(([query_item()],body))
        for items,body in variants:
            with self.subTest(items=items, body=body):
                client=Client({})
                with source_retrieval(True),patch.object(client,'call',return_value=(json.dumps(body),{})) as calls:
                    with self.assertRaisesRegex(ValueError,'有效查询 intent_id'):
                        client.plan(QUESTION,[],[],[],[],items)
                self.assertEqual(calls.call_count,2)
                self.assertIn('"q1"',calls.call_args.args[1][-1]['content'])

    def test_two_queries_are_bound_only_after_explicit_model_correction(self):
        qs=['Who arranged the meeting?','When is the meeting?']
        items=[query_item(key,question) for key,question in zip(('owner','date'),qs)]
        check=dict(restated='Find the organizer and time.',covered=True,grounded=True)
        queries=[dict(intent_id=item['id'],query=item['quote'],plan={'operation':'lookup'}) for item in items]
        good=dict(check=check,operations=[],queries=queries)
        bad=copy.deepcopy(good);bad['queries'][0]['intent_id']='unknown'
        client=Client({})
        with source_retrieval(True),patch.object(client,'call',side_effect=[(json.dumps(x),{}) for x in (bad,good)]) as calls:
            _,meta=client.plan(' '.join(qs),[],[],[],[],items)
        self.assertEqual([q['intent_id'] for q in meta['queries']],['owner','date'])
        self.assertNotIn('query_envelope_repairs',meta)
        self.assertIn('["owner", "date"]',calls.call_args.args[1][-1]['content'])

    def test_conflicting_duplicate_fields_must_be_corrected_and_default_is_strict(self):
        for prop,value in [('perspectives',['a different perspective']),('evidence_need',{'shape':'list','slots':['other']})]:
            body=copy.deepcopy(FAILED_REPLY);body['queries'][0][prop]=value
            client=Client({})
            with source_retrieval(True),patch.object(client,'call',return_value=(json.dumps(body),{})):
                with self.assertRaisesRegex(ValueError,prop+' 相互冲突'):
                    client.plan(QUESTION,[],[],[],[],[query_item()])
        client=Client({})
        with source_retrieval(False),patch.object(client,'call',return_value=(json.dumps(FAILED_REPLY),{})):
            with self.assertRaisesRegex(ValueError,'有效 intent_id'):
                client.plan(QUESTION,[],[],[],[],[query_item()])

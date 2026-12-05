import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from v3.src.backend.evidence_filter import select_evidence, refine_uncertain
from v3.src.backend.models import Client
from v3.src.backend.engine import Engine
from v3.src.backend.retrieval import Index
from v3.src.backend.store import Store


class EvidenceFilterTests(unittest.TestCase):
    def setUp(self):
        self.client = Client(dict(MANAGER_BASE_URL='http://offline.invalid', MANAGER_MODEL='offline'))

    def test_ranked_cloud_uses_global_keep_count_and_original_order(self):
        ids=list(range(47,0,-1))
        packets={n:({'text':str(n)},{}) for n in ids}
        self.client.settings['WOT_RELEVANCE_PROVIDER']='local'
        for count in (0,9,10,19,20,40,47):
            with self.subTest(count=count):
                # Put most keep labels in the second half of the ranked input.
                core=set(ids[len(ids)-count:])
                def reply(channel,messages):
                    self.assertEqual(channel,'EVIDENCE')
                    group=[c['id'] for c in json.loads(messages[1]['content'])['candidates']]
                    return json.dumps(dict(keep=[i for i in group if i in core],drop=[],
                                           uncertain=[i for i in reversed(group) if i not in core])),{}
                with patch.object(self.client,'call',side_effect=reply):
                    selected,audit=select_evidence(self.client,['q'],packets,mode='fast',cloud_ranked=True)
                expected=[i for i in ids if i not in core][:count//10]
                self.assertEqual(selected,core.union(expected))
                self.assertEqual(audit['background_ids'],expected)
                self.assertEqual(len(audit['batches']),2)

    def test_ranked_cloud_keeps_failed_batch_pending(self):
        packets={i:({'text':str(i)},{}) for i in range(45)}
        def reply(channel,messages):
            ids=[c['id'] for c in json.loads(messages[1]['content'])['candidates']]
            if 0 in ids:raise ValueError('incomplete verdict')
            return json.dumps(dict(keep=ids,uncertain=[],drop=[])),{}
        with patch.object(self.client,'call',side_effect=reply):
            selected,audit=select_evidence(self.client,['q'],packets,mode='fast',cloud_ranked=True)
        self.assertEqual(selected,set(range(40,45)))
        self.assertEqual(audit['pending_ids'],list(range(40)))
        self.assertEqual(audit['status'],'partial')

    def test_fast_uses_same_question_cards_and_batch_membership(self):
        packets={n:({'text':str(n)},{'summary':str(n)}) for n in range(45)}
        requests=[]
        def reply(channel,messages):
            requests.append((channel,messages))
            ids=[c['id'] for c in json.loads(messages[1]['content'])['candidates']]
            return json.dumps(dict(keep=ids,uncertain=[],drop=[])),{}
        with patch.object(self.client,'call',side_effect=reply):
            old,_=select_evidence(self.client,['q'],packets,protected=[9],mode='llm')
            new,_=select_evidence(self.client,['q'],packets,protected=[9],mode='fast')
        self.assertEqual(old,new)
        self.assertEqual([ch for ch,_ in requests],['MANAGER','MANAGER','EVIDENCE','EVIDENCE'])
        self.assertEqual([m for _,m in requests[:2]],[m for _,m in requests[2:]])

    def test_local_relevance_is_scoped_and_cloud_remains_selectable(self):
        packets={1:({'text':'新建记录'},{'summary':'新建记录'})}
        with patch.object(self.client,'call',return_value=('{"keep":[1],"drop":[],"uncertain":[]}',{})) as call:
            for provider,channel in [('local','LOCAL_RELEVANCE'),('cloud','EVIDENCE')]:
                self.client.settings['WOT_RELEVANCE_PROVIDER']=provider
                keep,audit=select_evidence(self.client,['q'],packets,mode='fast')
                self.assertEqual(keep,{1})
                self.assertEqual(call.call_args.args[0],channel)
                self.assertEqual(audit['relevance_provider'],provider)

    def test_local_judge_keeps_cloud_credentials_out_of_loopback_request(self):
        from unittest.mock import Mock
        response=Mock(status_code=200)
        response.json.return_value={'choices':[{'message':{'content':'{}'}}]}
        self.client.settings.update(MANAGER_API_KEY='cloud-secret',WOT_RELEVANCE_PROVIDER='local')
        with patch('v3.src.backend.local_relevance.ensure_server'), patch.object(self.client.session,'post',return_value=response) as post:
            self.client.call('LOCAL_RELEVANCE',[])
            self.assertEqual(post.call_args.args[0],'http://127.0.0.1:8528/v1/chat/completions')
            self.assertNotIn('Authorization',post.call_args.kwargs['headers'])
            self.assertFalse(post.call_args.kwargs['json']['chat_template_kwargs']['enable_thinking'])
            self.client.call('MANAGER',[])
            self.assertEqual(post.call_args.args[0],'http://offline.invalid/chat/completions')
            self.assertEqual(post.call_args.kwargs['headers']['Authorization'],'Bearer cloud-secret')

    def test_concurrent_client_keeps_an_injected_transport(self):
        from unittest.mock import Mock
        from v3.src.backend.models import model_calls
        response=Mock(status_code=200)
        response.json.return_value={'choices':[{'message':{'content':'{}'}}],'usage':{'completion_tokens':1}}
        audit=[]
        token=model_calls.set(audit)
        try:
            with patch.object(self.client.session,'post',return_value=response) as transport:
                child=self.client.fork()
                child.checked('MANAGER',[],json.loads,'补查决策')
                child.session.close()
                self.assertEqual(transport.call_count,1)
        finally:
            model_calls.reset(token)
        self.assertEqual((audit[0]['stage'],audit[0]['attempt']),('补查决策',1))
        self.assertGreaterEqual(audit[0]['http_ms'],0)
        self.assertEqual(audit[0]['usage'],{'completion_tokens':1})

    def test_batches_cover_every_revision_and_keep_uncertainty(self):
        packets = {i: ({'text': str(i)}, {'label': f'M{i}', 'sources': [{'raw_text':'private raw'}]})
                   for i in range(1, 88)}
        seen = []
        def call(channel, messages):
            payload = json.loads(messages[1]['content'])
            self.assertNotIn('private raw', messages[1]['content'])
            ids = [entry['id'] for entry in payload['candidates']]
            seen.extend(ids)
            return json.dumps({'keep':[i for i in ids if i%3==0], 'uncertain':[i for i in ids if i%3==1],
                               'drop':[i for i in ids if i%3==2]}), {}
        with patch.object(self.client, 'call', side_effect=call):
            keep, audit = select_evidence(self.client, ['Which fits?'], packets, protected=[2])
        self.assertEqual(seen,[i for i in packets if i != 2])
        self.assertEqual(keep, {2}|{i for i in packets if i%3 != 2})
        self.assertEqual(len(audit['batches']),3)
        self.assertEqual(audit['status'],'complete')

    def test_partial_classification_and_unavailable_keep_the_batch(self):
        packets = {i: ({'text': str(i)}, {}) for i in range(47)}
        self.client.call = lambda *args: ('{"keep":[],"uncertain":[],"drop":[0]}',{})
        keep, audit = select_evidence(self.client, ['query'], packets)
        self.assertEqual(keep,set(packets))
        self.assertEqual(audit['status'],'partial')
        with patch.object(self.client, 'call', side_effect=RuntimeError('offline')) as call:
            keep, audit = select_evidence(self.client, ['query'], packets)
        self.assertEqual(keep,set(packets))
        self.assertEqual(call.call_count,1)

    def test_joint_review_can_only_remove_previously_uncertain_ids(self):
        packets = {i: ({'text':str(i)}, {'label':f'M{i}'}) for i in range(1,5)}
        audit = dict(selected=[1,2,3,4],status='complete',batches=[
            dict(status='reviewed',keep=[1],uncertain=[2]),dict(status='reviewed',keep=[],uncertain=[3])])
        decisions = [dict(id=2,status='bridge',basis='连接两条证据'),dict(id=3,status='unrelated',basis='主体不同')]
        def reply(channel,messages):
            data=json.loads(messages[1]['content'])
            self.assertEqual(data['uncertain'],[2,3])
            self.assertEqual([c['id'] for c in data['candidates']],[1,2,3,4])
            return json.dumps(dict(decisions=decisions)),{}
        with patch.object(self.client,'call',side_effect=reply):
            self.assertEqual(refine_uncertain(self.client,['query'],packets,audit)[0],{1,2,4})
            decisions[0]['id']=1
            ids, review=refine_uncertain(self.client,['query'],packets,audit)
            self.assertEqual(ids,set(packets))
            self.assertEqual(review['status'],'failed_keep_all')

    def test_unfinished_extraction_indexes_only_the_linked_span(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder)/'pending.db')
            try:
                quote = '设备提示 E1041'
                store.commit('s', quote + '；备用编号 X9999', [
                    dict(action='ADD', kind='semantic', text='设备出现提示', quote=quote)])
                index = Index(store)
                self.assertEqual([r['id'] for r in index.search('E1041',top_k=4,hybrid=False)[0]], [1])
                self.assertEqual(index.search('X9999',top_k=4,hybrid=False)[0], [])
                store.forget(1)
                self.assertEqual(index.search('E1041',top_k=4,hybrid=False)[0], [])
            finally:
                store.close()

    def test_answer_entry_matches_screened_list(self):
        self.client.settings['WOT_DUAL_DIRECT']='0'
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp)/'test.db')
            try:
                for s in ('订单付款成功','订单的包装有破损','订单页面字体太小'):
                    store.commit('a',s,[dict(action='ADD',kind='semantic',text=s,quote=s)])
                engine = Engine(store,self.client)
                question = '订单怎么支付的'
                def call(channel, messages):
                    prompt=messages[0]['content']
                    if '你负责理解请求' in prompt:
                        result={'items':[dict(id='q',kind='query',quote=question,goal=question)]}
                    elif '你是长期记忆管理员' in prompt:
                        result=dict(check=dict(restated=question,covered=True,grounded=True),operations=[],
                                    queries=[dict(intent_id='q',query=question,plan=dict(operation='lookup',
                                             entities=[],requested_fields=['付款方式'],budget={'followups':0}))])
                    elif '你是记忆证据筛选员' in prompt:
                        candidates=json.loads(messages[1]['content'])['candidates']
                        result=dict(keep=[1], uncertain=[], drop=[r['id'] for r in candidates if r['id']!=1])
                    elif '根据检索结果' in prompt:
                        result={'action':'finish'}
                    elif channel=='ANSWER':
                        self.assertEqual([json.loads(line)['label'] for line in messages[1]['content'].splitlines()[1:]],['M1'])
                        return '付款方式未记录。',{}
                    else:
                        self.fail('unexpected model request '+prompt[:40])
                    return json.dumps(result,ensure_ascii=False),{}
                with patch.object(self.client,'call',side_effect=call):
                    result=engine.turn('b',question,hybrid=False)
                trace=json.loads(store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])
                self.assertIn(1,trace['candidate_ids'])
                self.assertEqual(set(trace['candidate_ids']),set(trace['evidence_filter']['batches'][0]['ids']))
                self.assertEqual(result['ids'],trace['selected_ids'])
                self.assertEqual(trace['evidence_ids'],[1])
                self.assertEqual(result['metrics']['filter_excluded'],len(trace['candidate_ids'])-1)
            finally:
                store.close()

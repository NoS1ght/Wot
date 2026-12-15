import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from v3.src.backend.engine import Engine
from v3.src.backend.evidence import recall_summary
from v3.src.backend.models import Client
from v3.src.backend.secretary import tasks
from v3.src.backend.store import Store


class IntentFlowTests(unittest.TestCase):
    def setUp(self):
        runtime = tempfile.TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        self.store = Store(Path(runtime.name) / 'live.db')
        self.addCleanup(self.store.close)
        self.client = Client({})
        self.engine = Engine(self.store, self.client)
        self.query = dict(id='q', kind='query', quote='查作业截止', goal='作业的截止时间')
        self.task = dict(id='t', kind='task', quote='提醒我', goal='创建提醒')
        self.request = dict(intent_id='q', query='作业截止', plan=dict(operation='lookup',
            entities=['作业'], requested_fields=['deadline'], budget={'followups':0}))
        self.action = dict(action='TASK_CREATE', intent_id='t', title='交作业',
                           due='2099-01-10T09:00:00+08:00', offset_minutes=-60)
        self.check = dict(restated='查作业截止，并创建提醒', covered=True, grounded=True)
        self.stages = []

    def seed(self):
        quote = '作业在2099-01-12 12:30截止'
        self.store.commit('旧会话',quote,[dict(action='ADD',kind='episode',state='plan',
            time_kind='deadline',certainty='confirmed',text=quote,quote=quote,search_terms=['作业'],
            event_start='2099-01-12',event_end='2099-01-12',facts=[dict(subject='作业',relation='deadline',
            object='2099-01-12',quote=quote,time={'role':'deadline','start':'2099-01-12'})])])

    def send(self, text, items, operations, queries, answer='查询完成', repairs=()):
        responses = [json.dumps(dict(items=items)),json.dumps(dict(check=self.check,
                     operations=operations,queries=queries)),*repairs,answer]
        with patch.object(self.client,'call',side_effect=[(s,{}) for s in responses]) as calls:
            result = self.engine.turn('新会话',text,hybrid=False,progress=self.stages.append)
        return result,calls.call_count

    def test_actual_reader_and_bubble_share_one_partition_of_the_selected_ids(self):
        self.seed()
        other='用户喜欢在午休时整理文档'
        self.store.commit('旧会话',other,[dict(action='ADD',kind='semantic',text=other,quote=other)])
        self.client.settings['MEMORY_EVIDENCE_TIERS']='on'
        request=dict(self.request,plan=dict(operation='lookup',requested_fields=['时间'],completeness='complete',budget={'followups':0}))
        tiers={'answer_evidence':[1],'supporting_context':[2]}
        audit={'answer_questions':{1:[1]},'answer_support':{1:[{'question':1,'path':'facts[0]'}]}}
        with (patch.object(self.client,'evidence_focus',side_effect=lambda qs:(qs,{'status':'ready'})),
              patch('v3.src.backend.evidence_tiers.partition_evidence',return_value=(tiers,audit)) as partition):
            result,_=self.send(self.query['quote'],[self.query],[],[request],answer='作业截止时间是 12:30 [M1]。')
        seen=[row['id'] for row,_ in partition.call_args.args[2]]
        self.assertEqual(seen,result['ids'])
        self.assertEqual(set(seen),{1,2})
        body=json.loads(result['messages'][1]['content'].split('\n',1)[1])
        self.assertEqual([p['label'] for p in body['answer_evidence']],['M1'])
        self.assertEqual(body['answer_evidence'][0]['supports_questions'],[1])
        self.assertEqual([p['label'] for p in body['supporting_context']],['M2'])
        self.assertEqual(result['evidence_tiers'],tiers)
        trace=json.loads(self.store.db.execute('select trace from logs.turn_context order by turn_id desc limit 1').fetchone()[0])
        self.assertEqual(trace['evidence_tiers'],tiers)
        saved=json.loads(self.store.db.execute('select detail from logs.bubble_retrieval order by message_id desc limit 1').fetchone()[0])
        self.assertEqual(saved['answer_evidence']+saved['supporting_context'],[1,2])
        background_answer='用户喜欢在午休时整理文档 [M2]。'
        with patch.object(self.client,'call',return_value=(background_answer,{})) as replies:
            self.assertEqual(self.client.reply(result['messages'])[0],background_answer)
            self.assertEqual(replies.call_count,1)
        with patch.object(self.client,'call',side_effect=[('截止时间见 [M99]。',{}),('截止时间见 [M1]。',{})]) as replies:
            answer,_=self.client.reply(result['messages'])
        self.assertEqual(replies.call_count,2)
        self.assertIn('[M1]',answer)
        self.assertIn('M99',replies.call_args.args[1][-1]['content'])

    def test_conditional_write_precedes_dependent_read(self):
        from v3.src.backend.query_plan import parse_plan
        seed='设备甲的状态为就绪'
        self.store.commit('种子',seed,[dict(action='ADD',kind='semantic',text=seed,quote=seed,
            facts=[dict(subject='设备甲',relation='status',object='就绪',quote=seed)])])
        for condition,expected in [('断开',False),('就绪',True)]:
            basis='设备甲'+condition
            text='若'+basis+'，记下巡检员是乙，然后查巡检员。'
            items=[dict(id='check',kind='query',quote=basis,goal='查设备状态'),
                   dict(id='write',kind='memory',purpose='assert',quote='巡检员是乙',goal='保存巡检员',depends_on=['check']),
                   dict(id='read',kind='query',quote='查巡检员',goal='查巡检员',depends_on=['write'])]
            op=dict(intent_id='write',action='ADD',kind='semantic',quote='巡检员是乙',text='巡检员是乙',
                facts=[dict(subject='巡检',relation='owner',object='乙',quote='巡检员是乙')],
                when={'check':dict(subject='设备甲',relation='status',object=condition,basis=basis)})
            queries=[dict(intent_id=k,query=e,plan=parse_plan(dict(operation='lookup',entities=[e],
                    requested_fields=[f],budget={'followups':0}))) for k,e,f in
                    [('check','设备甲','status'),('read','巡检','owner')]]
            with patch.object(self.client,'decompose',return_value=(items,{})), patch.object(self.client,'plan',
                    return_value=([op],dict(queries=queries,intent_check={}))),patch.object(self.client,'reply',return_value=('完成',{})):
                result=self.engine.turn(condition,text,hybrid=False)
            self.assertEqual(any(r['action']=='ADD' for r in result['receipts']),expected)
            status=next(r for r in result['receipts'] if r.get('intent_id')=='read')
            self.assertEqual(status['answer_status'],'found' if expected else 'unknown')
            self.assertEqual(2 in result['ids'],expected)

    def test_same_turn_reference_and_legacy_write_dependency(self):
        first='3月2日丁工把温度探头交给我。'
        second='约定3月9日我去北站交接它。'
        text=first+second
        item=dict(id='a',kind='memory',purpose='assert',quote=first,goal='收到探头')
        successor=dict(id='b',kind='memory',purpose='assert',quote=text,goal='约定交接探头')
        def event(key,day,summary,quote,relation,state):
            return dict(action='ADD',intent_id=key,kind='episode',state=state,text=summary,quote=quote,
                event_start=day,event_end=day,search_terms=['温度探头'],facts=[dict(subject='用户',
                    relation=relation,object='温度探头',quote=quote,basis_id=key,verified=True)])
        origin=event('a','2026-03-02','2026-03-02 丁工把温度探头交给用户。',first,'接收','fact')
        plan=event('b','2026-03-09','2026-03-09 用户在北站交接温度探头。',text,'交接','plan')
        resolved='2026-03-09 用户去北站交接丁工于2026-03-02交给用户的温度探头。'
        for current,operation in [(dict(successor,depends_on=['a']),plan),
                                  (dict(successor,depends_on=[],context_refs=['a']),dict(plan,text=resolved))]:
            # The two cases exercise independent ways of writing the same event.
            store=Store(Path(self.store.path).with_name('explicit.db' if current.get('context_refs') else 'legacy.db'))
            with closing(store), patch.object(self,'engine',Engine(store,self.client)):
                result,_=self.send(text,[item,current],[operation,origin],[])
                receipts={r.get('intent_id'):r for r in result['receipts']}
                self.assertIn(receipts['b']['action'],('ADD','DEDUP'))
                self.assertFalse(any(r['action']=='TASK_ASK' for r in receipts.values()))
                row=next(r for r in store.memories() if r['id']==receipts['b']['id'])
                self.assertEqual((row['state'],row['event_start'],row['event_end']),('plan','2026-03-09','2026-03-09'))
                for value in ('北站','温度探头','丁工','2026-03-02'):
                    self.assertIn(value,row['text'])
                if current.get('context_refs'):self.assertEqual(row['text'],resolved)

    def test_reference_cannot_be_used_as_a_query_guard(self):
        from v3.src.backend.models import operation_problem
        text='如果通过核对才登记'
        query=dict(id='q',kind='query',quote=text,goal='核对')
        item=dict(id='m',kind='memory',purpose='assert',quote=text,goal='登记',context_refs=['q'])
        with self.assertRaises(ValueError):Client._items(dict(items=[query,item]),text)
        issue=operation_problem(dict(action='ADD',intent_id='m',when={'q':{}}),
                                {'m':dict(item,context_refs=[]),'q':query},set(),set())
        self.assertEqual(issue[0],'when')
        guarded=dict(item,context_refs=[],depends_on=['q'])
        issue=operation_problem(dict(action='ADD',intent_id='m'),{'m':guarded,'q':query},set(),set())
        self.assertEqual(issue[0],'when')

    def test_reported_change_and_merged_assertion_receipts(self):
        from v3.src.backend.query_plan import execute,parse_plan
        old='最初约在3月2日取样'
        new='后来双方约定改到3月9日'
        detail='到时交接探头'
        note='探头使用硬壳包装'
        text='，'.join((old,new,detail,note))
        items=[dict(id='a',kind='memory',purpose='update',quote=old+'，'+new,goal='记录取样安排的变动'),
               dict(id='b',kind='memory',purpose='assert',quote=detail,goal=detail,depends_on=['a']),
               dict(id='c',kind='memory',purpose='assert',quote=note,goal=note,depends_on=['b'])]
        def fact(key,relation,value,quote):
            return dict(basis_id=key,verified=True,subject='取样',relation=relation,object=value,quote=quote)
        prior=fact('a','原约','3月2日',old)
        prior['time']=dict(role='event',start='2026-03-02')
        op=dict(action='ADD',intent_id='a',kind='episode',state='plan',text='2026-03-09 取样交接探头',
                event_start='2026-03-09',event_end='2026-03-09',quote='，'.join((old,new,detail)),search_terms=['取样'],
                facts=[prior,fact('a','改为','3月9日',new),fact('b','交接','探头',detail)])
        later=dict(action='ADD',intent_id='c',kind='semantic',text=note,quote=note,search_terms=['探头'],
                   facts=[fact('c','包装','硬壳',note)])
        review=dict(kind='reported_change',matched_ids=[],previous_quote=old,current_quote=new)
        result,_=self.send(text,items,[op,later],[],repairs=[json.dumps(review)])
        receipts=[r for r in result['receipts'] if r['action']=='ADD']
        self.assertEqual([r['intent_id'] for r in receipts],['a','c'])
        self.assertEqual(set(receipts[0]['covered_intents']),{'a','b'})
        self.assertFalse(any(r['action']=='TASK_ASK' for r in result['receipts']))
        for day,expected in [('2026-03-02',[]),('2026-03-09',[receipts[0]['id']])]:
            p=parse_plan(dict(operation='list',filters={'state':'plan'},time_constraints=[
                dict(role='event',start=day,end=day)]))
            rows,_=execute(self.store,self.engine.index,p,'日程',False,(),{})
            self.assertEqual([r['id'] for r in rows],expected)
        # Now an existing target prevents confirming another fresh insertion.
        rejected=dict(review,matched_ids=[receipts[0]['id']])
        again,_=self.send(text,items,[op,later],[],repairs=[json.dumps(rejected)])
        self.assertFalse(any(r['action'] in ('ADD','REPLACEMENT','UPDATE') for r in again['receipts']))
        self.assertEqual(len(self.store.memories()),2)

    def test_quote_repair_keeps_valid_sibling_grounding(self):
        a,b='去港口检查设备','记录仪需要校时'
        raw='上午'+a+'。'+b
        items=[dict(id=k,kind='memory',purpose='assert',quote=v,goal=v) for k,v in [('a',a),('b',b)]]
        bad=dict(subject='用户',relation='检查',object='设备',basis_id='a',verified=True,quote='上午'+a)
        sibling=dict(subject='记录仪',relation='需要',object='校时',basis_id='b',verified=True,quote=b)
        combined=dict(action='ADD',kind='episode',intent_id='a',text=raw,quote=raw,search_terms=['设备'],facts=[bad,sibling])
        correction=dict(combined,facts=[dict(bad,quote=a)])
        result,_=self.send(raw,items,[combined],[],repairs=[json.dumps(correction)])
        receipt=next(r for r in result['receipts'] if r['action']=='ADD')
        self.assertEqual(set(receipt['covered_intents']),{'a','b'})
        self.assertFalse(any(r['action']=='TASK_ASK' for r in result['receipts']))
        trace=json.loads(self.store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])
        self.assertFalse(any(m['messages'][0]['content'].startswith('只为 missing') for m in trace['model_calls'] if 'messages' in m))

    def test_missing_assertion_gets_one_grounded_write(self):
        first='轮胎需要换新'
        second='备用轮胎放在仓库'
        items=[dict(id=k,kind='memory',purpose='assert',quote=q,goal=q) for k,q in [('a',first),('b',second)]]
        def op(k,q,relation,value):
            return dict(action='ADD',kind='semantic',intent_id=k,text=q,quote=q,search_terms=['轮胎'],
                        facts=[dict(basis_id=k,verified=True,subject='轮胎',relation=relation,object=value,quote=q)])
        primary=op('a',first,'状态','需要换新')
        supplementary=op('b',second,'位置','仓库')
        result,_=self.send(first+'。'+second,items,[primary],[],repairs=[
            json.dumps(dict(operations=[primary,supplementary]))])
        self.assertEqual([r['intent_id'] for r in result['receipts'] if r['action']=='ADD'],['a','b'])
        self.assertEqual(len(self.store.memories()),2)

    def test_explicit_memory_save_only_confirms_committed_items(self):
        raw='请帮我记住宁宁怕冷'
        item=dict(id='a',kind='memory',purpose='assert',quote='宁宁怕冷',goal='保存偏好')
        op=dict(action='ADD',kind='semantic',intent_id='a',text='宁宁怕冷',quote='宁宁怕冷',
                facts=[dict(subject='宁宁',relation='偏好',object='保暖',quote='宁宁怕冷',verified=True,basis_id='a')])
        result,calls=self.send(raw,[item],[op],[])
        self.assertEqual(calls,2)
        self.assertEqual(result['answer'],'我记下了。')
        self.assertEqual(result['metrics']['answer_mode'],'memory_receipt')
        self.assertTrue(result['receipts'][0]['id'])

    def test_reader_effort_is_limited_only_for_supported_endpoint(self):
        from unittest.mock import Mock
        for host,configured,expected in [('api.deepseek.com',None,'low'),('api.deepseek.com','high','high'),('reader.invalid',None,None)]:
            settings=dict(ANSWER_BASE_URL='https://'+host,ANSWER_MODEL='deepseek-flash')
            if configured:settings['ANSWER_REASONING_EFFORT']=configured
            client=Client(settings)
            response=Mock(status_code=200)
            response.json.return_value=dict(choices=[{'message':{'content':'已收到'}}],usage={})
            with patch.object(client.session,'post',return_value=response) as post:
                client.call('ANSWER',[dict(role='user',content='你好')])
            self.assertEqual(post.call_args.kwargs['json'].get('reasoning_effort'),expected)

    def test_all_selected_versions_reach_the_reader_without_a_default_cap(self):
        from v3.src.backend.models import AnswerCapacityError
        for n in range(55):
            text=f'设备 {n} '+'资料'*140
            self.store.commit('旧会话',text,[dict(action='ADD',kind='episode',text=text,quote=text)])
        text='设备'
        item=dict(id='q',kind='query',quote=text,goal=text)
        q=dict(intent_id='q',query=text,plan=dict(operation='lookup',budget={'tokens':1,'followups':0}))
        with patch.object(self.client,'reply',return_value=('查到了。',{})) as reader:
            result,_=self.send(text,[item],[],[q])
            blocks=reader.call_args.args[0][1]['content'].splitlines()[1:]
            labels=[json.loads(line)['label'] for line in blocks]
            self.assertEqual(labels,[f'M{i}' for i in range(1,56)])
            self.assertGreater(result['metrics']['request_tokens_estimated'],32768)
            self.assertEqual((result['metrics']['k_fetch'],result['metrics']['k_context'],result['metrics']['budget_omitted']),(55,55,0))
            self.client.settings['ANSWER_CONTEXT_TOKENS']='4096'
            with self.assertRaisesRegex(AnswerCapacityError,'完整回答请求'):
                self.send(text,[item],[],[q])
            self.assertEqual(reader.call_count,1)
            log=json.loads(self.store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])
            self.assertEqual(len(log['selected_ids']),55)
            self.assertEqual(log['evidence_ids'],[])

    def test_multiple_score_prefixes_reach_the_reader_once_per_revision(self):
        ids={}
        for term in ('alpha','beta','alpha beta','unrelated'):
            ids[term]=[]
            for n in range(15):
                text=f'{term} {n}'
                receipts,_=self.store.commit('seed',text,[dict(action='ADD',kind='semantic',quote=text,text=text)])
                ids[term].append(receipts[0]['id'])
        # Separate searches and overlapping results; only documents before the
        # natural boundary belong to the union, regardless of the old read cap.
        items=[dict(id=k,kind='query',quote=k,goal=k) for k in ('alpha','beta')]
        queries=[dict(intent_id=k,query=k,plan=dict(operation='lookup',budget={'followups':0})) for k in ('alpha','beta')]
        with patch.object(self.client,'reply',return_value=('查询完成',{})) as reader:
            result,_=self.send('alpha beta',items,[],queries)
        steps=json.loads(self.store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])['retrieval']['steps']
        expected=set()
        for step in steps:
            hits=step['outcome']['hits']
            score=step['outcome']['scoring']
            self.assertEqual(score['lanes'][0]['cut_reason'],'score_drop')
            self.assertEqual(len(hits),score['natural_cut'])
            self.assertGreater(len(hits),8)
            expected.update(hits)
        wire=[json.loads(l)['label'] for l in reader.call_args.args[0][1]['content'].splitlines()[1:]]
        self.assertEqual(len(wire),len(expected))
        self.assertEqual(set(wire),{f'M{i}' for i in expected})
        self.assertFalse(set(result['ids']) & set(ids['unrelated']))

    def test_provider_capacity_error_is_reported_without_a_trimmed_retry(self):
        from unittest.mock import Mock
        from v3.src.backend.models import AnswerCapacityError
        client=Client(dict(ANSWER_BASE_URL='https://reader.invalid',ANSWER_MODEL='test'))
        refusal=Mock(status_code=400,text='{"error":{"code":"context_length_exceeded"}}')
        with patch.object(client.session,'post',return_value=refusal) as post:
            with self.assertRaisesRegex(AnswerCapacityError,'完整请求'):
                client.call('ANSWER',[dict(role='user',content='查询')])
            post.assert_called_once()

    def test_explicit_token_limit_cannot_silently_prune(self):
        from v3.src.backend.models import AnswerCapacityError
        self.seed()
        q=dict(self.request,plan=dict(self.request['plan'],budget={'tokens':1,'followups':0},budget_basis={'tokens':'最多1 token'}))
        with patch.object(self.client,'reply') as reader:
            with self.assertRaisesRegex(AnswerCapacityError,'本轮明确指定'):
                self.send('查作业截止，证据最多1 token',[self.query],[],[q])
            reader.assert_not_called()

    def test_parallel_and_dependent_reminder(self):
        self.seed()
        for dependent, expected in [(False,'2099-01-10T09:00'),(True,'2099-01-12T11:30')]:
            task = dict(self.task,depends_on=['q'] if dependent else [])
            result,calls = self.send('查作业截止；提醒我',[self.query,task],[self.action],[self.request])
            self.assertEqual(calls,3)
            self.assertIn('查询完成',result['answer'])
            self.assertIn('已安排',result['answer'])
            self.assertTrue(any(t['due'].startswith(expected) for t in tasks(self.store.db)))
            self.assertIn('回答助手 · 生成回复',self.stages)

    def test_missing_prerequisite_and_failed_independent_reminder(self):
        result,_ = self.send('查作业截止；提醒我',[self.query,dict(self.task,depends_on=['q'])],
                             [self.action],[self.request])
        self.assertIn('请提供确切的提醒时间',result['answer'])
        result,_ = self.send('查作业截止；提醒我',[self.query,self.task],
                             [dict(self.action,due='invalid')],[self.request],repairs=['{}'])
        self.assertIn('查询完成',result['answer'])
        self.assertIn('提醒未完成',result['answer'])
        self.assertEqual(tasks(self.store.db),[])

    def test_embedded_reminder_content_is_not_a_query(self):
        result,calls = self.send('提醒我明天查作业截止',[self.task],[self.action],[])
        self.assertEqual(calls,2)
        self.assertEqual(result['metrics']['answer_mode'],'task_receipt')
        self.assertFalse(any('执行查询' in stage for stage in self.stages))

    def test_mismatch_keeps_independent_read_and_blocks_write(self):
        self.check.update(grounded=False,safe_queries=['q'],question='你要创建哪个提醒？')
        result,_ = self.send('查作业截止；提醒我',[self.query,self.task],[self.action],[self.request])
        self.assertIn('查询完成',result['answer'])
        self.assertIn('你要创建哪个提醒',result['answer'])
        self.assertEqual(tasks(self.store.db),[])

    def test_partial_plan_commits_grounded_slot_fact_and_salvages_it_from_bad_sibling(self):
        self.check.update(grounded=False,covered=False,question='提醒时间是什么？')
        text='我住在海边。提醒我'
        item=dict(id='a',kind='memory',purpose='assert',quote='我住在海边',goal='保存住址')
        fact=dict(subject='我',relation='residence',object='海边',quote=item['quote'],basis_id='a',verified=True)
        op=dict(action='ADD',intent_id='a',slot='user.residence',kind='semantic',text=item['quote'],
                quote=item['quote'],facts=[fact,dict(fact,quote='没有说过的话')])
        self.send(text,[item,self.task],[op,self.action],[],repairs=['{}'])
        rows=self.store.memories()
        self.assertEqual([(r['slot'],r['text']) for r in rows],[('user.residence',item['quote'])])
        self.assertEqual(tasks(self.store.db),[])

    def test_recall_summary_persists_only_boundary(self):
        for name in ('甲','乙','丙','丁'):
            self.store.commit('旧会话',name,[dict(action='ADD',kind='semantic',text=name,quote=name)])
        self.send('查作业截止',[self.query],[],[self.request])
        summaries = [r[0] for r in self.store.db.execute('SELECT summary FROM recall_summaries')]
        self.assertEqual(len(summaries),2)
        self.assertIn('有效召回 0 条，保底补入 3 条',summaries[0])
        self.assertEqual(summaries[0].count('0.000'),3)
        stats = dict(selection='adaptive', retained=5, boundary=dict(last=.51,next=.1,
                     fallback_scores=[],diversified=False))
        self.assertIn('第 5 条相关度 0.510，下一条 0.100',recall_summary(stats,5))

    def test_turn_22_empty_view_runs_lunch_lookup(self):
        quote='我喜欢吃辣'
        self.store.commit('旧会话',quote,[dict(action='ADD',kind='semantic',text=quote,quote=quote,
            facts=[dict(subject='用户',relation='preference',object='辣',quote=quote)])])
        text='给我推荐点简单的午饭'
        item=dict(id='q',kind='query',quote=text,goal='推荐简单午饭',search_goal='用户饮食口味偏好')
        query=dict(intent_id='q',query='用户饮食口味偏好 喜欢吃辣 可接受清淡',plan=dict(operation='lookup',
            entities=[],requested_fields=['preference'],view='',completeness='complete',evidence_detail='raw',
            budget=dict(tokens=800,page_size=20,followups=0)))
        result,_=self.send(text,[item],[],[query])
        self.assertEqual(result['ids'],[1])
        packet=json.loads(result['messages'][1]['content'].splitlines()[1])
        self.assertIn(dict(subject='用户',relation='preference',object='辣'),packet['facts'])
        self.assertNotIn('sources',packet)
        trace=json.loads(self.store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])
        self.assertEqual(trace['query_plans'][0]['query'],item['search_goal'])
        self.assertEqual(trace['query_plans'][0]['plan']['view'],'current')
        from v3.src.backend.query_plan import parse_plan
        self.assertEqual(parse_plan(dict(operation='history',view=''))['view'],'history')
        self.assertEqual(parse_plan(dict(operation='lookup',view='history'))['view'],'history')

    def test_turn_23_missing_matches_pauses_only_that_intent(self):
        self.seed()
        note='作业写完了'
        progress=dict(id='m',kind='memory',purpose='progress',quote=note,goal=note)
        bad=dict(intent_id='m',action='PLAN_STATUS',target_id=1,status='written',quote=note)
        result,calls=self.send('作业写完了；提醒我；查作业截止',[progress,self.task,self.query],
                               [bad,self.action],[self.request],answer='作业截止时间是12:30 [M1]',repairs=['{}'])
        self.assertEqual(calls,4)
        self.assertIn('已安排',result['answer'])
        self.assertIn('12:30',result['answer'])
        self.assertIn('未能保存',result['answer'])
        self.assertEqual(sum(r['action']=='OPERATION_FAILED' for r in result['receipts']),1)
        self.assertIsNone(self.store.db.execute('SELECT * FROM plan_status').fetchone())
        trace=json.loads(self.store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])
        failure=trace['validation_failures'][0]
        self.assertEqual((failure['intent_id'],failure['action'],failure['field']),('m','PLAN_STATUS','matches'))
        self.assertTrue(any(x['ms']>=0 and '管理助手' in x['stage'] for x in trace['stage_times']))

    def test_unknown_view_reports_unfinished_query(self):
        query=dict(self.request,plan=dict(self.request['plan'],view='invalid'))
        result,_=self.send('查作业截止',[self.query],[],[query])
        self.assertIn('记忆查询未完成',result['answer'])
        self.assertEqual(result['receipts'][0]['stop_reason'],'unsupported_view')

    def test_plan_failure_uses_available_identity_and_preserves_failure_receipt(self):
        self.client.settings.update(WOT_CONTEXT_CACHE='1',MEMORY_RESIDENT_TOKENS=1200)
        quote='你的名字是山岬'
        self.store.commit('其他会话',quote,[dict(action='ADD',kind='semantic',text=quote,quote=quote)])
        question='你叫什么'
        item=dict(id='q',kind='query',quote=question,goal='查询助手的名字')
        query=dict(intent_id='q',query='助手姓名',plan=dict(operation='lookup',requested_fields=['name'],
                   filters=[],ambiguties=[]))
        result,_=self.send(question,[item],[],[query],answer='我叫山岬 [M1]。',repairs=['{"ambiguities":[]}'])
        self.assertEqual(result['answer'],'我叫山岬 [M1]。')
        self.assertEqual(result['receipts'][0]['answer_status'],'unsupported')
        self.assertIn('CONTEXT_ONLY',result['messages'][-1]['content'])
        self.assertIn(question,result['messages'][-1]['content'])
        self.assertEqual(result['ids'],[1])

    def test_plan_failure_can_answer_from_previous_dialogue(self):
        self.client.settings['WOT_CONTEXT_CACHE']='1'
        from v3.src.backend import context_cache
        context_cache.install(self.store)
        self.store._context_events=True
        previous=self.store.reserve_request('新会话','prior','开会时间是下午三点')
        self.store.claim_request('prior')
        self.store.add_answer('新会话','好的。',user_message=previous['user_message_id'],request_id='prior')
        question='刚才说几点开会'
        item=dict(id='q',kind='query',quote=question,goal=question)
        query=dict(self.request,plan=dict(self.request['plan'],view='invalid'))
        result,_=self.send(question,[item],[],[query],answer='下午三点。',repairs=['{}'])
        self.assertIn('下午三点',json.dumps(result['messages'][:-1],ensure_ascii=False))
        self.assertEqual(result['answer'],'下午三点。')

    def test_view_repair_is_independent_of_topic_and_keeps_constraints(self):
        for subject, wrong_view, restored in [('课程项目','overview','current'),('通勤方式','table','history')]:
            with self.subTest(subject=subject):
                text=f'查{subject}'
                item=dict(id='q',kind='query',quote=text,goal=subject)
                plan=dict(operation='lookup',view=wrong_view,filters={'kind':'semantic'},
                          time_constraints=[],requested_fields=['status'])
                query=dict(intent_id='q',query=subject,plan=plan)
                response=dict(check=self.check,queries=[query],operations=[])
                with patch.object(self.client,'call',side_effect=[(json.dumps(response),{}),
                        (json.dumps(dict(view=restored,filters={})),{})]):
                    _,metric=self.client.plan(text,[],[],[],[],[item])
                normalized=metric['queries'][0]['plan']
                self.assertEqual(normalized['view'],restored)
                self.assertEqual(normalized['filters'],{'kind':'semantic'})
                self.assertEqual(normalized['operation'],'lookup')
                self.assertEqual(metric['plan_repairs'][0]['original'],wrong_view)

    def test_each_agent_rechecks_corrected_output(self):
        client=self.client
        text='看看通勤安排'
        item=dict(id='q',kind='query',quote=text,goal=text)
        with patch.object(client,'call',side_effect=[('{"items":[]}',{}),(json.dumps(dict(items=[item])),{})]) as call:
            items,usage=client.decompose(text,[])
            self.assertEqual(items,[item])
            self.assertEqual(usage['attempts'],2)
            self.assertIn('校验错误',call.call_args.args[1][-1]['content'])
        with patch.object(client,'call',side_effect=[('{"action":"raw","ids":[99]}',{}),('{"action":"finish"}',{})]):
            self.assertEqual(client.review({},dict(hits=[1],missing_facts=[])),{'action':'finish'})
        derived=dict(id=1,search_terms=[],facts=[dict(subject='我',relation='通勤',object='步行',quote='我步行')])
        with patch.object(client,'call',side_effect=[('{"items":[]}',{}),(json.dumps(dict(items=[derived])),{})]):
            self.assertEqual(client.derive([dict(id=1,quote='我步行')]),[derived])
        messages=[dict(role='system',content='回答'),dict(role='system',content='证据\n{"label":"M1"}')]
        with patch.object(client,'call',side_effect=[('回答 [M99]',{}),('回答 [M1]',{})]):
            self.assertEqual(client.reply(messages)[0],'回答 [M1]')

    def test_single_corrected_operation_commits_once(self):
        self.seed()
        text='作业写完了；查作业截止'
        item=dict(id='m',kind='memory',purpose='progress',quote='作业写完了',goal='更新作业')
        op=dict(action='PLAN_STATUS',intent_id='m',quote=item['quote'],target_id=1,status='written')
        r,_=self.send(text,[item,self.query],[op],[self.request],repairs=[json.dumps(dict(op,matches=[1]))])
        self.assertIn(1,r['ids'])
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM plan_status').fetchone()[0],1)

    def _report_with_companion(self, verified):
        self.seed()
        text='交作业时我遇到了同学'
        items=[dict(id=k,kind='memory',purpose='assert',quote=text,goal=v)
               for k,v in [('done','记录交作业'),('meet','记录遇到同学')]]
        fact=dict(subject='我',quote=text,verified=True)
        record=dict(intent_id='done',action='ADD',kind='episode',text=text,quote=text,facts=[
            dict(fact,basis_id='done',relation='已交',object='作业'),
            dict(fact,basis_id='meet',relation='遇到',object='同学')])
        status=dict(intent_id='done',action='PLAN_STATUS',target_id=1,status='submitted',quote=text)
        verdict=dict(confirmed=verified,kind='memory',purpose='progress',operation=dict(status,matches=[1]))
        result,_=self.send(text,items,[record,status],[],repairs=[json.dumps(verdict)])
        return result

    def test_one_assertion_can_record_actual_event_and_finish_prior_plan(self):
        result=self._report_with_companion(True)
        self.assertEqual({r['action'] for r in result['receipts']},{'ADD','PLAN_STATUS'})
        self.assertEqual(set(next(r for r in result['receipts'] if r['action']=='ADD')['covered_intents']),{'done','meet'})

    def test_uncertain_status_does_not_hide_companion_event(self):
        result=self._report_with_companion(False)
        self.assertIn('ADD',{r['action'] for r in result['receipts']})
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM plan_status').fetchone()[0],0)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM memory_write_jobs WHERE state='review'").fetchone()[0],1)

    def test_update_can_report_a_verified_plan_result(self):
        self.seed()
        text='已经交了'
        item=dict(id='m',kind='memory',purpose='update',quote=text,goal='记录作业提交结果')
        op=dict(intent_id='m',action='PLAN_STATUS',quote=text,target_id=1,status='submitted')
        envelope=dict(request=text,intent=item,operation=dict(op,matches=[1]))
        result,_=self.send(text,[item],[op],[],repairs=[json.dumps(envelope)])
        self.assertEqual([(r['id'],r['status']) for r in result['receipts'] if r['action']=='PLAN_STATUS'],[(1,'submitted')])
        self.assertEqual(len(self.store.memories()),1)

    def test_uncertain_repaired_plan_result_requires_confirmation(self):
        self.seed()
        text='已经做完了'
        item=dict(id='m',kind='memory',purpose='update',quote=text,goal='记录完成状态')
        op=dict(intent_id='m',action='PLAN_STATUS',quote=text,target_id=1,status='completed')
        result,_=self.send(text,[item],[op],[],repairs=[json.dumps(dict(op,matches=[1],confirm_target=True))])
        self.assertFalse(any(r['action']=='PLAN_STATUS' for r in result['receipts']))
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM plan_status').fetchone()[0],0)
        self.assertIn('作业',result['answer'])

    def test_turn_nine_resolves_entity_then_packs_facts_before_opening_sources(self):
        from unittest.mock import patch
        from v3.src.backend import representations
        for name in ('cheese','Ann','Anna'):
            text=f'名称是{name}'
            self.store.commit('seed',text,[dict(action='ADD',kind='semantic',text=text,quote=text,
                search_terms=[name],facts=[dict(subject=name,relation='name',object=name,quote=text)])])
        text='C的生日是下周日。附带段落不应进入普通查询。'
        quote='C的生日是下周日'
        self.store.commit('seed',text,[dict(action='ADD',kind='semantic',text='C 的生日已确认',quote=quote,
            facts=[dict(subject='C',relation='birthday',object='2026-11-29',quote=quote)])])
        def ask(user,entity,field):
            item=dict(id='q',kind='query',quote=user,goal=user)
            plan=dict(intent_id='q',query=user,plan=dict(operation='lookup',entities=[entity],
                requested_fields=[field],evidence_detail='raw',budget=dict(tokens=1000,followups=0)))
            return self.send(user,[item],[],[plan])[0]
        with patch.object(representations,'source',side_effect=AssertionError('unexpected full message')),patch.object(
                representations,'excerpts',side_effect=AssertionError('unexpected original quote')):
            r=ask('C的信息再查一次','C','birthday')
            self.assertEqual(r['ids'],[4])
            packet=json.loads(r['messages'][1]['content'].splitlines()[1])
            self.assertEqual(packet,dict(label='M4',facts=[dict(subject='C',relation='birthday',object='2026-11-29')]))
            self.assertEqual(r['metrics']['source_reads'],[])
            self.assertEqual(ask('查 Ann 的名字','Ann','name')['ids'],[2])
        with patch.object(representations,'source',side_effect=AssertionError('quote needs no full message')):
            r=ask('C 的生日，我当时原话怎么说？','C','birthday')
            self.assertIn(quote,r['messages'][1]['content'])
            self.assertNotIn('附带段落',r['messages'][1]['content'])
            self.assertEqual(r['metrics']['source_reads'][0]['ids'],[4])
        r=ask('给我看 C 生日那条完整原文','C','birthday')
        self.assertIn('附带段落',r['messages'][1]['content'])

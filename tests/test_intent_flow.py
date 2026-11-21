import json
import tempfile
import unittest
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
            result,_=self.send(text,[item,current],[operation,origin],[])
            receipts={r.get('intent_id'):r for r in result['receipts']}
            self.assertIn(receipts['b']['action'],('ADD','DEDUP'))
            self.assertFalse(any(r['action']=='TASK_ASK' for r in receipts.values()))
            row=next(r for r in self.store.memories() if r['id']==receipts['b']['id'])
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

    def test_manager_budget_needs_a_user_limit(self):
        self.seed()
        for text,basis,limit in [('查作业截止',{},None),('查作业截止，证据最多100 tokens',{'tokens':'最多100 tokens'},100)]:
            plan=dict(self.request['plan'],budget={'tokens':limit or 1,'followups':0},budget_basis=basis)
            self.send(text,[self.query],[],[dict(self.request,plan=plan)])
            trace=json.loads(self.store.db.execute('SELECT trace FROM logs.turn_context ORDER BY turn_id DESC LIMIT 1').fetchone()[0])
            self.assertEqual(trace['query_plans'][0]['plan']['budget'].get('tokens'),limit)
            if limit is None:self.assertEqual(trace['evidence_ids'],[1])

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
        self.assertIn('还没对上',result['answer'])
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

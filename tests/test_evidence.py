import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from v3.src.backend import representations as reps
from v3.src.backend.evidence import run, run_queries
from v3.src.backend.query_plan import execute,parse_plan
from v3.src.backend.retrieval import Index
from v3.src.backend.store import Store

class EvidenceTests(unittest.TestCase):
    def test_independent_query_lanes_overlap_with_isolated_connections_and_ordered_join(self):
        from v3.src.backend.models import Client, active_request, before_model_use
        ref=self.write('marker is blue','marker','color','blue')
        req=self.s.reserve_request('s','req-q','combined question')
        self.s.claim_request('req-q')
        gate=threading.Barrier(2)
        sessions={}
        completed=set()
        lock=threading.Lock()
        def execute(store,index,client,plan,query,hybrid,previous,anchor,start,end,progress):
            if query in ('first','second'):
                self.assertIsNot(store,self.s)
                self.assertEqual(active_request.get(),'req-q')
                before_model_use.get()()
                with lock:
                    sessions[query]=(id(store.db),id(client.session))
                gate.wait(timeout=5)
                with lock:
                    completed.add(query)
            else:
                self.assertEqual(completed,{'first','second'})
            rows=[r for r in store.memories() if r['id']==ref]
            step=dict(phase=query,query=query,outcome=dict(hits=[ref]))
            return rows,dict(steps=[step],raw_ids=[],source_reasons={},full_ids=[]),dict(
                answer_status='found',coverage='partial' if query=='second' else 'complete')
        deps={'first':[], 'dependent':['first'],'second':[], 'blocked':['second']}
        items={k:dict(quote=k,depends_on=ds) for k,ds in deps.items()}
        queries=[dict(intent_id=k,query=k,plan=parse_plan(dict(operation='lookup'))) for k in deps]
        token=active_request.set('req-q')
        try:
            with patch('v3.src.backend.evidence.run',side_effect=execute):
                rows,metrics,reports=run_queries(self.s,self.index,Client({}),queries,False,[],{},None,None,
                    req['user_message_id'],lambda stage:None,items)
        finally:
            active_request.reset(token)
        self.assertNotEqual(sessions['first'][0],sessions['second'][0])
        self.assertNotEqual(sessions['first'][1],sessions['second'][1])
        self.assertEqual([s['intent_id'] for s in metrics['steps']],['first','dependent','second'])
        self.assertEqual(list(rows[0]['query_views']),['first','dependent','second'])
        self.assertEqual(reports['blocked']['stop_reason'],'dependency')

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Store(Path(tmp.name)/'e.db')
        self.addCleanup(self.s.close)
        self.index=Index(self.s)
    def write(self,text,subject,relation,value,**extra):
        f=dict(subject=subject,relation=relation,object=value,quote=text)
        f.update(extra.pop('qualifiers',{}))
        op=dict(action='ADD',text=text,quote=text,kind='semantic',search_terms=[subject],facts=[f])
        op.update(extra)
        return self.s.commit('s',text,[op])[0][-1]['id']
    def query(self,op,**args):
        p=parse_plan(dict(operation=op,**args))
        return execute(self.s,self.index,p,'查询',False,(),{},None,None)
    def test_preference_and_raw_coverage(self):
        i=self.write('工作时我只用中文','我','language','中文',qualifiers={'condition':'工作时','negated':False})
        self.s.commit('s','Atlas E1041 通过重建配置修复。',[dict(action='ADD',text='错误处理',quote='Atlas E1041 通过重建配置修复。',kind='episode')])
        rows,r=self.query('lookup',entities=['我'],requested_fields=['language'])
        self.assertIn(i,r['exact_ids'])
        self.assertEqual(reps.representation(self.s.db,i)['facts'][0]['condition'],'工作时')
        rows,r=self.query('lookup',entities=['E1041'],evidence_detail='raw')
        self.assertIn(2,r['exact_ids'])
        self.assertEqual(r['coverage'],'partial')
        self.assertEqual(len(rows),len({x['id'] for x in rows}))

    def test_versions_delay_history_and_forget(self):
        common=dict(kind='episode',state='plan')
        a=self.write('Atlas 11月20日截止','Atlas','deadline','2026-11-20',event_start='2026-11-20',event_end='2026-11-20',**common)
        b=self.write('Atlas 延至11月25日','Atlas','deadline','2026-11-25',action='UPDATE',target_id=a,event_start='2026-11-25',event_end='2026-11-25',**common)
        self.assertEqual(reps.version_info(self.s.db,b),dict(memory_id=a,version=2))
        self.assertEqual([x['id'] for x in self.query('history',entities=['Atlas'])[0]],[a,b])
        self.assertEqual(self.query('aggregate',entities=['Atlas'],filters={'function':'count_delays'})[1]['aggregate']['value'],1)
        self.assertEqual(self.query('aggregate',entities=['Atlas'])[1]['aggregate']['value'],1)
        self.assertEqual(reps.source(self.s.db,a)[0]['text'],'Atlas 11月20日截止')
        self.s.forget(b)
        self.assertFalse(reps.source(self.s.db,a))
        self.assertEqual(self.query('history',entities=['Atlas'])[0],[])

    def test_raw_without_extraction_and_revoke(self):
        self.s.commit('s','E1041 用重建缓存解决',[])
        rows,r=self.query('lookup',entities=['E1041'],evidence_detail='raw')
        self.assertEqual(rows[0]['id'],-1)
        self.s.commit('s','请忘掉这条原句',[dict(action='FORGET_SOURCE',message_id=1,quote='E1041 用重建缓存解决')])
        self.assertEqual(self.query('lookup',entities=['E1041'],evidence_detail='raw')[0],[])
        self.assertFalse(reps.source(self.s.db,-1))

    def test_as_of_status_uses_the_bound_instant(self):
        i=self.write('项目等待签字','项目','requires','签字',kind='episode',state='plan')
        before=self.s.db.execute('SELECT created_at FROM memories WHERE id=?',(i,)).fetchone()[0]
        self.s.commit('s','取消项目',[dict(action='PLAN_STATUS',target_id=i,status='cancelled',quote='取消项目')])
        current=reps.representation(self.s.db,i)
        self.assertIn('cancelled',[f['object'] for f in current['facts']])
        past=reps.representation(self.s.db,i,at=before)
        self.assertNotIn('cancelled',[f['object'] for f in past['facts']])
    def test_structured_read_count_is_independent_of_rows_within_one_batch(self):
        counts = []
        for i in range(16):
            self.write(f'库房设备 {i}', '库房', '库存', str(i))
            if i not in (0, 15):
                continue
            statements = []
            self.s.db.set_trace_callback(statements.append)
            try:
                rows, report = self.query('list', entities=['库房'])
            finally:
                self.s.db.set_trace_callback(None)
            self.assertEqual([r['id'] for r in rows], list(range(1, i + 2)))
            self.assertEqual(report['coverage'], 'complete')
            counts.append(len(statements))
        self.assertEqual(counts[0], counts[1])

    def test_feedback_and_answer_source_reads_do_not_scale_with_each_selected_row(self):
        from v3.src.backend.engine import Engine
        from v3.src.backend.models import Client
        query='Atlas 的复核地点'
        engine=Engine(self.s, Client({}))
        reviews=[]
        def call(channel,messages):
            prompt=messages[0]['content']
            if channel=='ANSWER':
                packets=[json.loads(line) for line in messages[1]['content'].splitlines()[1:]]
                self.assertTrue(all('sources' not in packet for packet in packets))
                return '已核对 [M1]',{}
            if '你负责理解请求' in prompt:
                out=dict(items=[dict(id='q',kind='query',quote=query,goal=query)])
            elif '你是长期记忆管理员' in prompt:
                out=dict(check=dict(restated=query,covered=True,grounded=True),operations=[],queries=[
                    dict(intent_id='q',query=query,plan=dict(operation='lookup',entities=['Atlas'],
                         requested_fields=['location'],completeness='complete',budget={'followups':1}))])
            elif '根据检索结果' in prompt:
                reviews.append(json.loads(messages[1]['content'])['outcome'])
                out=dict(action='finish')
            else:
                self.fail(prompt[:64])
            return json.dumps(out),{}
        counts=[]
        for i in range(64):
            self.write(f'Atlas 设备 {i} 需要复核','Atlas','item',f'设备{i}',kind='episode',state='plan')
            if i not in (11,63):continue
            statements=[]
            self.s.db.set_trace_callback(statements.append)
            try:
                with patch.object(engine.client,'call',side_effect=call):
                    result=engine.turn(str(i),query,hybrid=False)
            finally:
                self.s.db.set_trace_callback(None)
            self.assertEqual(len(result['ids']), i+1)
            self.assertTrue(all('quote' not in f for r in reviews[-1]['fact_evidence'] for f in r['facts']))
            counts.append(sum('FROM fact_entries f' in sql for sql in statements))
            self.assertFalse(any('SELECT time_kind,certainty FROM memory_times WHERE memory_id=' in sql
                                 for sql in statements))
        self.assertGreater(counts[0],0)
        self.assertEqual(counts[0],counts[1])

    def test_request_snapshots_keep_instants_distinct_and_read_new_status(self):
        from v3.src.backend.evidence import fact_snapshots
        mid=self.write('项目等待签字','项目','requires','签字',kind='episode',state='plan')
        at=self.s.db.execute('SELECT created_at FROM memories WHERE id=?',(mid,)).fetchone()[0]
        original=fact_snapshots(self.s.db,[(mid,None),(mid,at)])
        self.s.commit('s','取消项目',[dict(action='PLAN_STATUS',target_id=mid,status='cancelled',quote='取消项目')])
        snapshots=fact_snapshots(self.s.db,[(mid,None),(mid,at),(mid,None)])
        self.assertEqual(snapshots[mid,at],original[mid,at])
        self.assertNotEqual(snapshots[mid,None],original[mid,None])
        self.assertEqual(snapshots[mid,None]['facts'][-1]['object'],'cancelled')
        self.assertNotIn('quote',snapshots[mid,None]['facts'][-1])

    def test_raw_derivation_refreshes_followup_reads(self):
        text='样本装在密封箱里'
        self.s.commit('s',text,[dict(action='ADD',kind='semantic',text='样本收纳',quote=text)])
        class Manager:
            def review(self,plan,feedback):
                return dict(action='raw',ids=[1],field='容器')
            def derive(self,items):
                return [dict(id=1,search_terms=['样本'],facts=[dict(subject='样本',relation='容器',
                                                                 object='密封箱',quote=text)])]
        plan=parse_plan(dict(operation='lookup',entities=['样本'],requested_fields=['容器'],budget={'followups':2}))
        rows, stats, _=run(self.s,self.index,Manager(),plan,'样本在哪',False,(),{},None,None)
        self.assertTrue(any(s['phase']=='补抽取后重查' and 1 in s['outcome']['exact_ids'] for s in stats['steps']))
        self.assertEqual(rows[0]['rep']['facts'][0]['object'],'密封箱')

    def test_page_ambiguity_unknown_operation(self):
        for x in ('甲','乙'):
            self.write(x+'需签字',x,'requires','签字')
        self.assertEqual(parse_plan(dict(operation='lookup',view={'mode':'current'}))['view'],'current')
        rows,r=self.query('list',budget={'page_size':1})
        self.assertEqual(len(rows),1)
        self.assertEqual(r['next_cursor'],1)
        self.assertEqual(r['coverage'],'partial')
        self.assertEqual(self.query('lookup',entities=[{'candidate_ids':[1,2]}])[1]['answer_status'],'ambiguous')
        self.assertEqual(self.query('forecast')[1]['answer_status'],'unsupported')
    def test_followup_prerequisite(self):
        self.write('报告前先复核','报告','requires','复核')
        self.write('复核由导师负责','复核','owner','导师')
        class Manager:
            def review(self,plan,feedback):
                assert 'owner' in feedback['missing_facts']
                return dict(action='prerequisite',depends_on='root',query='复核负责人',entity='复核',field='owner')
        p=parse_plan(dict(operation='relation',entities=['报告'],requested_fields=['owner'],filters={'relation':'requires'},budget={'followups':1}))
        rows,stats,_=run(self.s,self.index,Manager(),p,'报告负责人',False,(),{},None,None)
        self.assertEqual(stats['followups'][0]['entity'],'复核')
        self.assertEqual(len(stats['steps']),2)
        self.assertIn(2,stats['steps'][1]['outcome']['exact_ids'])

    def test_old_read_caps_cannot_shorten_the_score_prefix(self):
        for i in range(30):
            self.write(f'Atlas 计划第{i}项','Atlas','item',str(i))
        with patch.dict('os.environ',{'MEMORY_DEFAULT_READ':'1','MEMORY_HIGH_READ':'2',
                                     'MEMORY_SCORE_LOW':'0.99','MEMORY_SCORE_HIGH':'1'}):
            rows,stats=self.index.search('Atlas',hybrid=False)
            self.assertEqual((stats['cut_reason'],stats['natural_cut'],len(rows)),('no_drop',30,30))
            _,report=self.query('lookup',entities=['Atlas'],requested_fields=['item'])
            self.assertEqual(len(report['exact_ids']),30)
            self.assertIsNone(stats['distribution'][0]['cosine'])

    def test_nearby_turn_can_fill_field_only_inside_filtered_scope(self):
        seed=self.write('控制器需要检查外壳','控制器','note','外壳',kind='episode',state='plan')
        allowed=self.write('下一步用铝制面板','外壳','材质','铝',kind='episode',state='plan')
        excluded=self.write('上次用木制板','外壳','材质','木')
        query=parse_plan(dict(operation='lookup',view={'mode':'current'},entities=['控制器'],
            filters={'state':'plan'},requested_fields=['材料'],budget={'followups':2}))
        seen=[]
        class Reviewer:
            def review(self,plan,outcome):
                if not seen:
                    assert [r['id'] for r in outcome['fact_evidence']]==[seed]
                    assert outcome['can_expand']
                    seen.append(seed)
                    return dict(action='expand',field='材料')
                seen.extend(r['id'] for r in outcome['fact_evidence'])
                return dict(action='verify',supports={'材料':[allowed]})
        row=next(r for r in self.s.memories() if r['id']==seed)
        with patch.object(self.index,'search',return_value=([dict(row,score=1)],{'selection':'adaptive'})):
            rows,stats,_=run(self.s,self.index,Reviewer(),query,'外壳的要求',False,(),{},None,None)
        self.assertIn(allowed,seen)
        self.assertNotIn(excluded,seen)
        self.assertIn(allowed,[r['id'] for r in rows])
        self.assertEqual(stats['steps'][-1]['outcome']['supports_fields'],{'材料':[allowed]})

    def test_first_review_sees_entire_retained_set_without_automatic_search(self):
        ids=[self.write(f'记录编号{i}','团队','编号',str(i)) for i in range(41)]
        plan=parse_plan(dict(operation='lookup',requested_fields=['地点']))
        plan['_reformulation']='另外一种写法'
        class Review:
            def review(self,plan,feedback):
                assert [r['id'] for r in feedback['fact_evidence']]==ids
                assert 'additional_candidates' not in feedback and 'alternative_hits' not in feedback
                return dict(action='finish')
        with patch.object(self.index,'search',return_value=([dict(id=i,score=1) for i in ids],{})) as search, patch(
                'v3.src.backend.evidence.review_neighbours',side_effect=AssertionError('首轮擅自扩展')):
            _,stats,_=run(self.s,self.index,Review(),plan,'在哪里',False,(),{},None,None)
            search.assert_called_once()
        self.assertEqual([s['phase'] for s in stats['steps']],['查询'])

    def test_entity_overview_keeps_subject_facts_and_cuts_related_events(self):
        from v3.src.backend.evidence import arrange
        name='白鹭工作室'
        direct=[self.write(name+'负责人是小林',name,'owner','小林'),
                self.write(name+'在江湾',name,'location','江湾')]
        events=[self.write(f'蓝图复盘第{i}场',f'复盘{i}','participant',name,kind='episode') for i in range(3)]
        other_events=[self.write(f'每周活动第{i}场',f'活动{i}','participant',name,kind='episode') for i in range(4)]
        unrelated=self.write('蓝图蓝图蓝图复盘','另一团队','topic','蓝图',kind='episode')
        plan=parse_plan(dict(operation='overview',entities=[name]))
        rows,outcome=execute(self.s,self.index,plan,'蓝图复盘',False,(),{})
        self.assertEqual(set(outcome['overview_direct_ids']),set(direct))
        self.assertEqual({r['id'] for r in rows},set(direct+events))
        self.assertEqual(outcome['scoring']['cut_reason'],'score_drop')
        self.assertEqual(outcome['scoring']['candidates'],len(events+other_events))
        self.assertNotIn(unrelated,outcome['hits'])
        packets={r['id']:({'id':r['id']},{'label':f"M{r['id']}"}) for r in rows}
        evidence,_=arrange(packets,{'q':outcome['hits']},{'q':plan},[dict(intent_id='q',outcome=outcome)],len)
        ordered=[item['id'] for item,_ in evidence]
        self.assertEqual(set(ordered[:len(direct)]),set(direct))
        self.assertEqual(set(ordered[len(direct):]),set(events))

    def test_entity_overview_requires_evidence_of_identity(self):
        alias='晚星'
        owner=self.write('季华又称晚星','季华','alias',alias)
        fact=self.write('季华偏爱素色','季华','preference','素色')
        _,resolved=self.query('overview',entities=[alias])
        self.assertEqual(set(resolved['overview_direct_ids']),{owner,fact})
        _,unresolved=self.query('overview',entities=['同事'],ambiguities=['哪位同事？'])
        self.assertEqual(unresolved['answer_status'],'ambiguous')
        self.assertNotIn('overview_direct_ids',unresolved)
        self.write('另一位也叫晚星','余冬','alias',alias)
        _,shared=self.query('overview',entities=[alias])
        self.assertNotIn('overview_direct_ids',shared)
        self.assertEqual(shared['answer_status'],'ambiguous')

    def test_planned_wording_finds_complementary_eligible_evidence(self):
        seed=self.write('记录一次会议','团队','note','开会',kind='episode',state='plan')
        extra=self.write('约在北站换乘','团队','place','北站',kind='episode',state='plan')
        other=self.write('以前在南站换乘','团队','place','南站')
        query=parse_plan(dict(operation='lookup',entities=['团队'],requested_fields=['交通'],
                              filters={'state':'plan'},budget={'followups':2}))
        query['_reformulation']='换乘安排'
        def search(q,**options):
            self.assertNotIn(other,options['allowed_ids'])
            mid=seed if q=='怎么过去' else extra
            return [dict(id=mid,score=.7)],dict(selection='adaptive')
        class Review:
            def review(self,p,outcome):
                evidence=[r['id'] for r in outcome['fact_evidence']]
                if extra not in evidence:
                    assert evidence==[seed]
                    return dict(action='rephrase')
                assert evidence==[seed,extra]
                return dict(action='verify',supports={'交通':[extra]})
        with patch.object(self.index,'search',side_effect=search) as searcher:
            rows,stats,_=run(self.s,self.index,Review(),query,'怎么过去',False,(),{},None,None)
        self.assertEqual(searcher.call_count,2)
        self.assertEqual({r['id'] for r in rows},{seed,extra})
        self.assertEqual(stats['steps'][1]['phase'],'检索计划改写词补查')

    def test_commitment_scopes_person_and_state_before_paging(self):
        def write(title,actor,relation,value,day,**kwargs):
            return self.write(title,actor,relation,value,kind='episode',state='plan',
                event_start=day,event_end=day,**kwargs)
        a=write('我已确认参观','用户','commitment','accepted','2099-03-05')
        write('我还没答应聚餐','用户','commitment','pending','2099-03-03')
        write('我谢绝了演讲邀请','用户','commitment','declined','2099-03-03')
        other=write('周老师答应主持','周老师','commitment','accepted','2099-03-04')
        legacy=write('我已答应交报告','用户','已答应提交','报告','2099-03-02')
        loose=write('有空的话我愿意出席','用户','commitment','accepted','2099-03-03',qualifiers={'condition':'有空'})
        class Checker:
            def check_commitments(self,actor,value,records):
                self.seen=[r['id'] for r in records]
                return {other:'unknown',legacy:'match'}
        checker=Checker()
        p=parse_plan(dict(operation='list',filters=dict(state='plan',subject='用户',relation='commitment',object='accepted'),
                     time_constraints=[dict(role='event',start='2099-03-01',end='2099-03-06')],
                     budget=dict(followups=1,page_size=1)))
        rows,stats,receipt=run(self.s,self.index,checker,p,'已确认的安排',False,(),{},None,None)
        self.assertEqual(set(checker.seen),{other,legacy})
        self.assertEqual([r['id'] for r in rows],[legacy])
        self.assertEqual(receipt['coverage'],'partial')
        self.assertEqual(receipt['next_cursor'],1)
        rows,r=execute(self.s,self.index,p,'已确认的安排',False,(),{},None,None)
        self.assertEqual([row['id'] for row in rows],[a])
        self.assertNotIn(loose,r['commitment_candidates'])

    def test_wider_candidate_requires_review_and_keeps_joint_evidence(self):
        from v3.src.backend.evidence import arrange
        from v3.src.backend.retrieval import tokenize
        self.assertIn('delivery',tokenize('Deliveries'))
        a=self.write('修理在新址进行','送修','地点','新址',kind='episode')
        # A different session has the key to the reference; it is not adjacent.
        raw='新址是东楼'
        b=self.s.commit('另一场对话',raw,[dict(action='ADD',text=raw,quote=raw,kind='episode',
            facts=[dict(subject='新址',relation='名称',object='东楼',quote=raw)])])[0][0]['id']
        p=parse_plan(dict(operation='lookup',requested_fields=['交接地点'],budget={'followups':2}))
        def search(q,**opts):
            return [dict(id=a,score=.8)],dict(selection='adaptive',
                distribution=[dict(id=a,strength=.8),dict(id=b,strength=.4)])
        class Review:
            def review(self,plan,feedback):
                if 'additional_candidates' not in feedback:
                    assert [r['id'] for r in feedback['fact_evidence']]==[a]
                    return dict(action='expand',field='交接地点')
                assert b in feedback['additional_candidates']
                return dict(action='verify',supports={'交接地点':[a,b]},evidence_groups=[[a,b]])
        with patch.object(self.index,'search',side_effect=search):
            rows,stats,report=run(self.s,self.index,Review(),p,'在哪交接',False,(),{},None,None)
        packets={r['id']:(dict(id=r['id']),dict(label=f"M{r['id']}",summary=r['text'])) for r in rows}
        evidence,_=arrange(packets,{'root':[a,b]},{'root':p},stats['steps'],len)
        self.assertEqual({item['id'] for item,_ in evidence},{a,b})
        self.assertEqual({r['id'] for r in rows},{a,b})

    def test_legacy_review_cannot_attribute_another_persons_commitment_to_user(self):
        from v3.src.backend.models import Client
        client=Client({})
        records=[dict(id=5,facts=[dict(subject='同学',relation='答应主持',object='讨论会')])]
        with patch.object(client,'call',return_value=(json.dumps(dict(rows=[dict(id=5,verdict='match',fact=0)])),{})):
            self.assertEqual(client.check_commitments('用户','accepted',records),{5:'unknown'})

    def test_list_credits_the_date_bounds_actually_in_the_packet(self):
        from v3.src.backend.evidence import arrange
        plan=parse_plan(dict(operation='list',requested_fields=['event_start','event_end','end_time']))
        packet=dict(label='M1',summary='设备验收',event_start='2099-02-18',event_end='2099-02-18')
        evidence,decisions=arrange({1:({'id':1},packet)},{'q':[1]},{'q':plan},[],len)
        self.assertEqual([item['id'] for item,_ in evidence],[1])
        self.assertEqual(decisions[0]['supports_fields']['q'],['event_end','event_start'])

    def test_all_zero_retains_only_weak_fallback(self):
        for i in range(12):
            self.write(f'Atlas {i}', 'Atlas','item',str(i))
        with patch.dict('os.environ',{'MEMORY_SCORE_LOW':'0.01','MEMORY_SCORE_HIGH':'0.03'}):
            strong=self.index.search('Atlas',hybrid=False)[1]
            weak=self.index.search('nooverlap',hybrid=False)[1]
        self.assertGreater(strong['raw_peak'],weak['raw_peak'])
        self.assertEqual((weak['cut_reason'],weak['retained']),('all_zero',3))
        self.assertEqual(len(weak['fallback_ids']),3)
        self.assertGreater(strong['retained'],weak['retained'])

    def test_filter_before_cut_and_cache_independence(self):
        for i in range(8):
            self.write(f'项目 设备 {i}','库房','库存',str(i))
        target=self.write('项目 指定设备','库房','交付','签收')
        plan=parse_plan(dict(operation='lookup',filters={'subject':'库房','relation':'交付'}))
        for previous in ((),(1,2)):
            rows,_=execute(self.s,self.index,plan,'项目 设备',False,previous,{})
            self.assertEqual([r['id'] for r in rows],[target])
        rows,stats=self.index.search('项目 指定设备',hybrid=False)
        repeated,_=self.index.search('项目 指定设备',hybrid=False,previous=[r['id'] for r in reversed(rows)])
        self.assertEqual([r['id'] for r in repeated],[r['id'] for r in rows])
        self.assertEqual(stats['k_fetch'],len(rows))

    def test_full_packets_keep_shared_revision_once(self):
        from v3.src.backend.evidence import arrange
        packets={i:({'id':i},{'label':f'M{i}','facts':[dict(subject='样件',relation=field,object='甲')],
                                'summary':'冗长背景'*100}) for i,field in ((1,'owner'),(2,'deadline'))}
        plans={k:parse_plan(dict(operation='lookup',requested_fields=fields))
               for k,fields in [('a',['owner','deadline']),('b',['owner'])]}
        groups={'a':[1,2],'b':[1]}
        steps=[dict(intent_id=k,outcome=dict(hits=ids,matched_facts={i:[] for i in ids})) for k,ids in groups.items()]
        evidence,log=arrange(packets,groups,plans,steps,len)
        self.assertEqual(len(evidence),2)
        self.assertEqual(log[0]['supports_fields'],{'a':['owner'],'b':['owner']})
        self.assertEqual([json.loads(block) for _,block in evidence],[p for _,p in packets.values()])
        self.assertTrue(all(d['in_context'] for d in log))

    def test_current_scores_order_all_selected_packets(self):
        from v3.src.backend.evidence import arrange
        packets={i:({'id':i},{'label':f'M{i}','summary':'甲'}) for i in range(1,5)}
        scores=[{'id':i,'strength':v} for i,v in ((3,.9),(4,.8),(1,.4),(2,.3))]
        for ids in ([1,2,3,4],[4,3,2,1]):
            step=dict(intent_id='q',outcome=dict(hits=ids,scoring={'distribution':scores}))
            picked,_=arrange({i:packets[i] for i in ids},{'q':ids},{'q':parse_plan({'operation':'lookup'})},
                             [step],len)
            self.assertEqual([item['id'] for item,_ in picked],[3,4,1,2])

    def test_bubble_provenance_and_citations(self):
        i=self.write('仅工作时使用中文','我','language','中文')
        user=self.s.history('s')[-1]['id']
        aid=self.s.add_answer('s','记下了 [M1]',[i],[i],user)
        for mid in (aid,user):
            self.assertEqual(reps.bubble_record(self.s.db,{'id':mid}),{'written':[i],'cited':[i]})
        self.assertEqual(reps.citation_ids('[M1] [M2]',[dict(id=i,memory_id=i,version=1)]),[i])
        self.s.forget(i)
        self.assertFalse(reps.source(self.s.db,i))

    def test_review_gets_facts_then_only_requested_span(self):
        self.write('Atlas 的负责人还没记录','Atlas','status','待补充')
        plan=parse_plan(dict(operation='lookup',entities=['Atlas'],requested_fields=['owner'],budget={'followups':2}))
        feedbacks=[]
        class Manager:
            def review(self,plan,outcome):
                feedbacks.append(outcome)
                if len(feedbacks)==1:
                    return dict(action='raw',ids=[1],field='owner')
                return dict(action='full',ids=[1],field='owner')
        with patch.object(reps,'source',side_effect=AssertionError('review must not access full messages')):
            _,stats,_=run(self.s,self.index,Manager(),plan,'Atlas 负责人',False,(),{},None,None)
        self.assertNotIn('quote',json.dumps(feedbacks[0],ensure_ascii=False))
        self.assertEqual(feedbacks[1]['checked_excerpts'][0]['quotes'],['Atlas 的负责人还没记录'])
        self.assertEqual(stats['full_ids'],[1])

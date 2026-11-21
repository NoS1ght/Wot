import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from v3.src.backend import representations as reps
from v3.src.backend.evidence import run
from v3.src.backend.query_plan import execute,parse_plan
from v3.src.backend.retrieval import Index
from v3.src.backend.store import Store

class EvidenceTests(unittest.TestCase):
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

    def test_calibrated_budget_and_exact_override(self):
        for i in range(12):
            self.write(f'Atlas 计划第{i}项','Atlas','item',str(i))
        with patch.dict('os.environ',{'MEMORY_SCORE_LOW':'0.99','MEMORY_SCORE_HIGH':'1'}):
            low,stats=self.index.search('Atlas',hybrid=False)
            self.assertEqual(len(low),3)
            rows,r=self.query('lookup',entities=['Atlas'],requested_fields=['item'])
            self.assertEqual(len(r['exact_ids']),12)
        with patch.dict('os.environ',{'MEMORY_SCORE_LOW':'0','MEMORY_SCORE_HIGH':'0.01'}):
            high,stats=self.index.search('Atlas',hybrid=False)
            self.assertEqual(len(high),12)
            self.assertIsNone(stats['distribution'][0]['cosine'])

    def test_nearby_turn_can_fill_field_only_inside_filtered_scope(self):
        seed=self.write('控制器需要检查外壳','控制器','note','外壳',kind='episode',state='plan')
        allowed=self.write('下一步用铝制面板','外壳','材质','铝',kind='episode',state='plan')
        excluded=self.write('上次用木制板','外壳','材质','木')
        query=parse_plan(dict(operation='lookup',view={'mode':'current'},entities=['控制器'],
            filters={'state':'plan'},requested_fields=['材料'],budget={'followups':1}))
        seen=[]
        class Reviewer:
            def review(self,plan,outcome):
                seen.extend(r['id'] for r in outcome['fact_evidence'])
                return dict(action='verify',supports={'材料':[allowed]})
        row=next(r for r in self.s.memories() if r['id']==seed)
        with patch.object(self.index,'search',return_value=([dict(row,score=1)],{'selection':'adaptive'})):
            rows,stats,_=run(self.s,self.index,Reviewer(),query,'外壳的要求',False,(),{},None,None)
        self.assertIn(allowed,seen)
        self.assertNotIn(excluded,seen)
        self.assertIn(allowed,[r['id'] for r in rows])
        self.assertEqual(stats['steps'][-1]['outcome']['supports_fields'],{'材料':[allowed]})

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
        # More strongly scoring events must not take a direct fact's place when space is tight.
        packets={r['id']:({'id':r['id']},{'label':f"M{r['id']}"}) for r in rows}
        size=max(len(json.dumps(p,separators=(',',':')))+1 for _,p in packets.values())
        evidence,_=arrange(packets,{'q':outcome['hits']},{'q':plan},{'q':outcome},
                          [dict(intent_id='q',outcome=outcome)],size*2,len)
        self.assertEqual({item['id'] for item,_ in evidence},set(direct))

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

    def test_budget_same_config_different_signal(self):
        for i in range(12):
            self.write(f'Atlas {i}', 'Atlas','item',str(i))
        with patch.dict('os.environ',{'MEMORY_SCORE_LOW':'0.01','MEMORY_SCORE_HIGH':'0.03'}):
            strong=self.index.search('Atlas',hybrid=False)[1]
            weak=self.index.search('nooverlap',hybrid=False)[1]
        self.assertGreater(strong['raw_peak'],weak['raw_peak'])
        self.assertGreater(strong['read_limit'],weak['read_limit'])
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

    def test_field_budget_compression_and_shared_revision(self):
        from v3.src.backend.evidence import arrange
        packets={i:({'id':i},{'label':f'M{i}','facts':[dict(subject='样件',relation=field,object='甲')],
                                'summary':'冗长背景'*100}) for i,field in ((1,'owner'),(2,'deadline'))}
        plans={k:parse_plan(dict(operation='lookup',requested_fields=fields))
               for k,fields in [('a',['owner','deadline']),('b',['owner'])]}
        groups={'a':[1,2],'b':[1]}
        reports={k:{'answer_status':'found'} for k in plans}
        steps=[dict(intent_id=k,outcome=dict(hits=ids,matched_facts={i:[] for i in ids})) for k,ids in groups.items()]
        evidence,log=arrange(packets,groups,plans,reports,steps,180,len)
        self.assertEqual(len(evidence),2)
        self.assertEqual(log[0]['supports_fields'],{'a':['owner'],'b':['owner']})
        self.assertTrue(all('summary' not in json.loads(block) for _,block in evidence))
        reports['a']['answer_status']='conflict'
        evidence,log=arrange(packets,groups,plans,reports,steps,90,len)
        self.assertEqual(evidence,[])
        self.assertTrue(all(d['exit_reason']=='evidence_budget' for d in log))

    def test_current_scores_take_both_places(self):
        from v3.src.backend.evidence import arrange
        packets={i:({'id':i},{'label':f'M{i}','summary':'甲'}) for i in range(1,5)}
        size=len(json.dumps(packets[1][1],ensure_ascii=False,separators=(',',':')))+1
        scores=[{'id':i,'strength':v} for i,v in ((3,.9),(4,.8),(1,.4),(2,.3))]
        for ids in ([1,2,3,4],[4,3,2,1]):
            step=dict(intent_id='q',outcome=dict(hits=ids,scoring={'distribution':scores}))
            picked,_=arrange({i:packets[i] for i in ids},{'q':ids},{'q':parse_plan({'operation':'lookup'})},
                             {'q':{'answer_status':'found'}},[step],size*2,len)
            self.assertEqual([item['id'] for item,_ in picked],[3,4])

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

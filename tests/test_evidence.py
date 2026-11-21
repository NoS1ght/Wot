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

    def test_page_ambiguity_unknown_operation(self):
        for x in ('甲','乙'):
            self.write(x+'需签字',x,'requires','签字')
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

    def test_budget_same_config_different_signal(self):
        for i in range(12):
            self.write(f'Atlas {i}', 'Atlas','item',str(i))
        with patch.dict('os.environ',{'MEMORY_SCORE_LOW':'0.01','MEMORY_SCORE_HIGH':'0.03'}):
            strong=self.index.search('Atlas',hybrid=False)[1]
            weak=self.index.search('nooverlap',hybrid=False)[1]
        self.assertGreater(strong['raw_peak'],weak['raw_peak'])
        self.assertGreater(strong['read_limit'],weak['read_limit'])
        self.assertGreater(strong['retained'],weak['retained'])

    def test_bubble_provenance_and_citations(self):
        i=self.write('仅工作时使用中文','我','language','中文')
        user=self.s.history('s')[-1]['id']
        aid=self.s.add_answer('s','记下了 [M1]',[i],[i],user)
        for mid in (aid,user):
            self.assertEqual(reps.bubble_record(self.s.db,{'id':mid}),{'written':[i],'cited':[i]})
        self.assertEqual(reps.citation_ids('[M1] [M2]',[dict(id=i,memory_id=i,version=1)]),[i])
        self.s.forget(i)
        self.assertFalse(reps.source(self.s.db,i))

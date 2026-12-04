"""运行 python -m unittest v3.tests.test_memory -v，不调用外部 API。"""
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from v3.src.backend.engine import Engine
from v3.src.backend.models import Client, clock
from v3.src.backend.retrieval import Index, ORIGINAL_BGE, QWEN_MODEL, QWEN_QUERY_PREFIX, ordered
from v3.src.backend.store import Store, digest


def fact(text, kind='semantic', **extra):
    return dict(action='ADD',kind=kind,text=text,quote=text,**extra)


class FakeEncoder:
    def encode(self,texts,**kwargs):
        vectors = []
        for text in texts:
            v = np.zeros(32,dtype=np.float32)
            for char in text:
                v[ord(char)%32] += 1
            vectors.append(v/max(np.linalg.norm(v),1))
        return np.asarray(vectors)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name)/'test.db')

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_separate_types_and_cross_session_sources(self):
        raw = '我点了拿铁。我平时喜欢无糖美式。'
        self.store.commit('a',raw,[fact('我点了拿铁','episode'),fact('我平时喜欢无糖美式')])
        rows = self.store.memories()
        self.assertEqual({r['kind'] for r in rows},{'episode','semantic'})
        self.assertEqual(self.store.history('b'),[])
        index = Index(self.store)
        selected,_ = index.search('拿铁',hybrid=False)
        self.assertEqual(selected[0]['kind'],'episode')
        self.assertEqual(self.store.evidence(selected[0]['id'])[0]['text'],raw)

    def test_atomic_validation(self):
        with self.assertRaises(ValueError):
            self.store.commit('a','事实',[fact('事实'),{'action':'DELETE','target_id':999}])
        self.assertEqual(self.store.raw(),[])
        self.assertEqual(self.store.memories(),[])
        with self.assertRaises(ValueError):
            self.store.commit('a','用户原话',[fact('模型编造的引文')])

    def test_month_and_plan_contract(self):
        t = clock(datetime(2026,11,30,18,tzinfo=timezone.utc))
        self.assertEqual(t['today'],'2026-12-01')
        self.assertEqual(t['下下个月']['end'],'2027-02-28')
        with self.assertRaises(ValueError):
            self.store.commit('a','下个月去成都',[fact('下个月去成都','episode',state='plan')])

    def test_source_group_forgetting_and_vectors(self):
        self.store.commit('a','咖啡事件。咖啡偏好',[fact('咖啡事件','episode'),fact('咖啡偏好'),fact('咖啡事件。咖啡偏好','episode')])
        self.store.commit('a','常住北京',[fact('常住北京')])
        idx = Index(self.store,embedder=FakeEncoder())
        idx.search('咖啡')
        self.store.add_answer('a','咖啡事件')
        self.store.forget(1)
        self.assertEqual([r['text'] for r in self.store.memories()],['咖啡偏好','常住北京'])
        self.assertEqual(self.store.evidence(1),[])
        self.assertNotIn('咖啡',json.dumps(self.store.history('a'),ensure_ascii=False))
        result,_ = idx.search('咖啡')
        self.assertTrue(all(r['id'] in (2,4) for r in result))
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM embeddings').fetchone()[0],2)
        self.assertEqual(self.store.evidence(2)[0]['text'],'咖啡偏好')

    def test_duplicate_sources_and_update_versions(self):
        self.store.commit('a','常住北京',[fact('常住北京',slot='user.residence')])
        self.store.commit('b','常住北京',[fact('常住北京',slot='user.residence')])
        self.assertEqual(len(self.store.memories()),1)
        self.assertEqual(len(self.store.evidence(1)),2)
        op = fact('常住上海',slot='user.residence')
        op.update(action='UPDATE',target_id=1)
        self.store.commit('b','常住上海',[op])
        row = self.store.memories()[0]
        self.assertEqual(row['supersedes'],1)
        self.assertEqual(self.store.evidence(row['id'])[0]['quote'],'常住上海')
        self.assertEqual(self.store.evidence(1),[])

    def test_history_only_forget_and_compound_rule(self):
        self.store.commit('a','尚未抽取的成都计划',[])
        self.store.commit('a','默认在家',[{'action':'CLEAR_CONTEXT'},fact('默认在家')])
        self.assertEqual(self.store.history('a'),[])
        self.assertEqual(self.store.memories()[0]['text'],'默认在家')
        self.assertEqual(self.store.evidence(1)[0]['quote'],'默认在家')

    def test_expiry_and_time_filter(self):
        expiry=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()
        self.store.commit('a','出行计划',[fact('出行计划','episode',state='plan',event_start='2027-01-01',event_end='2027-01-31',expires_at=expiry)])
        idx=Index(self.store)
        self.assertEqual(idx.search('出行',hybrid=False,start='2027-02-01')[0],[])
        future=(datetime.now(timezone.utc)+timedelta(days=2)).isoformat()
        with patch('v3.src.backend.store.now',return_value=future):
            self.assertEqual(self.store.expire(),[1])
        self.assertEqual(self.store.memories(),[])

    def test_incremental_index_and_restart(self):
        for text in ['常住北京','喜欢美式']:
            self.store.commit('a',text,[fact(text)])
        idx=Index(self.store,embedder=FakeEncoder())
        _,first=idx.search('北京')
        _,second=idx.search('美式')
        self.assertEqual(first['document_encodes'],2)
        self.assertEqual(second['document_encodes'],0)
        self.assertEqual(second['bm25_rebuilds'],0)
        restarted=Index(self.store,embedder=FakeEncoder())
        self.assertEqual(restarted.search('北京')[1]['document_encodes'],0)
        self.store.commit('a','去成都',[fact('去成都','episode')])
        self.assertEqual(idx.search('成都')[1]['document_encodes'],1)

    def test_adaptive_vector_drop_and_empty_result(self):
        # Controlled cosine similarities isolate the cutoff from the encoder model.
        class Encoder:
            def encode(self,texts,**kwargs):
                vectors=[]
                for text in texts:
                    if text.startswith('为这个句子'):
                        score=1
                    else:
                        score=float(text)
                    vectors.append([score,(1-score**2)**0.5])
                return vectors
        for n in (91,90,89,88,87,86,85,60,59):
            value=str(n/100)
            self.store.commit('a',value,[fact(value)])
        index=Index(self.store,model=ORIGINAL_BGE,embedder=Encoder())
        rows,stats=index.search('xyz')
        self.assertEqual(len(rows),7)
        self.assertEqual(stats['cut_reason'],'score_drop')
        fallback,stats=index.search('xyz',hybrid=False)
        self.assertEqual(len(fallback),3)
        self.assertEqual(stats['cut_reason'],'all_zero')
        self.assertEqual(stats['fallback_ids'],[r['id'] for r in fallback])
        self.assertEqual(len(index.search('xyz',top_k=2)[0]),2)

    def test_qwen_cosine_and_original_hybrid_use_separate_cached_vectors(self):
        class Encoder:
            def __init__(self):
                self.texts = []
            def encode(self, texts, **kwargs):
                self.texts.extend(texts)
                values = {'查询词': 0.3, '直接证据': 0.9, '间接证据': 0.8}
                return [[score, (1 - score ** 2) ** 0.5] for score in
                        (values.get(text, 1.0) for text in texts)]

        for text in ('查询词', '直接证据', '间接证据'):
            self.store.commit('s', text, [fact(text)])
        qwen_encoder, bge_encoder = Encoder(), Encoder()
        qwen = Index(self.store, embedder=qwen_encoder)
        bge = Index(self.store, ORIGINAL_BGE, embedder=bge_encoder)
        rows, metrics = qwen.search('查询词')
        self.assertEqual([r['text'] for r in rows], ['直接证据', '间接证据', '查询词'])
        self.assertEqual(qwen_encoder.texts[-1], QWEN_QUERY_PREFIX + '查询词')
        self.assertEqual(metrics['scoring_profile'], 'dense-cosine')
        self.assertTrue(all(r['bm25'] is None and r['strength'] == round(r['cosine'], 6)
                            for r in metrics['distribution']))
        fixed, boundary = qwen.search('查询词', top_k=1)
        self.assertEqual(fixed[0]['text'], '直接证据')
        self.assertAlmostEqual(boundary['last_cosine'], 0.9)
        old, _ = bge.search('查询词', top_k=1)
        self.assertEqual(old[0]['text'], '查询词')
        self.assertTrue(bge_encoder.texts[-1].startswith('为这个句子'))
        cached = dict(self.store.db.execute('SELECT model,count(*) FROM embeddings GROUP BY model'))
        self.assertEqual(cached, {QWEN_MODEL: 3, ORIGINAL_BGE: 3})
        again = Index(self.store, embedder=Encoder())
        self.assertEqual(again.search('查询词')[1]['document_encodes'], 0)
        lexical, _ = again.search('查询词', hybrid=False, top_k=1)
        self.assertEqual(lexical[0]['text'], '查询词')

    def test_distribution_relative_cutoff(self):
        from v3.src.backend.retrieval import cutoff
        self.assertEqual(cutoff([.09,.089,.088,.012]),(3,'score_drop'))
        self.assertEqual(cutoff([.70,.69,.68,.67,.66]),(5,'no_drop'))
        self.assertEqual(cutoff([0,0,0]),(0,'all_zero'))

    def test_qwen_curve_keeps_the_head_without_one_large_gap(self):
        from v3.src.backend.retrieval import curve_cutoff
        values=[.86,.81,.76,.71,.66,.65,.64,.63,.62,.61,.60]
        self.assertEqual(curve_cutoff(values),(4,'score_knee'))
        self.assertEqual(curve_cutoff([.7]*12),(12,'no_drop'))
        self.assertEqual(curve_cutoff([0]*8),(0,'all_zero'))
        self.assertEqual(curve_cutoff([.7]*14+[.1]),(14,'score_step'))
        self.assertEqual(curve_cutoff(np.linspace(.8,.1,40)),(40,'no_drop'))

        class Scored:
            def encode(self,texts,**kwargs):
                return np.array([[1.,0.] if t.startswith(QWEN_QUERY_PREFIX) else
                    [values[int(t.split()[0])],np.sqrt(1-values[int(t.split()[0])]**2)] for t in texts],dtype=np.float32)
        for n in range(len(values)):
            self.store.commit('test',str(n),[fact(str(n))])
        idx=Index(self.store,QWEN_MODEL,Scored())
        with patch.dict('os.environ',{'WOT_QWEN_CUTOFF':'curve'}):
            rows,stats=idx.search('问题',hybrid=True)
            self.assertEqual([r['text'] for r in rows],['0','1','2','3'])
            self.assertEqual(stats['cut_reason'],'score_knee')
        with patch.dict('os.environ',{'WOT_QWEN_CUTOFF':'gap'}):
            self.assertEqual(len(idx.search('问题',hybrid=True)[0]),len(values))

    def test_ordering_preserves_set(self):
        rows=[{'id':3},{'id':1},{'id':4}]
        self.assertEqual([r['id'] for r in ordered(rows,[1,2,3])],[1,3,4])
        self.assertEqual({r['id'] for r in ordered(rows,[1,2,3])},{1,3,4})

    def test_engine_date_and_answer_failure_after_delete(self):
        client=Mock(spec=Client)
        client.decompose.return_value=([],{})
        client.plan.side_effect=[
            ([fact('我住在北京')],{}), ([],{}),
            ([fact('下个月我要去成都','episode')],{}),
            ([dict(action='DELETE',target_id=i) for i in (1,2)],{})
        ]
        client.reply.return_value=('已查询。',{})
        e=Engine(self.store,client,embedder=FakeEncoder())
        e.turn('a','我住在北京',hybrid=False)
        r=e.turn('b','我住在哪',hybrid=False)
        self.assertIn('北京',json.dumps(r['memories'],ensure_ascii=False))
        self.assertIn('当前时间',r['messages'][-1]['content'])
        self.assertNotIn('当前时间',r['messages'][0]['content'])
        with patch.object(e.client,'reply',side_effect=RuntimeError('simulated outage')) as reply:
            with self.assertRaisesRegex(RuntimeError,'已提交'):
                e.turn('a','下个月我要去成都',hybrid=False)
            self.assertTrue(any('成都' in m['text'] for m in self.store.memories()))
            reply.reset_mock()
            forgotten=e.turn('a','忘掉全部',hybrid=False)
            reply.assert_not_called()
            self.assertIn('已处理',forgotten['answer'])
        self.assertEqual(self.store.memories(),[])


if __name__=='__main__':
    unittest.main()

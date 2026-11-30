import math
import tempfile
import unittest
from pathlib import Path

from v3.src.backend.retrieval import Index, OBSERVATION_CACHE_SUFFIX, ORIGINAL_BGE, QWEN_MODEL, SOURCE_CACHE_SUFFIX, source_retrieval
from v3.src.backend.representations import persist
from v3.src.backend.store import Store


class ViewEncoder:
    def __init__(self, zero=False):
        self.inputs = []
        self.zero = zero

    def encode(self, texts, **kwargs):
        self.inputs.extend(texts)
        vectors = []
        for text in texts:
            if text.startswith(('Instruct:', '为这个句子')):
                score = 1.0
            elif self.zero:
                score = 0.0
            elif text=='red scarf x6':
                score = .995
            elif text=='blue bench x7':
                score = .01
            else:
                idx = next(i for i in range(1,10) if 'x'+str(i) in text)
                if text == f'Summary x{idx}':
                    score = .98 if idx==4 else .08-idx*.006
                elif text.startswith(('Person ', 'Negated: ')):
                    score = .99 if idx==5 else .09-idx*.006
                else:
                    score = (.98-idx*.01) if idx<=3 else .10-idx*.008
            vectors.append([score,math.sqrt(1-score**2)])
        return vectors


class SourceRetrievalTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.s=Store(Path(temp.name)/'source.db')
        self.addCleanup(self.s.close)
        for i in range(1,8):
            self.s.commit('s',f'unique private original x{i}',[self.operation(i)])

    @staticmethod
    def operation(i):
        quote=f'unique private original x{i}'
        fact=dict(subject='Person',relation='supports',object=f'x{i}',quote=quote)
        if i==5:
            fact.update(negated=True,condition='when working',scope='team',certainty='tentative',
                        time={'role':'event','start':'2026-11-20'})
        return dict(action='ADD',kind='semantic',text=f'Summary x{i}',quote=quote,facts=[fact],search_terms=['alias'])

    def test_source_union_adds_independent_summary_and_fact_hits_within_scope(self):
        encoder=ViewEncoder()
        index=Index(self.s,embedder=encoder)
        original,base=index.search('find evidence')
        self.assertEqual([r['id'] for r in original],[1,2,3])
        with source_retrieval(True):
            result,stats=index.search('find evidence')
            self.assertEqual({r['id'] for r in result},{1,2,3,4,5})
            self.assertEqual(stats['source_views']['original_retained'],base['retained'])
            self.assertEqual(stats['source_views']['added'],2)
            self.assertEqual(stats['source_views']['facts']['retained'],1)
            self.assertEqual(stats['scoring_profile'],'qwen-source-view-union-v2')
            fact_text=next(t for t in encoder.inputs if t.startswith('Negated:'))
            for word in ['Person supports x5', 'when working','team','tentative','event','2026-11-20']:
                self.assertIn(word,fact_text)
            self.assertFalse(any('private original' in t for t in encoder.inputs))
            filtered,_=index.search('find evidence',allowed_ids={1,2,3,4,6},preselected_ids={4})
            self.assertTrue({r['id'] for r in filtered}<={1,2,3,6})
            with source_retrieval(False):
                self.assertEqual(index.search('find evidence')[1]['scoring_profile'],'dense-cosine')
        self.assertEqual(index.search('find evidence')[1]['scoring_profile'],'dense-cosine')

    def test_no_signal_keeps_only_legacy_weak_fallback_and_fixed_paths_stay_compatible(self):
        encoder=ViewEncoder(zero=True)
        index=Index(self.s,embedder=encoder)
        with source_retrieval(True):
            regular=index.search('find evidence',top_k=2)[1]
            self.assertEqual((regular['retained'],regular['scoring_profile']),(2,'dense-cosine'))
            self.assertNotIn('source_views',index.search('find evidence',hybrid=False)[1])
            self.assertNotIn('source_views',Index(self.s,model=ORIGINAL_BGE,embedder=encoder).search('find evidence')[1])
            self.assertFalse(self.s.db.execute('SELECT 1 FROM embeddings WHERE model=?',(QWEN_MODEL+SOURCE_CACHE_SUFFIX,)).fetchone())
            rows,stats=index.search('find evidence')
            self.assertEqual(len(rows),3)
            self.assertEqual(set(stats['fallback_ids']),{r['id'] for r in rows})
            self.assertEqual(stats['source_views']['added'],0)

    def test_view_cache_survives_restart_and_retires_replaced_or_forgotten_versions(self):
        index=Index(self.s,embedder=ViewEncoder())
        with source_retrieval(True):
            index.search('evidence',allowed_ids={1,2,3})
            cache_model=QWEN_MODEL+SOURCE_CACHE_SUFFIX
            def cached():
                return {r[0] for r in self.s.db.execute('SELECT memory_id FROM embeddings WHERE model=?',(cache_model,))}
            self.assertEqual(cached(),{1,2,3})
            restarted=Index(self.s,embedder=ViewEncoder())
            self.assertEqual(restarted.search('evidence',allowed_ids={1,2,3})[1]['document_encodes'],0)
            op=self.operation(8) | {'action':'UPDATE','target_id':1}
            mid=self.s.commit('s',op['quote'],[op])[0][-1]['id']
            self.s.forget(2)
            rows,_=restarted.search('evidence',allowed_ids={1,2,3,mid})
            self.assertEqual({r['id'] for r in rows},{3,mid})
            self.assertEqual(cached(),{3,mid})

    def test_pending_summary_is_reused_until_a_valid_fact_changes_the_same_revision(self):
        raw='unique private original x8'
        op=dict(action='ADD',kind='semantic',text='Summary x8',quote=raw)
        mid=self.s.commit('s',raw,[op])[0][0]['id']
        index=Index(self.s,embedder=ViewEncoder())
        cache_model=QWEN_MODEL+SOURCE_CACHE_SUFFIX
        def cache():
            return self.s.db.execute('SELECT content_hash,length(vector) FROM embeddings WHERE memory_id=? AND model=?',
                                     (mid,cache_model)).fetchone()
        with source_retrieval(True):
            before=index.search('evidence',allowed_ids={mid})[1]
            self.assertEqual(before['source_views']['facts']['candidates'],0)
            old_hash,old_bytes=cache()
            source=self.s.evidence(mid)[0]
            with self.s.db:
                self.assertTrue(persist(self.s.db,mid,source['message_id'],raw,raw,self.operation(8)))
                self.s.bump()
            after=index.search('evidence',allowed_ids={mid})[1]
            self.assertEqual(after['source_views']['facts']['candidates'],1)
            new_hash,new_bytes=cache()
            self.assertNotEqual(old_hash,new_hash)
            self.assertEqual(new_bytes,2*old_bytes)

    def test_only_explicit_captions_in_permitted_revision_spans_survive_filter_and_revoke(self):
        excerpt = 'unique private original x6 [图片说明：red scarf x6]'
        full = excerpt+'; elsewhere [Image caption: unlinked photo x3]'
        self.s.commit('s', full, [self.operation(6) | dict(quote=excerpt)])
        other = 'unique private original x7 [Image description: blue bench x7]'
        self.s.commit('s', other, [self.operation(7) | dict(quote=other)])
        facts_before = self.s.db.execute('SELECT count(*) FROM memory_facts').fetchone()[0]
        encoder = ViewEncoder()
        index = Index(self.s,embedder=encoder)
        self.assertNotIn('source_views',index.search('evidence')[1])
        with source_retrieval(True):
            partial = index.search('evidence',allowed_ids={1,2,7})[1]
            self.assertEqual(partial['source_views']['observation']['candidates'],1)
            self.assertNotIn('red scarf x6',encoder.inputs)
            rows,stats = index.search('evidence')
            channel = stats['source_views']['observation']
            self.assertEqual((channel['candidates'],channel['retained']),(2,1))
            scores = {r['id']:r for r in stats['distribution']}
            self.assertEqual((scores[6]['observation_rank'],scores[7]['observation_rank']),(1,2))
            self.assertTrue(scores[6]['observation_selected'])
            self.assertFalse(scores[7]['observation_selected'])
            self.assertIn(6,[r['id'] for r in rows])
            self.assertIn('red scarf x6',encoder.inputs)
            self.assertFalse(any('unlinked photo' in text for text in encoder.inputs))
            self.assertEqual(self.s.db.execute('SELECT count(*) FROM memory_facts').fetchone()[0],facts_before)
            restarted = Index(self.s,embedder=ViewEncoder())
            self.assertEqual(restarted.search('evidence')[1]['document_encodes'],0)
            self.s.forget(6)
            after = restarted.search('evidence',allowed_ids={1,6,7})[1]
            self.assertEqual(after['source_views']['observation']['candidates'],1)
            self.assertNotIn(6,[r['id'] for r in after['distribution']])
            self.assertFalse(self.s.db.execute('SELECT 1 FROM embeddings WHERE memory_id=6 AND model=?',
                                               (QWEN_MODEL + OBSERVATION_CACHE_SUFFIX,)).fetchone())

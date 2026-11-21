"""增量文档编码、按版本复用 BM25、RRF 和稳定排序。"""
import hashlib
import os
import re
from .representations import representation
import time
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Plus


def tokenize(text):
    words = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', text.lower())
    return words + [a+b for a,b in zip(words,words[1:]) if re.fullmatch(r'[\u4e00-\u9fff]{2}',a+b)] or ['<empty>']


@lru_cache(maxsize=2)
def encoder(model):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model, device='cpu')


def cutoff(values, gap_fraction=0.25, typical_multiple=2):
    """Return the natural prefix and the reason before applying the minimum of three."""
    if not values or values[0] <= 0:
        return 0,'all_zero'
    gaps = np.maximum(0,-np.diff(values))
    if gaps.size:
        largest = int(np.argmax(gaps))
        others = np.delete(gaps,largest)
        typical = float(np.median(others)) if others.size else 0
        if gaps[largest] >= gap_fraction*values[0] and gaps[largest] > typical_multiple*typical:
            return largest+1,'score_drop'
    return len(values),'no_drop'


class Index:
    def __init__(self, store, model='BAAI/bge-small-zh-v1.5', embedder=None):
        self.store, self.model, self.embedder = store, model, embedder
        self.revision = -1
        self.rows, self.corpus = [], []
        self.bm25 = None
        self.matrix = None
        self.counts = {'document_encodes':0,'query_encodes':0,'bm25_rebuilds':0}

    def _encode(self, texts):
        return np.asarray((self.embedder or encoder(self.model)).encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    def sync(self, hybrid=True):
        self.store.expire()
        revision = self.store.revision()
        if revision != self.revision:
            self.rows = self.store.memories()
            for row in self.rows:
                rep=representation(self.store.db,row['id'],quotes=False)
                parts=[row['text'],*rep['search_terms']]
                parts.extend(' '.join(str(f[k]) for k in ('subject','relation','object','condition','scope') if f.get(k)) for f in rep['facts'])
                row['index_text']=' '.join(parts)
                if len(parts)>1:
                    row['content_hash']=hashlib.sha256(row['index_text'].encode()).hexdigest()
            self.corpus = [tokenize(r['index_text']) for r in self.rows]
            self.bm25 = BM25Plus(self.corpus) if self.rows else None
            self.counts['bm25_rebuilds'] += 1
            self.revision = revision
            self.matrix = None
        if not hybrid or not self.rows or self.matrix is not None:
            return
        persisted = {r['memory_id']:r for r in self.store.db.execute('SELECT * FROM embeddings WHERE model=?',(self.model,))}
        missing = [r for r in self.rows if r['id'] not in persisted or persisted[r['id']]['content_hash'] != r['content_hash']]
        if missing:
            vectors = self._encode([r['index_text'] for r in missing])
            self.counts['document_encodes'] += len(missing)
            with self.store.db:
                for row, vector in zip(missing, vectors):
                    blob = vector.tobytes()
                    self.store.db.execute('INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?)',(row['id'],self.model,row['content_hash'],blob))
                    persisted[row['id']] = {'vector':blob}
        self.matrix = np.stack([np.frombuffer(persisted[r['id']]['vector'],dtype=np.float32) for r in self.rows])

    def search(self, query, top_k=None, hybrid=True, kind=None, start=None, end=None, previous=(), require_dated=False, allowed_ids=None, preselected_ids=()):
        began = time.perf_counter()
        before = self.counts.copy()
        with self.store.lock:
            self.sync(hybrid)
            eligible = []
            for i,r in enumerate(self.rows):
                if allowed_ids is not None and r['id'] not in allowed_ids:
                    continue
                if require_dated and not r['event_start']:
                    continue
                if kind and r['kind'] != kind:
                    continue
                # 时间筛选为事件有效范围；无事件日期的长期事实不过滤。
                if r['event_start']:
                    if start and r['event_end'] < str(start):
                        continue
                    if end and r['event_start'] > str(end):
                        continue
                eligible.append(i)
            if not eligible:
                return [], {'selection':'adaptive' if top_k is None else 'fixed_limit',
                            'candidates':0,'retained':0,'k_fetch':0,'exhausted':True,'stop_reason':'exhausted','cut_reason':'no_candidates',
                            'retrieval_ms':(time.perf_counter()-began)*1000, **{k:self.counts[k]-before[k] for k in before}}
            query_tokens = tokenize(query)
            lexical_scores = self.bm25.get_scores(query_tokens)
            lexical = sorted((i for i in eligible if set(query_tokens)&set(self.corpus[i])), key=lambda i:(-lexical_scores[i],self.rows[i]['id']))
            scores = {}
            for rank,i in enumerate(lexical,1):
                scores[i] = 1/(60+rank)
            if hybrid:
                q = self._encode(['为这个句子生成表示以用于检索相关文章：'+query])[0]
                self.counts['query_encodes'] += 1
                similarities = self.matrix @ q
                for rank,i in enumerate(sorted(eligible,key=lambda i:(-similarities[i],self.rows[i]['id'])),1):
                    scores[i] = scores.get(i,0)+1/(60+rank)
            metrics = {'candidates':len(scores),'selection':'fixed_limit','cut_reason':'limit'}
            if top_k is None:
                # BM25Plus gives every document a constant delta for known query terms.
                # Remove that baseline before comparing lexical evidence across documents.
                baseline = self.bm25.delta * sum(self.bm25.idf.get(t,0) for t in query_tokens)
                peak = max((lexical_scores[i]-baseline for i in lexical),default=0)
                strengths = {}
                for i in eligible:
                    lexical_strength = max(0,lexical_scores[i]-baseline)/peak if peak>0 else 0
                    if hybrid:
                        # Compare distances on actual signal values; RRF only carries ranks.
                        vector_strength = max(0,(float(similarities[i])-0.45)/0.55)
                        strengths[i] = max(vector_strength,0.7*lexical_strength+0.3*vector_strength)
                    else:
                        strengths[i] = lexical_strength
                score_order=sorted(eligible,key=lambda i:(-strengths[i],self.rows[i]['id']))
                # Direct overview facts are assembled separately. Find the gap
                # only among the remaining entity-linked candidates.
                by_strength=[i for i in score_order if self.rows[i]['id'] not in preselected_ids]
                natural,reason = cutoff([strengths[i] for i in by_strength],
                    float(os.getenv('MEMORY_GAP_FRACTION','0.25')),float(os.getenv('MEMORY_GAP_MULTIPLE','2')))
                raw_fusion={i:(max(0,lexical_scores[i]-baseline)/(1+max(0,lexical_scores[i]-baseline))+
                              (max(0,float(similarities[i])) if hybrid else 0))/(2 if hybrid else 1) for i in eligible}
                raw_peak=max((raw_fusion[i] for i in by_strength),default=0)
                read_limit=int(os.getenv('MEMORY_DEFAULT_READ','8'))
                low,high=os.getenv('MEMORY_SCORE_LOW'),os.getenv('MEMORY_SCORE_HIGH')
                if low is not None and high is not None and float(low)<float(high):
                    if raw_peak<=float(low):
                        read_limit=3
                    elif raw_peak>=float(high):
                        read_limit=int(os.getenv('MEMORY_HIGH_READ','24'))
                supplemental_order=by_strength
                if natural>read_limit:
                    # Spend surplus semantic capacity on distinct evidence.
                    seen=set()
                    diverse=[]
                    for i in by_strength[:natural]:
                        signature=self.rows[i]['index_text'].strip().casefold()
                        if signature not in seen:
                            diverse.append(i)
                            seen.add(signature)
                    diverse_set=set(diverse)
                    by_strength=diverse+[i for i in by_strength if i not in diverse_set]
                metrics.update(raw_peak=raw_peak,read_limit=read_limit,scoring_profile='bm25-saturation-cosine-v1')
                count = min(len(by_strength),max(3,min(read_limit,natural)))
                ranked = by_strength[:count]
                weak = set(by_strength[natural:count])
                metrics['boundary'] = {
                    'last': float(strengths[ranked[-1]]) if ranked else None,
                    'next': float(strengths[by_strength[count]]) if count < len(by_strength) else None,
                    'fallback_scores': [float(strengths[i]) for i in ranked if i in weak],
                    'diversified': by_strength != supplemental_order,
                }
                if not ranked:
                    metrics.pop('boundary')
                    reason='no_candidates'
                metrics.update(selection='adaptive',cut_reason=reason,candidates=len(by_strength),
                               natural_cut=natural,retained=count,k_fetch=count,eligible=len(by_strength),
                               exhausted=count==len(by_strength),stop_reason='exhausted' if count==len(by_strength) else ('read_limit' if natural>read_limit else reason),fallback_ids=[self.rows[i]['id'] for i in ranked if i in weak],
                               distribution=[{'id':self.rows[i]['id'],'strength':round(float(strengths[i]),6),
                                              'bm25':float(lexical_scores[i]),'cosine':float(similarities[i]) if hybrid else None,
                                              'raw_fusion':float(raw_fusion[i]),'rrf':round(scores.get(i,0),6)} for i in score_order])
            else:
                ordered_scores=sorted(scores,key=lambda i:(-scores[i],self.rows[i]['id']))
                ranked=ordered_scores[:top_k]
                metrics.update(retained=len(ranked),k_fetch=len(ranked),exhausted=len(ranked)==len(scores),
                               stop_reason='exhausted' if len(ranked)==len(scores) else 'fixed_limit')
                metrics['last_rrf']=scores[ranked[-1]] if ranked else None
                metrics['next_rrf']=scores[ordered_scores[len(ranked)]] if len(ranked)<len(ordered_scores) else None
            result = [{**self.rows[i],'score':round(scores.get(i,0),6)} for i in ranked]
        return result, {**metrics, 'retrieval_ms':round((time.perf_counter()-began)*1000,2), **{k:self.counts[k]-before[k] for k in before}}


def ordered(rows, previous, strategy='stable'):
    # Retrieval already establishes business order. A cache hint cannot reorder evidence.
    return list(rows)

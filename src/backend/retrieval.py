"""增量文档编码、按版本复用 BM25、RRF 和稳定排序。"""
import hashlib
import os
import re
from .representations import load_representations
import time
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Plus


QWEN_MODEL = 'Qwen/Qwen3-Embedding-0.6B'
ORIGINAL_BGE = 'BAAI/bge-small-zh-v1.5'
QWEN_QUERY_PREFIX = ('Instruct: Given a question about a conversation, retrieve passages '
                     'that provide evidence to answer it.\nQuery:')
BGE_QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：'


def lexical_forms(word):
    # Preserve literal names/codes. Add a common lexical key for regular plural
    # forms so BM25 can match inflections without altering entity identity.
    if len(word)>4 and word.isascii() and word.isalpha():
        if word.endswith('ies'):
            return (word,word[:-3]+'y')
        if word.endswith(('ches','shes','sses','xes','zes')):
            return (word,word[:-2])
        if word.endswith('s') and not word.endswith(('ss','us','is','ous','ics')):
            return (word,word[:-1])
    return (word,)


def tokenize(text):
    words = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', text.lower())
    tokens=[token for word in words for token in lexical_forms(word)]
    return tokens + [a+b for a,b in zip(words,words[1:]) if re.fullmatch(r'[\u4e00-\u9fff]{2}',a+b)] or ['<empty>']


@lru_cache(maxsize=2)
def encoder(model, weights=None):
    from sentence_transformers import SentenceTransformer, models
    if model == QWEN_MODEL:
        # A local snapshot may contain just the Transformer weights and tokenizer.
        # Set the official last-token pooling explicitly even for those snapshots.
        transformer = models.Transformer(weights or model)
        pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode='lasttoken')
        return SentenceTransformer(modules=[transformer, pooling])
    return SentenceTransformer(weights or model, device='cpu')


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
    def __init__(self, store, model=QWEN_MODEL, embedder=None):
        self.store, self.model, self.embedder = store, model, embedder
        self.weights = model
        if model == QWEN_MODEL and embedder is None:
            from .models import config
            self.weights = config().get('V3_QWEN_PATH') or model
        self.revision = -1
        self.rows, self.corpus = [], []
        self.bm25 = None
        self.matrix = None
        self.counts = {'document_encodes':0,'query_encodes':0,'bm25_rebuilds':0}

    def _encode(self, texts):
        embed = self.embedder or encoder(self.model, self.weights)
        return np.asarray(embed.encode(texts, batch_size=4 if self.model == QWEN_MODEL else 32,
                                      normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    def sync(self, hybrid=True):
        self.store.expire()
        revision = self.store.revision()
        if revision != self.revision:
            self.rows = self.store.memories()
            representations = load_representations(self.store.db, (row['id'] for row in self.rows), quotes=False)
            # Until extraction succeeds, the canonical source span is a local retrieval key.
            # Only the memory's own span is indexed, even when it shares a message with other facts.
            pending = [mid for mid, rep in representations.items()
                       if rep['status'] != 'ready' or not rep['search_terms']]
            source_keys = {}
            for start in range(0, len(pending), 500):
                chunk = pending[start:start + 500]
                params = ','.join('?' for _ in chunk)
                for mid, quote in self.store.db.execute(
                    f'SELECT memory_id,quote FROM sources WHERE memory_id IN ({params}) ORDER BY memory_id,message_id,quote',
                    chunk):
                    source_keys.setdefault(mid, []).append(quote)
            for row in self.rows:
                rep=representations[row['id']]
                parts=[row['text'],*rep['search_terms']]
                parts.extend(' '.join(str(f[k]) for k in ('subject','relation','object','condition','scope') if f.get(k)) for f in rep['facts'])
                for quote in source_keys.get(row['id'], ()):
                    if quote and quote not in parts:
                        parts.append(quote)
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

    def _lexical_scores(self, query, eligible, similarities, *, adaptive):
        tokens = tokenize(query)
        token_set = set(tokens)
        bm25 = self.bm25.get_scores(tokens)
        lexical = sorted((i for i in eligible if token_set.intersection(self.corpus[i])),
                         key=lambda i: (-bm25[i], self.rows[i]['id']))
        rrf = {i: 1 / (60 + rank) for rank, i in enumerate(lexical, 1)}
        if similarities is not None:
            vector_order = sorted(eligible, key=lambda i: (-similarities[i], self.rows[i]['id']))
            for rank, i in enumerate(vector_order, 1):
                rrf[i] = rrf.get(i, 0) + 1 / (60 + rank)
        strengths, raw, signals = {}, {}, {}
        if adaptive:
            # BM25Plus adds a constant even when a document has no matching terms.
            baseline = self.bm25.delta * sum(self.bm25.idf.get(t, 0) for t in tokens)
            peak = max((bm25[i] - baseline for i in lexical), default=0)
            for i in eligible:
                evidence = max(0, bm25[i] - baseline)
                lexical_strength = evidence / peak if peak > 0 else 0
                cosine = float(similarities[i]) if similarities is not None else None
                strengths[i] = lexical_strength
                raw[i] = float(evidence / (1 + evidence))
                if cosine is not None:
                    vector_strength = max(0, (cosine - 0.45) / 0.55)
                    strengths[i] = max(vector_strength, 0.7 * lexical_strength + 0.3 * vector_strength)
                    raw[i] = (raw[i] + max(0, cosine)) / 2
                signals[i] = dict(bm25=float(bm25[i]), cosine=cosine, raw_fusion=raw[i],
                                  rrf=round(rrf.get(i, 0), 6))
        return rrf, strengths, raw, signals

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
            dense_only = hybrid and self.model == QWEN_MODEL
            similarities = None
            if hybrid:
                prefix = QWEN_QUERY_PREFIX if dense_only else BGE_QUERY_PREFIX
                q = self._encode([prefix + query])[0]
                self.counts['query_encodes'] += 1
                similarities = self.matrix @ q

            # Both profiles share the eligibility, natural cutoff and weak fallback below.
            if dense_only:
                scores = {i: float(similarities[i]) for i in eligible}
                strengths = scores
                raw_scores = scores
                signals = {i: dict(cosine=s, bm25=None, raw_fusion=None, rrf=None)
                           for i, s in scores.items()} if top_k is None else {}
                profile = 'dense-cosine'
            else:
                scores, strengths, raw_scores, signals = self._lexical_scores(
                    query, eligible, similarities, adaptive=top_k is None)
                profile = 'bm25-saturation-cosine-v1' if hybrid else 'bm25'
            metrics = dict(candidates=len(scores), selection='fixed_limit', cut_reason='limit',
                           scoring_profile=profile, embedding_model=self.model if hybrid else None)
            if top_k is None:
                score_order=sorted(eligible,key=lambda i:(-strengths[i],self.rows[i]['id']))
                # Direct overview facts are assembled separately. Find the gap
                # only among the remaining entity-linked candidates.
                by_strength=[i for i in score_order if self.rows[i]['id'] not in preselected_ids]
                natural,reason = cutoff([strengths[i] for i in by_strength],
                    float(os.getenv('MEMORY_GAP_FRACTION','0.25')),float(os.getenv('MEMORY_GAP_MULTIPLE','2')))
                metrics['raw_peak'] = max((raw_scores[i] for i in by_strength), default=0)
                count = min(len(by_strength),max(3,natural))
                ranked = by_strength[:count]
                weak = set(by_strength[natural:count])
                metrics['boundary'] = {
                    'last': float(strengths[ranked[-1]]) if ranked else None,
                    'next': float(strengths[by_strength[count]]) if count < len(by_strength) else None,
                    'fallback_scores': [float(strengths[i]) for i in ranked if i in weak],
                    'diversified': False,
                }
                if not ranked:
                    metrics.pop('boundary')
                    reason='no_candidates'
                metrics.update(selection='adaptive',cut_reason=reason,candidates=len(by_strength),
                               natural_cut=natural,retained=count,k_fetch=count,eligible=len(by_strength),
                               exhausted=count==len(by_strength),stop_reason='exhausted' if count==len(by_strength) else reason,fallback_ids=[self.rows[i]['id'] for i in ranked if i in weak],
                               distribution=[{'id':self.rows[i]['id'],'strength':round(float(strengths[i]),6),
                                              **signals[i]} for i in score_order])
            else:
                ordered_scores=sorted(scores,key=lambda i:(-scores[i],self.rows[i]['id']))
                ranked=ordered_scores[:top_k]
                metrics.update(retained=len(ranked),k_fetch=len(ranked),exhausted=len(ranked)==len(scores),
                               stop_reason='exhausted' if len(ranked)==len(scores) else 'fixed_limit')
                metric = 'cosine' if dense_only else 'rrf'
                metrics['last_' + metric] = scores[ranked[-1]] if ranked else None
                metrics['next_' + metric] = scores[ordered_scores[len(ranked)]] if len(ranked)<len(ordered_scores) else None
            result = [{**self.rows[i],'score':round(scores.get(i,0),6)} for i in ranked]
        return result, {**metrics, 'retrieval_ms':round((time.perf_counter()-began)*1000,2), **{k:self.counts[k]-before[k] for k in before}}


def ordered(rows, previous, strategy='stable'):
    # Retrieval already establishes business order. A cache hint cannot reorder evidence.
    return list(rows)

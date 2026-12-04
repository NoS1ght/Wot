"""增量文档编码、按版本复用 BM25、RRF 和稳定排序。"""
import hashlib
import math
import json
import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from .representations import load_representations
from .source_screen import read_observations
import time
from functools import lru_cache, partial

import numpy as np
from rank_bm25 import BM25Plus


QWEN_MODEL = 'Qwen/Qwen3-Embedding-0.6B'
ORIGINAL_BGE = 'BAAI/bge-small-zh-v1.5'
QWEN_QUERY_PREFIX = ('Instruct: Given a question about a conversation, retrieve passages '
                     'that provide evidence to answer it.\nQuery:')
BGE_QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：'
_source_enabled = ContextVar('source_retrieval_enabled', default=False)
SOURCE_CACHE_SUFFIX = '::source-summary-facts-v1'
OBSERVATION_CACHE_SUFFIX = '::explicit-source-captions-v1'
_model_locks = {}
_model_registry = threading.Lock()


class _IndexMoved(RuntimeError):
    pass


@contextmanager
def source_retrieval(enabled):
    token = _source_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _source_enabled.reset(token)


def source_retrieval_enabled():
    return _source_enabled.get()


def _fact_text(fact):
    text = ' '.join(fact[field] for field in ('subject','relation','object'))
    if fact.get('negated'):
        text = 'Negated: ' + text
    parts = [text]
    for field in ('time','condition','scope','certainty'):
        value = fact.get(field)
        if value is not None and value!='':
            literal = value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,sort_keys=True)
            parts.append(f'{field}: {literal}')
    return '. '.join(parts)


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


def curve_cutoff(values):
    """Find where the initial cosine decline gives way to a long, flatter tail."""
    n = len(values)
    if not n or values[0] <= 0:
        return 0, 'all_zero'
    if n < 3 or np.isclose(values[0], values[-1], rtol=1e-6, atol=1e-7):
        return n, 'no_drop'

    scores = np.asarray(values, dtype=np.float64)
    # A few unusually low scores at the bottom should not set the slope of the chord.
    end = int(np.ceil(.75 * (n - 1)))
    if np.isclose(scores[0], scores[end], rtol=1e-6, atol=1e-7):
        end = n - 1
    decline = (scores[0] - scores[:end+1]) / (scores[0] - scores[end])
    bend = decline - np.arange(end+1) / end
    knee = int(np.argmax(bend))
    if bend[knee] > .05:
        # knee is the zero-based first item on the low side of the bend.
        return knee, 'score_knee'

    # The chord can miss a late step after a long high plateau. Keep the high side.
    gaps = -np.diff(scores)
    step = int(np.argmax(gaps))
    if gaps[step] > .5 * (scores[0] - scores[-1]):
        return step + 1, 'score_step'
    return n, 'no_drop'


def merge_query_scores(ids, lanes, cutoff_fn, minimum):
    """Cut each wording independently, then union real hits or take one joint weak prefix."""
    if minimum is not None and (not math.isfinite(minimum) or not -1 <= minimum <= 1):
        raise ValueError('语义最低余弦分须在 -1 到 1 之间')
    peaks = {}
    strong = set()
    details = []
    ranks = []
    for query, scores in lanes:
        order = sorted(ids, key=lambda mid: (-scores[mid], mid))
        ranks.append({mid:rank for rank,mid in enumerate(order,1)})
        values = [scores[mid] for mid in order]
        end, reason = cutoff_fn(values)
        kept = [mid for mid in order[:end] if minimum is None or scores[mid] >= minimum]
        if order and minimum is not None and values[0] < minimum:
            reason = 'below_minimum'
        strong.update(kept)
        details.append(dict(query=query, raw_peak=values[0] if values else None,
                            cut_reason=reason, natural_cut=end, effective_ids=kept,
                            retained_scores=[scores[i] for i in kept],
                            top3=[dict(id=i,score=scores[i]) for i in order[:3]]))
        for mid in order:
            peaks[mid] = max(peaks.get(mid, -float('inf')), scores[mid])
    ordered = sorted(peaks, key=lambda mid: (-peaks[mid], mid))
    ranked = [mid for mid in ordered if mid in strong] if strong else ordered[:3]
    for detail,rank,(_,scores) in zip(details,ranks,lanes):
        detail['union_scores']=[dict(id=i,rank=rank[i],score=scores[i]) for i in ranked]
    omitted = next((mid for mid in ordered if mid not in strong and mid not in ranked), None)
    report = dict(selection='adaptive',cut_reason='dual_union' if strong else 'weak_fallback' if ranked else 'no_candidates',
                  dual_lookup=True,minimum_score=minimum,lanes=details,raw_peak=peaks[ordered[0]] if ordered else 0,
                  candidates=len(ids),eligible=len(ids),effective_count=len(strong),natural_cut=len(strong),
                  retained=len(ranked),k_fetch=len(ranked),fallback_ids=[] if strong else ranked.copy(),
                  distribution=[dict(id=i,strength=peaks[i],query_scores=[scores[i] for _,scores in lanes]) for i in ordered],
                  exhausted=len(ranked)==len(ordered))
    report['stop_reason']=report['cut_reason']
    if ranked:
        report['boundary']=dict(last=peaks[ranked[-1]],next=peaks.get(omitted),
                                fallback_scores=[] if strong else [peaks[i] for i in ranked],diversified=False)
    return ranked, report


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
        self._source_vectors = {}
        self._state_lock = threading.RLock()
        self.counts = {'document_encodes':0,'query_encodes':0,'bm25_rebuilds':0}

    def _encode(self, texts):
        options=dict(batch_size=4 if self.model == QWEN_MODEL else 32,normalize_embeddings=True,show_progress_bar=False)
        if self.embedder is not None:
            return np.asarray(self.embedder.encode(texts,**options),dtype=np.float32)
        # The shared local encoder and its tokenizer mutate inference settings.
        # Only this model call is serialized; no SQLite or UI lock is involved.
        with _model_registry:
            lock=_model_locks.setdefault((self.model,self.weights),threading.Lock())
        with lock:
            return np.asarray(encoder(self.model,self.weights).encode(texts,**options),dtype=np.float32)

    @contextmanager
    def _cache_transaction(self):
        with self.store.lock,self.store.db:
            self.store.db.execute('BEGIN IMMEDIATE')
            if self.store.revision()!=self.revision:
                raise _IndexMoved()
            yield

    def _stable(self, work, *args):
        with self._state_lock:
            for _ in range(3):
                try:
                    result=work(*args)
                    self.store.expire()
                    if self.revision==self.store.revision():
                        return result
                except _IndexMoved:
                    pass
                self.revision=-1
            raise RuntimeError('检索期间记忆持续更新，请重试。')

    def sync(self, hybrid=True):
        return self._stable(self._sync,hybrid)

    def _sync(self, hybrid=True):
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
            self._source_vectors.clear()
        if not hybrid or not self.rows or self.matrix is not None:
            return
        persisted = {r['memory_id']:r for r in self.store.db.execute('SELECT * FROM embeddings WHERE model=?',(self.model,))}
        missing = [r for r in self.rows if r['id'] not in persisted or persisted[r['id']]['content_hash'] != r['content_hash']]
        if missing:
            vectors = self._encode([r['index_text'] for r in missing])
            self.counts['document_encodes'] += len(missing)
            with self._cache_transaction():
                for row, vector in zip(missing, vectors):
                    blob = vector.tobytes()
                    self.store.db.execute('INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?)',(row['id'],self.model,row['content_hash'],blob))
                    persisted[row['id']] = {'vector':blob}
        self.matrix = np.stack([np.frombuffer(persisted[r['id']]['vector'],dtype=np.float32) for r in self.rows])

    def _cached_source_blocks(self, suffix, docs):
        """Reuse vector blocks bound to the revision, representation kind and exact inputs."""
        cache_model = self.model + suffix
        dimension = self.matrix.shape[1]
        markers = ','.join('?' for _ in docs)
        cached = {r['memory_id']:r for r in self.store.db.execute(
            f'SELECT * FROM embeddings WHERE model=? AND memory_id IN ({markers})',[cache_model,*docs])}
        fresh, pending, stale, inputs = {}, [], [], []
        for mid, texts in docs.items():
            existing = cached.get(mid)
            if not texts:
                if existing:
                    stale.append((mid,cache_model))
                continue
            content_hash = hashlib.sha256(json.dumps(texts,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
            if (existing and existing['content_hash']==content_hash
                    and len(existing['vector'])==4*dimension*len(texts)):
                fresh[mid] = np.frombuffer(existing['vector'],dtype=np.float32).reshape(-1,dimension)
            else:
                pending.append((mid,content_hash,len(inputs),len(texts)))
                inputs.extend(texts)
        if inputs:
            vectors = self._encode(inputs)
            if vectors.shape!=(len(inputs),dimension) or not np.isfinite(vectors).all():
                raise ValueError('来源检索表示的向量形状或数值无效')
        if pending or stale:
            with self._cache_transaction():
                for mid,content_hash,start,length in pending:
                    block = vectors[start:start+length]
                    self.store.db.execute('INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?)',
                                          (mid,cache_model,content_hash,block.tobytes()))
                    fresh[mid] = block
                self.store.db.executemany('DELETE FROM embeddings WHERE memory_id=? AND model=?',stale)
            self.counts['document_encodes'] += len(inputs)
        return fresh

    def _load_source_vectors(self, indexes):
        missing = [self.rows[i] for i in indexes if self.rows[i]['id'] not in self._source_vectors]
        for offset in range(0,len(missing),500):
            chunk = missing[offset:offset+500]
            packets = {row['id']:(row,{}) for row in chunk}
            ids = list(packets)
            reps = load_representations(self.store.db,ids,quotes=False)
            texts = {row['id']:[row['text'], *dict.fromkeys(_fact_text(f) for f in reps[row['id']]['facts'])]
                     for row in chunk}
            # Only explicit annotations in this revision's permitted spans can add a signal.
            # Their text supplies no claim about the speaker's identity or ownership.
            captions = read_observations(self.store.db,packets,ids)
            facts = self._cached_source_blocks(SOURCE_CACHE_SUFFIX,texts)
            observations = self._cached_source_blocks(OBSERVATION_CACHE_SUFFIX,{mid:captions.get(mid,[]) for mid in ids})
            self._source_vectors.update((mid,(facts[mid],observations.get(mid))) for mid in ids)

    def _source_candidates(self, query_vector, pool, baseline, weak, strengths, signals, split_scores):
        self._load_source_vectors(pool)
        channels = {'summary':{},'facts':{},'observation':{}}
        for i in pool:
            facts, observations = self._source_vectors[self.rows[i]['id']]
            values = facts @ query_vector
            channels['summary'][i] = float(values[0])
            if len(values)>1:
                channels['facts'][i] = float(max(values[1:]))
            if observations is not None:
                channels['observation'][i] = float(max(observations @ query_vector))
        selected = set(baseline)
        report = {'original_retained':len(baseline)}
        original_weak = set(weak)
        for name, scores in channels.items():
            ordered = sorted(scores,key=lambda i:(-scores[i], self.rows[i]['id']))
            values = [scores[i] for i in ordered]
            cut,reason = split_scores(values)
            # A flat auxiliary channel conveys no preference among these revisions.
            # Positive signal is required for additions; the original weak fallback is preserved.
            if len(values)>1 and np.isclose(values[0],values[-1],rtol=1e-6,atol=1e-7):
                cut,reason = 0,'flat_signal'
            kept = {i for i in ordered[:cut] if scores[i]>0}
            selected.update(kept)
            weak.difference_update(kept)
            report[name] = {'candidates':len(values),'retained':len(kept),'cut_reason':reason}
            for rank,i in enumerate(ordered,1):
                score = scores[i]
                signals[i][name+'_cosine'] = score
                if name=='observation':
                    signals[i]['observation_rank'] = rank
                    signals[i]['observation_selected'] = i in kept
                if reason not in ('flat_signal','all_zero') and score>0:
                    strengths[i] = max(strengths[i],score)
        ranked = sorted(selected,key=lambda i:(-strengths[i],self.rows[i]['id']))
        report['added'] = len(ranked)-len(baseline)
        report['promoted_from_weak'] = len(original_weak-weak)
        return ranked,report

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
        return self._stable(self._search,query,top_k,hybrid,kind,start,end,previous,require_dated,allowed_ids,preselected_ids)

    def search_pair(self, original, rewrite, hybrid, allowed_ids, require_dated=False):
        return self._stable(self._search_pair,original,rewrite,hybrid,allowed_ids,require_dated)

    def _search_pair(self, original, rewrite, hybrid, allowed_ids, require_dated):
        started=time.perf_counter()
        before=self.counts.copy()
        with self._state_lock:
            self._sync(hybrid)
            positions=[i for i,r in enumerate(self.rows) if r['id'] in allowed_ids and (not require_dated or r['event_start'])]
            ids=[self.rows[i]['id'] for i in positions]
            queries=[original]
            if rewrite and ' '.join(rewrite.casefold().split())!=' '.join(original.casefold().split()):
                queries.append(rewrite)
            dense=hybrid and self.model==QWEN_MODEL
            cosine=None
            if positions and hybrid:
                prefix=QWEN_QUERY_PREFIX if dense else BGE_QUERY_PREFIX
                q=self._encode([prefix+s for s in queries])
                cosine=self.matrix @ q.T
                self.counts['query_encodes']+=len(queries)
            lanes=[]
            lexical_signals=[]
            for col,query in enumerate(queries):
                if not positions:
                    scores={}
                elif dense:
                    scores={mid:float(cosine[i,col]) for i,mid in zip(positions,ids)}
                else:
                    _,strength,_,signals=self._lexical_scores(query,positions,cosine[:,col] if hybrid else None,adaptive=True)
                    scores={mid:float(strength[i]) for i,mid in zip(positions,ids)}
                    lexical_signals.append({mid:signals[i] for i,mid in zip(positions,ids)})
                lanes.append((query,scores))
            policy=os.getenv('WOT_QWEN_CUTOFF','curve') if dense else 'gap'
            if policy not in ('curve','gap'):raise ValueError('未知截断规则')
            split=curve_cutoff if policy=='curve' else partial(cutoff,gap_fraction=float(os.getenv('MEMORY_GAP_FRACTION','.25')),
                                                              typical_multiple=float(os.getenv('MEMORY_GAP_MULTIPLE','2')))
            ranked,report=merge_query_scores(ids,lanes,split,float(os.getenv('WOT_QWEN_MIN_COSINE','0.40')) if dense else None)
            for entry in report['distribution']:
                if dense:entry['cosine']=entry['query_scores'][0]
                else:entry['lane_signals']=[signals[entry['id']] for signals in lexical_signals]
            report.update(scoring_profile='dense-cosine' if dense else 'bm25-saturation-cosine-v1' if hybrid else 'bm25',
                          cutoff_policy=policy,embedding_model=self.model if hybrid else None,
                          retrieval_ms=(time.perf_counter()-started)*1000,**{k:self.counts[k]-v for k,v in before.items()})
            rows={self.rows[i]['id']:self.rows[i] for i in positions}
            strengths={d['id']:d['strength'] for d in report['distribution']}
            return [dict(rows[i],score=strengths[i]) for i in ranked],report

    def _search(self, query, top_k, hybrid, kind, start, end, previous, require_dated, allowed_ids, preselected_ids):
        began = time.perf_counter()
        before = self.counts.copy()
        with self._state_lock:
            self._sync(hybrid)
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
                gap = float(os.getenv('MEMORY_GAP_FRACTION','0.25'))
                multiple = float(os.getenv('MEMORY_GAP_MULTIPLE','2'))
                policy=os.getenv('WOT_QWEN_CUTOFF','curve') if dense_only else 'gap'
                if policy not in ('curve','gap'):
                    raise ValueError('WOT_QWEN_CUTOFF 仅支持 curve 或 gap')
                gap_cutoff=partial(cutoff,gap_fraction=gap,typical_multiple=multiple)
                split_scores=curve_cutoff if policy=='curve' else gap_cutoff
                metrics['cutoff_policy']=policy
                natural,reason = split_scores([strengths[i] for i in by_strength])
                metrics['raw_peak'] = max((raw_scores[i] for i in by_strength), default=0)
                count = min(len(by_strength),max(3,natural))
                ranked = by_strength[:count]
                weak = set(by_strength[natural:count])
                next_score = strengths[by_strength[count]] if count < len(by_strength) else None
                if dense_only and _source_enabled.get() and by_strength:
                    # Auxiliary summary/fact/caption similarities have separate distributions.
                    ranked,views = self._source_candidates(q,by_strength,ranked,weak,strengths,signals,gap_cutoff)
                    views['original_cut_reason'] = reason
                    views['original_raw_peak'] = metrics['raw_peak']
                    metrics.update(scoring_profile='qwen-source-view-union-v2',source_views=views)
                    metrics['raw_peak'] = max(strengths[i] for i in by_strength)
                    score_order = sorted(eligible,key=lambda i:(-strengths[i],self.rows[i]['id']))
                    omitted = set(by_strength).difference(ranked)
                    next_score = max((strengths[i] for i in omitted),default=None)
                    count = len(ranked)
                    natural = count-len(weak)
                    reason = 'view_union' if views['added'] or views['promoted_from_weak'] else reason
                metrics['boundary'] = {
                    'last': float(strengths[ranked[-1]]) if ranked else None,
                    'next': float(next_score) if next_score is not None else None,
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

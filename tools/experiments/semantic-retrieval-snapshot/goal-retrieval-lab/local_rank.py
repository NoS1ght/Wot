"""Local Qwen retrieval lab. No chat model, network or gold input to ranking.

build: precompute and hash-check both frozen corpora.
rank: one original query with an optional independent rewrite.
rank-batch: question-only input [{"key":"...","corpus":"conv-50","question":"...","rewrite":"..."}].
dev: score only the ten fixed development questions from the earlier paired replay.
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
import numpy as np
import torch
from rank_bm25 import BM25Plus

ROOT = Path(os.environ.get("V3_PROJECT_ROOT", "D:/develop/Agentproject/study/知识表示"))
sys.path.insert(0, str(ROOT))
from v3.src.backend.retrieval import Index, QWEN_MODEL, QWEN_QUERY_PREFIX, encoder, tokenize
from v3.src.backend.store import Store
from v3.src.backend.representations import load_representations

LAB = Path(__file__).resolve().parent
CACHE = LAB / "qwen-index"
MODELDIR = Path(os.environ.get("V3_QWEN_PATH", "D:/LoCoMo-v3/models/Qwen--Qwen3-Embedding-0.6B"))
RUNS = Path(os.environ["LOCALAPPDATA"]) / "LoCoMo-v3/runs"
CORPORA = {"conv-30": RUNS/"20261121-133135/corpus.sqlite3",
           "conv-50": RUNS/"sample-3_jsyuc0/corpus.sqlite3"}
FIXED = Path("D:/LoCoMo-v3/runs/ten-qwen-original-042zi0ne/paired.json")
TEN = (12,157,110,1,13,23,103,31,62,8)
CHANNELS = ("concat","summary","context","facts","bm25","rrf","mean","original_turn")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",",":")), encoding="utf-8")
    tmp.replace(path)

def digest(x): return hashlib.sha256(x).hexdigest()

def init_model():
    torch.set_num_threads(2)
    return encoder(QWEN_MODEL, str(MODELDIR))

class Vectors:
    def __init__(self):
        CACHE.mkdir(exist_ok=True)
        self.model = None
        self.db = sqlite3.connect(CACHE/"texts.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors(h TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        self.tag = json.dumps([QWEN_MODEL, MODELDIR.name,
            (MODELDIR/"model.safetensors").stat().st_size,
            digest((MODELDIR/"config.json").read_bytes()),"fp32-last-token-l2-v1"],sort_keys=True)
    def encode(self,texts):
        texts = list(texts)
        hashes = [digest((self.tag+'\n'+s).encode()) for s in texts]
        cached = {}; missing={}
        for h,t in zip(hashes,texts):
            if h in cached or h in missing:continue
            row = self.db.execute("SELECT vector FROM vectors WHERE h=?",(h,)).fetchone()
            if row: cached[h] = np.frombuffer(row[0], dtype=np.float32)
            else: missing[h] = t
        miss=list(missing.items())
        if miss and self.model is None:self.model=init_model()
        for i in range(0,len(miss),96):
            group=miss[i:i+96]
            v=self.model.encode([s for _,s in group], normalize_embeddings=True, batch_size=12,
                                show_progress_bar=False,convert_to_numpy=True).astype(np.float32)
            assert v.shape==(len(group),1024) and np.isfinite(v).all()
            with self.db:
                self.db.executemany("INSERT OR IGNORE INTO vectors VALUES(?,?)",[(h,row.tobytes()) for (h,_),row in zip(group,v)])
            for (h,_),row in zip(group,v):cached[h]=row
            if i%480==0 and len(miss)>120:print("encoding",i+len(group),"/",len(miss),flush=True)
        return np.stack([cached[h] for h in hashes])
    def close(self):self.db.close()

def unpack_doc(row):
    note=row['text'].split(' | ',2)
    return tuple(note) if len(note)==3 else ('','Unknown',row['text'])

def natural_fact(f,speaker):
    head=f"Speaker: {speaker}. {f['subject']} {f['relation']} {f['object']}."
    if f.get('negated'):head=f"Speaker: {speaker}. NEGATED: {f['subject']} {f['relation']} {f['object']}."
    for k in ('condition','scope','certainty','time'):
        if f.get(k) not in ('',None):
            val=f[k] if isinstance(f[k],str) else json.dumps(f[k],sort_keys=True,ensure_ascii=False)
            head+=f" {k}: {val}."
    return head

def build(corpus,vec):
    src=CORPORA[corpus]
    with tempfile.TemporaryDirectory(dir=LAB) as tmp:
        dest=Path(tmp)/'input.sqlite'
        with closing(sqlite3.connect(src.as_uri()+'?mode=ro',uri=True)) as a,closing(sqlite3.connect(dest)) as b:a.backup(b)
        with closing(Store(dest)) as store:
            idx=Index(store);idx.sync(False)
            rows=sorted(idx.rows,key=lambda r:r['id'])
            mapping=dict(store.db.execute('select revision_id,dia_id from benchmark_sources'))
            reps=load_representations(store.db,(r['id'] for r in rows),quotes=False)
            srcs={r['memory_id']:r for r in store.db.execute('select s.memory_id,s.quote,m.session from sources s join messages m on m.id=s.message_id order by s.memory_id,m.id desc')}
            docs=[]
            for r in rows:
                mid=r['id'];date,speaker,summary=unpack_doc(r);raw=srcs[mid]['quote']
                docs.append(dict(id=mid,dia_id=mapping[mid],date=date,speaker=speaker,summary=summary,
                    session=srcs[mid]['session'],raw=raw,concat=r['index_text'],
                    facts=[natural_fact(f,speaker) for f in reps[mid]['facts']]))
    n=len(docs)
    assert n==len(mapping)=={'conv-50':568,'conv-30':369}[corpus]
    for i,d in enumerate(docs):
        focus=f"{d['speaker']}: {d['summary']}"
        pieces=["Target turn by "+focus]
        for j,role in [(i-1,'Previous turn'),(i+1,'Following turn')]:
            if 0<=j<n and docs[j]['session']==d['session']:
                pieces.append(role+" by "+docs[j]['speaker']+": "+docs[j]['summary'])
        d['context']='\n'.join(pieces)
        d['original_turn']=d['speaker']+": "+d['raw']
    save(CACHE/(corpus+'.docs.json'),docs)
    arrays={}
    for k in ('concat','summary','context','original_turn'):
        print(corpus,k,n,flush=True)
        arrays[k]=vec.encode(d[k] for d in docs)
    fact_documents=[];owners=[]
    for i,d in enumerate(docs):
        fs=d['facts'] or [d['summary']]
        fact_documents.extend(fs);owners.extend([i]*len(fs))
    print(corpus,'facts',len(owners),flush=True)
    arrays['facts']=vec.encode(fact_documents); arrays['fact_owner']=np.array(owners,dtype=int)
    arrays['model_tag']=np.array(vec.tag)
    out=CACHE/(corpus+'.npz'); tmp=out.with_suffix('.tmp.npz')
    np.savez(tmp,**arrays);tmp.replace(out)

class Ranking:
    def __init__(self,corpus,vec):
        self.vec=vec
        self.docs=read(CACHE/(corpus+'.docs.json'))
        with np.load(CACHE/(corpus+'.npz')) as data:self.m={k:data[k] for k in data}
        assert str(self.m['model_tag'])==vec.tag
        self.lex=BM25Plus([tokenize(d['concat']) for d in self.docs])
        self.ids=np.array([d['id'] for d in self.docs],dtype=int)
    def order(self,score):return np.lexsort((self.ids,-score))
    def rrf(self,channels):
        score=np.zeros(len(self.docs))
        for s in channels:
            idx=self.order(s); score[idx]+=1/(60+np.arange(len(idx))+1)
        return score
    def scores(self,question):
        q=self.vec.encode([QWEN_QUERY_PREFIX+question])[0]
        s={k:self.m[k]@q for k in ('concat','summary','context','original_turn')}
        fact_score=self.m['facts']@q
        s['facts']=np.full(len(self.docs),-np.inf)
        np.maximum.at(s['facts'],self.m['fact_owner'],fact_score)
        toks=tokenize(question);base=self.lex.delta*sum(self.lex.idf.get(t,0) for t in toks)
        s['bm25']=np.maximum(0,self.lex.get_scores(toks)-base)
        s['rrf']=self.rrf([s['summary'],s['facts'],s['context']])
        s['mean']=(s['summary']+s['facts']+s['context'])/3
        return s
    def rank(self,question,rewrite=''):
        output={}
        qs={'initial':question}
        if rewrite and rewrite.strip()!=question.strip():qs['rewrite']=rewrite
        stages={}
        for phase,query in qs.items():
            stages[phase]=self.scores(query)
        if len(stages)>1:
            stages['multiquery_rrf']={k:self.rrf([stage[k] for stage in stages.values()]) for k in CHANNELS}
        for phase,ss in stages.items():
            output[phase]={k:[dict(id=int(self.ids[j]),dia_id=self.docs[j]['dia_id'],score=float(s[j])) for j in self.order(s)] for k,s in ss.items()}
        return output

def run_cases(cases,vec):
    engines={}; results={}
    for item in cases:
        corpus=item['corpus']
        if corpus not in engines:engines[corpus]=Ranking(corpus,vec)
        results[item['key']]=engines[corpus].rank(item['question'],item.get('rewrite',''))
    return results

def dev(vec):
    # Ranking never sees gold, answers, or evidence IDs. Load only fixed 10 input records.
    original=read(FIXED);assert set(map(int,original['cases']))==set(TEN)
    inputs=[]
    for nr in TEN:
        c=original['cases'][str(nr)]; steps=[s for s in c['models']['qwen']['steps'] if 'ranked' in s]
        inputs.append(dict(key=str(nr),corpus='conv-50',question=c['question'],rewrite=steps[1]['query']))
    results=run_cases(inputs,vec);save(LAB/'development-10-rankings.json',results)
    metrics={}
    for phase in ('initial','rewrite','multiquery_rrf'):
        for channel in CHANNELS:
            allr=[];first=[];nc=0
            for nr in TEN:
                gold=original['cases'][str(nr)]['gold']
                order={r['id']:idx+1 for idx,r in enumerate(results[str(nr)][phase][channel])}
                ranks=[order[g] for g in gold]; allr+=ranks;first.append(min(ranks));nc+=max(ranks)<=20
            metrics[phase+':'+channel]=dict(labels=len(allr),queries=len(TEN),
                hits10=sum(r<=10 for r in allr),hits20=sum(r<=20 for r in allr),
                recall10=sum(r<=10 for r in allr)/len(allr),recall20=sum(r<=20 for r in allr)/len(allr),
                labeled_precision10=sum(r<=10 for r in allr)/(len(TEN)*10),
                labeled_precision20=sum(r<=20 for r in allr)/(len(TEN)*20),all_labels20=nc,
                MRR=float(np.mean(1/np.array(first))),mean_label_rank=float(np.mean(allr)),median_label_rank=float(np.median(allr)))
    # Current v3 includes fallback excerpts for two incomplete rows. Reconstruct the
    # earlier input, hash it, and verify the old control separately from the live profile.
    docs=read(CACHE/'conv-50.docs.json')
    legacy=[]
    with closing(sqlite3.connect(CORPORA['conv-50'].as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        for d in docs:
            mid=d['id']
            note=db.execute('SELECT text FROM memories WHERE id=?',(mid,)).fetchone()[0]
            rep=db.execute('SELECT terms FROM representations WHERE revision_id=?',(mid,)).fetchone()
            parts=[note,*(json.loads(rep[0]) if rep else [])]
            for f in db.execute('SELECT * FROM memory_facts WHERE revision_id=? ORDER BY subject,relation,object,message_id,offset,qualifiers',(mid,)):
                v=dict(f)|json.loads(f['qualifiers'])
                parts.append(' '.join(str(v[k]) for k in ('subject','relation','object','condition','scope') if v.get(k)))
            legacy.append(' '.join(parts))
    ids=np.array([d['id'] for d in docs])
    h=digest(json.dumps([(d['id'],s) for d,s in zip(docs,legacy)],ensure_ascii=False).encode())
    assert h==original['corpus_hash']
    control=vec.encode(legacy)
    current_deltas={}
    for x in inputs:
        nr=x['key']; gold=original['cases'][nr]['gold']
        orig=original['cases'][nr]['models']['qwen']['steps'][0]['gold_ranks']
        qvec=vec.encode([QWEN_QUERY_PREFIX+x['question']])[0]
        rank={int(ids[i]):rank for rank,i in enumerate(np.lexsort((ids,-(control@qvec))),1)}
        assert [rank[i] for i in gold]==orig,(nr,orig,[rank[i] for i in gold])
        order={r['id']:i+1 for i,r in enumerate(results[nr]['initial']['concat'])}
        if [order[i] for i in gold]!=orig:current_deltas[nr]=dict(previous=orig,current=[order[i] for i in gold])
    save(LAB/'development-10-control.json',dict(legacy_hash=h,different_text_ids=[d['id'] for d,s in zip(docs,legacy) if d['concat']!=s],current_gold_rank_differences=current_deltas))
    save(LAB/'development-10-metrics.json',metrics)
    print(json.dumps(metrics,indent=1))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='action',required=True)
    b=sub.add_parser('build');b.add_argument('--corpus',nargs='+',choices=CORPORA,default=['conv-50','conv-30'])
    b=sub.add_parser('rank');b.add_argument('--corpus',choices=CORPORA,required=True);b.add_argument('--question',required=True);b.add_argument('--rewrite',default='');b.add_argument('--output',type=Path,required=True)
    b=sub.add_parser('rank-batch');b.add_argument('--input',type=Path,required=True);b.add_argument('--output',type=Path,required=True)
    b=sub.add_parser('dev');args=p.parse_args(); vec=Vectors()
    try:
        if args.action=='build':
            for c in args.corpus:build(c,vec)
        elif args.action=='dev':dev(vec)
        elif args.action=='rank':save(args.output,Ranking(args.corpus,vec).rank(args.question,args.rewrite))
        else:save(args.output,run_cases(read(args.input),vec))
    finally:vec.close()
if __name__=='__main__':main()


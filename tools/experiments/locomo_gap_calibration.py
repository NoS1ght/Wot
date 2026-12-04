"""Offline LoCoMo calibration of Wot's single-vector recall cutoff, before any LLM.

Run from the v3 parent: python -m v3.tools.experiments.locomo_gap_calibration --out <new report directory>
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from v3.src.backend.retrieval import QWEN_MODEL, QWEN_QUERY_PREFIX, cutoff, encoder

CAL = ('conv-30', 'conv-50')
TEST = ('conv-44', 'conv-48')
SHA = '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'
FRACTIONS = (0, .0025, .005, .01, .02, .04, .08, .12, .18, .25, .35, .5)
MULTIPLES = (1, 2, 4, 8, 16)
FLOORS = (-4, -3, -2, -1.5, -1, -.75, -.5, -.25, 0, .25, .5, .75, 1, 1.5, 2, 2.5, 3)
TARGETS = (1., .99, .95)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def norm(value):
    a, b = re.fullmatch(r'D(\d+):(\d+)', value.strip(), re.I).groups()
    return f'D{int(a)}:{int(b)}'


class Corpus:
    def __init__(self, cid, scores, docs, qa):
        self.cid = cid
        self.docs = docs
        self.qa = qa
        ids = np.array([doc['id'] for doc in docs])
        self.order = np.array([np.lexsort((ids, -row)) for row in scores])
        self.scores = np.take_along_axis(scores, self.order, axis=1).astype(np.float64)
        self.n = len(ids)
        self.gaps = -np.diff(self.scores, axis=1)
        self.peak = self.scores[:, :1]
        self.med = np.median(self.scores, axis=1, keepdims=True)
        q25, q75 = np.quantile(self.scores, [.25,.75], axis=1, keepdims=True)
        self.iqr = q75-q25
        self.typical = np.median(self.gaps, axis=1, keepdims=True)
        self.largest = self.gaps.argmax(axis=1)
        self.gold = [set(map(norm, q['evidence'])) for _,q in qa]
        names = np.array([norm(d['dia_id']) for d in docs])
        if len(set(names))!=len(names):raise ValueError('expected one memory per source')
        self.gold_sizes = np.array([len(g) for g in self.gold])
        self.hits = np.array([np.isin(names[order], list(g)).cumsum() for order,g in zip(self.order,self.gold)])
        self.default = np.array([min(self.n,max(3,cutoff(row.tolist())[0])) for row in self.scores])
        other = self.gaps.copy()
        other[np.arange(len(qa)), self.largest] = np.nan
        self.other_median = np.nanmedian(other,axis=1)

    def cuts(self,cfg):
        family=cfg['family']
        if family=='all':return np.full(len(self.qa), self.n)
        if family=='default':return self.default
        if family=='fixed_fraction':return np.full(len(self.qa), max(3,int(np.ceil(cfg['fraction']*self.n))))
        if family=='largest':
            gap=self.gaps[np.arange(len(self.qa)),self.largest]
            triggered=(gap>=cfg['fraction']*self.peak[:,0]) & (gap>cfg['multiple']*self.other_median)
            result=np.where(triggered,self.largest+1,self.n)
        else:
            allowed=self.scores[:,1:] <= self.med+cfg['z']*self.iqr
            if family=='guarded_gap':
                allowed &= (self.gaps>=cfg['fraction']*self.peak) & (self.gaps>cfg['multiple']*self.typical)
            elif family!='score_only':raise ValueError(family)
            result=np.where(allowed.any(axis=1),allowed.argmax(axis=1)+1,self.n)
        return np.minimum(self.n,np.maximum(3,np.where(self.peak[:,0]<=0,0,result)))


def score(corpora, cfg, category=None):
    total_hit=total_gold=total_read=total=full=cut=0
    macro_r=macro_p=read_fraction=0.
    for c in corpora:
        k=c.cuts(cfg)
        hit=c.hits[np.arange(len(k)),k-1]
        mask=np.array([category is None or int(q['category'])==category for _,q in c.qa])
        k,hit,gold=k[mask],hit[mask],c.gold_sizes[mask]
        total+=len(k)
        total_hit+=int(sum(hit));total_read+=int(sum(k));total_gold+=int(sum(gold))
        full+=int(sum(hit==gold));cut+=int(sum(k<c.n))
        macro_r+=float(sum(hit/gold));macro_p+=float(sum(hit/k));read_fraction+=float(sum(k/c.n))
    if not total:return None
    return dict(n=total,hits=total_hit,gold=total_gold,read=total_read,
                recall=total_hit/total_gold,precision=total_hit/total_read,
                macro_recall=macro_r/total,macro_precision=macro_p/total,complete=full/total,
                full_questions=full,avg_read=total_read/total,read_fraction=read_fraction/total,cut_rate=cut/total)


def variants():
    yield {'family':'all'}
    yield {'family':'default'}
    for f in FRACTIONS:
        for m in MULTIPLES:
            yield dict(family='largest',fraction=f,multiple=m)
    for z in FLOORS:
        yield dict(family='score_only',z=z)
        for f in FRACTIONS:
            for m in MULTIPLES:
                yield dict(family='guarded_gap',z=z,fraction=f,multiple=m)


def main():
    p=argparse.ArgumentParser()
    base=Path('D:/LoCoMo-v3')
    p.add_argument('--index',type=Path,default=base/'runs/goal-retrieval-lab/qwen-index')
    p.add_argument('--model',type=Path,default=base/'models/Qwen--Qwen3-Embedding-0.6B')
    p.add_argument('--data',type=Path,default=Path(os.environ['LOCALAPPDATA'])/'LoCoMo-v3/runs/20261121-133135/locomo10.json')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=False)
    save(out/'protocol.json',dict(dev=CAL,holdout=TEST,targets=TARGETS,fractions=FRACTIONS,
         multiples=MULTIPLES,iqr_floor_coefficients=FLOORS,categories=[1,2,3,4],fallback=3,
         selection='within each family maximize pooled precision with both micro and macro recall meeting target on EACH calibration conversation; break ties by recall, then stable grid order',
         input='original question only, production Qwen prefix against all concat vectors; no date, planner, structured hits, query rewrite, source union or LLM'))
    raw=args.data.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:raise ValueError('unexpected dataset revision')
    data={c['sample_id']:c['qa'] for c in json.loads(raw)}
    import torch
    torch.set_num_threads(2)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    model=None
    corpora={}
    exclusions={}
    with closing(sqlite3.connect((args.index/'texts.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as cached:
        for cid in CAL+TEST:
            docs=json.loads((args.index/(cid+'.docs.json')).read_text(encoding='utf-8'))
            with np.load(args.index/(cid+'.npz'),allow_pickle=False) as bundle:
                mat=bundle['concat'];tag=str(bundle['model_tag'])
            if json.loads(tag)!=[QWEN_MODEL,args.model.name,(args.model/'model.safetensors').stat().st_size,
                    hashlib.sha256((args.model/'config.json').read_bytes()).hexdigest(),'fp32-last-token-l2-v1']:
                raise ValueError('different document encoder')
            if len(docs)!=len(mat) or not np.allclose(np.linalg.norm(mat,axis=1),1,atol=1e-4):raise ValueError('bad matrix')
            qa=[(i,q) for i,q in enumerate(data[cid]) if q['category'] in (1,2,3,4) and q.get('evidence')]
            exclusions[cid]=dict(adversarial=sum(q['category']==5 for q in data[cid]),
                without_gold=sum(q['category']!=5 and not q.get('evidence') for q in data[cid]))
            texts=[QWEN_QUERY_PREFIX+q['question'] for _,q in qa]
            vectors=np.empty((len(qa),mat.shape[1]),dtype=np.float32);missing=[]
            for i,text in enumerate(texts):
                key=hashlib.sha256((tag+'\n'+text).encode()).hexdigest()
                found=cached.execute('select vector from vectors where h=?',(key,)).fetchone()
                if found:vectors[i]=np.frombuffer(found[0],dtype=np.float32)
                else:missing.append(i)
            if missing:
                if model is None:model=encoder(QWEN_MODEL,str(args.model))
                vectors[missing]=model.encode([texts[i] for i in missing],batch_size=8,normalize_embeddings=True,
                                             show_progress_bar=False,convert_to_numpy=True)
            if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):raise ValueError('bad query vectors')
            scores=vectors@mat.T
            np.savez_compressed(out/(cid+'-cosines.npz'),scores=scores,memory_ids=[d['id'] for d in docs],
                               dia_ids=[d['dia_id'] for d in docs],qa_indices=[i for i,_ in qa])
            corpora[cid]=Corpus(cid,scores,docs,qa)
            print(cid,len(qa),'questions',len(docs),'documents; newly encoded queries',len(missing),flush=True)
    dev=[corpora[c] for c in CAL];test=[corpora[c] for c in TEST]
    best={};grid=[]
    for cfg in variants():
        scores=[score([c],cfg) for c in dev]
        overall=score(dev,cfg)
        grid.append(dict(config=cfg,dev=overall))
        gate=min(min(v['recall'],v['macro_recall']) for v in scores)
        for target in TARGETS:
            if gate+1e-12<target:continue
            key=f"{cfg['family']}-{target}"
            rank=(overall['precision'],overall['recall'])
            if key not in best or rank>best[key][0]:
                best[key]=(rank,cfg)
    locked={k:v[1] for k,v in best.items() if v[1]['family'] in ('largest','score_only','guarded_gap')}
    locked.update(default={'family':'default'},all={'family':'all'})
    for t in TARGETS:
        name=f'guarded_gap-{t}'
        if name in locked:locked[f'fixed_fraction-{t}']=dict(family='fixed_fraction',fraction=score(dev,locked[name])['read_fraction'])
    choice={}
    for t in TARGETS:
        options=['all']+[f'{family}-{t}' for family in ('largest','guarded_gap') if f'{family}-{t}' in locked]
        choice[str(t)]=max(options,key=lambda name:(score(dev,locked[name])['precision'],score(dev,locked[name])['recall']))
    save(out/'locked-rules.json',dict(parameters=locked,primary_by_calibration=choice))
    save(out/'calibration-grid.json',grid)
    table={}
    details=[]
    for name,cfg in locked.items():
        table[name]=dict(rule=cfg,dev=score(dev,cfg),test=score(test,cfg),
            by_corpus={c.cid:score([c],cfg) for c in test},by_category={k:score(test,cfg,k) for k in range(1,5)})
        for c in test:
            for j,(k,(qid,q)) in enumerate(zip(c.cuts(cfg),c.qa)):
                gold=c.gold[j];kept={norm(c.docs[pos]['dia_id']) for pos in c.order[j,:k]}
                details.append(dict(rule=name,conversation=c.cid,question_index=qid,category=q['category'],
                                    candidates=c.n,kept=int(k),gold=sorted(gold),missing=sorted(gold-kept)))
    save(out/'results.json',dict(data_sha256=SHA,exclusions=exclusions,variants=len(grid),primary_by_calibration=choice,results=table))
    save(out/'per-question.json',details)
    for name,row in table.items():
        v=row['test'];print(name,row['rule'],v['hits'],v['gold'],round(v['recall'],4),round(v['precision'],4),
                             round(v['complete'],4),round(v['avg_read'],1),flush=True)


if __name__=='__main__':main()


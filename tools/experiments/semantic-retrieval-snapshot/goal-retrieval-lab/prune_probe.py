"""Latency sensitivity on already exposed rows only. Estimate ranker background from deterministic stratified audits."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from calibration2 import build_data,neutral,rr
from candidate_policy import save,read
from round2_policy import infer
lab=Path(__file__).resolve().parent
cfg=read(lab/'r2-frozen-policy.json'); dataset=build_data()
def weighted_quantile(a,weights,q):
    o=np.argsort(a,kind='stable'); x=np.cumsum(weights[o])-0.5*weights[o]
    return np.interp(q*x[-1],x,a[o])
def benchmark(floor):
    detail={};comparisons={}
    for k,(ids,X,y) in dataset.items():
        # Retain independent role, direct and premise-check signals as ways into the reranking pool.
        coarse=np.maximum.reduce([X[:,0],X[:,1],X[:,2],X[:,3],X[:,4]])
        order=np.lexsort((ids,-coarse)); high=order[coarse[order]>=floor];low=order[coarse[order]<floor]
        # Query-independent sampling pattern inside disjoint bands of the residual ranking.
        samples=[];weights=[1.]*len(high)
        for group in np.array_split(low,min(16,len(low))) if len(low) else []:
            if len(group):
                samples.append(group[len(group)//2]);weights.append(float(len(group)))
        seen=np.array([*high,*samples],int); weights=np.array(weights)
        for raw,col in [(9,7),(10,8)]:
            values=X[seen,raw]*5; median=weighted_quantile(values,weights,.5);upper=weighted_quantile(values,weights,.95)
            X[seen,col]=np.clip((values-median)/max(.05,upper-median),-3,4)
        answer=infer(X[seen],ids[seen],cfg);include=set(answer['selected']);gold=set(ids[y])
        detail[k]=dict(evaluated=len(seen),size=len(ids),sent=len(include),covers=len(gold&include),gold=len(gold),
                       r20=len(gold&set(answer['ranked'][:20])))
    for split in ('development','diagnostic'):
        rows=[r for k,r in detail.items() if neutral[k]['split']==split]
        comparisons[split]={a:sum(r[a] for r in rows) for a in rows[0]}
    return comparisons
result={}
for level in (.15,.25,.35,.45):
 dataset=build_data()
 result[str(level)]=benchmark(level)
 print(level,result[str(level)],flush=True)
save(lab/'pre-rerank-sensitivity.json',result)


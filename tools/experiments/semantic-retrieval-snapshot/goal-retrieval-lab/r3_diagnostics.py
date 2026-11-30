"""R3 diagnostics on previously disclosed questions only. Fresh 60-question manifest is never opened."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import json,re,sys
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
sys.path.insert(0,str(Path(__file__).resolve().parent))
from local_rank import LAB,read,save
from candidate_policy import strength
from round2_policy import make_features
V=Path('D:/LoCoMo-v3/runs/qwen-retrieval-validation-1n9140ia');R=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l')
G={x['key']:x['gold'] for f in (V/'evaluations').glob('*.json') for x in read(f)['cases']}
G.update({x['key']:x['gold'] for x in read(R/'unseen-result.json')['cases']})
def features():
    orig=read(LAB/'lenses-50.json');neutral=read(LAB/'neutral-50.json')
    rr={f'conv-50/{k}':v for k,v in read(LAB/'fixed-ten-rerank-scores.json').items()}
    signal={k:(c['ids'],c['lenses'],neutral[k]['neutral_scores']['mean']) for k,c in orig.items()}
    for cor in ('conv-30','conv-50'):
        rr.update({cor+'/'+k:v for k,v in read(LAB/('diag-rr-'+cor+'-scores.json')).items()})
    for cor in ('conv-44','conv-48'):
        rr.update({cor+'/'+k:v for k,v in read(R/(cor+'-rerank-scores.json')).items()})
        for k,v in read(R/(cor+'-signals.json')).items():signal[k]=(v['ids'],v['lenses'],v['neutral'])
    question={k:x['question'] for p in [LAB/'question-perspectives-50/perspectives.json',R/'perspectives/perspectives.json'] for k,x in read(p)['cases'].items()}
    typed={k:x for cor in ('conv-30','conv-50','conv-44','conv-48') for k,x in read(LAB/'typed-evidence'/(cor+'.json')).items()}
    data={}
    for cor in ('conv-30','conv-50','conv-44','conv-48'):
        docs=read(LAB/'qwen-index'/(cor+'.docs.json')); dm={d['id']:d for d in docs}; dmap={d['dia_id']:d['id'] for d in docs}
        for k,(ids,sl,n) in signal.items():
            if not k.startswith(cor+'/'):continue
            a=rr[k];X=make_features(sl[0],sl[1:],n,[a['center'][str(i)] for i in ids],[a['context'][str(i)] for i in ids])
            ti=typed[k];assert ids==ti['ids'];to=[];lens=[]
            for field in ('mean','facts','same','image'):
                sims=[]
                for v in ti[field]:
                    v=np.array(v)
                    if field=='image':
                        take=v>-.999;z=np.zeros_like(v);z[take]=strength(v[take]) if take.any() else 0
                    else:z=strength(v)
                    sims.append(z)
                to.extend([sims[0],np.max(sims,axis=0)])
            q=question[k]; excl=bool(re.search(r'\b(besides|apart from|other than|excluding|except)\b',q,re.I))
            broad=bool(re.search(r'\b(which|what)\s+(?:are|were|activities|kinds|events|cities|gifts|things|hobbies|ways|plans|books|places|sports)\b|in common|and .+both',q,re.I))
            gap=bool(re.search(r'how long|first|before|after|when|earlier|later',q,re.I))
            # Gates depend solely on intent and per-query signals, never on IDs or ground truth.
            fusion=np.maximum.reduce([X[:,0],X[:,2],to[1]]);order=np.lexsort((np.array(ids),-fusion));rank=np.empty(len(ids));rank[order]=np.arange(1,len(ids)+1)
            to += [np.log1p(rank)/5, X[:,0]*broad, to[1]*excl, to[5]*gap]
            X=np.column_stack([X,*to])
            gold={dmap[v] for v in G[k]};y=np.isin(ids,list(gold));data[k]=(np.array(ids),X,y,(excl,broad,gap))
    return data
def fit(data,keys,C):
    X=np.concatenate([data[k][1] for k in keys]);y=np.concatenate([data[k][2] for k in keys])
    w=np.concatenate([np.where(a,1/max(1,a.sum()),1/max(1,(~a).sum())) for a in [data[k][2] for k in keys]])
    return LogisticRegression(C=C,max_iter=400).fit(X,y,sample_weight=w)
def modelpred(data,regime):
    keys=list(data);out={}; models={}
    for j,k in enumerate(keys):
        cor=k.split('/')[0]
        group=cor if regime=='cross-corpus' else (j%5 if regime=='question-folds' else -1)
        if group not in models:
            tr=[t for i,t in enumerate(keys) if (t.split('/')[0]!=cor if regime=='cross-corpus' else (i%5!=group if regime=='question-folds' else True))]
            models[group]=fit(data,tr,2)
        X=data[k][1];out[k]=models[group].predict_proba(X)[:,1]
    return out
def evaluate(data,scores,guard,cut,delta):
    groups={}
    for k,p in scores.items():
        ids,X,y,flags=data[k];sc=np.maximum(p,guard*X[:,0]);o=np.lexsort((ids,-sc))
        # For a comparison, enumeration or explicit exclusion the query generally needs more independent sources.
        t=cut-(delta if (flags[0] or flags[1]) else 0);n=max(3,int(np.sum(sc>=t)))
        split=('dev' if k in DEV else ('old40' if k.split('/')[0] in ('conv-30','conv-50') else 'cross40'))
        z=groups.setdefault(split,np.zeros(6,int));z+=np.array([len(ids[o[:n]]),sum(y[o[:n]]),sum(y[o[:20]]),sum(y),1,sum(y)==sum(y[o[:n]])])
    return {k:v.tolist() for k,v in groups.items()}
DEV=set(read(V/'dev.json')['cases'])
if __name__=='__main__':
    data=features();rep={}
    for mode in ('cross-corpus','question-folds','fit'):
        scores=modelpred(data,mode);results=[]
        for g in (.6,.75):
            for cut in (.4,.45,.5,.55,.60):
                for delta in (0,.10,.20):
                    z=evaluate(data,scores,g,cut,delta);params=[g,cut,delta];results.append((params,z))
        good=[(p,z) for p,z in results if z['dev'][0]<=400 and z['dev'][1]==17 and z['dev'][2]>=15 and all(z[k][0]<=1600 and z[k][1]>=.9*z[k][3] and z[k][2]>=36 for k in ('old40','cross40'))]
        rep[mode]=results
        best=sorted(results,key=lambda t:(sum(max(0,z[0]/z[4]-40) for z in t[1].values())>0,-sum(z[1] for z in t[1].values())))[0]
        print(mode,'passes',len(good),'best under budget',best,'first passing',good[:1],flush=True)
    save(LAB/'r3-diagnostic-curves.json',rep)


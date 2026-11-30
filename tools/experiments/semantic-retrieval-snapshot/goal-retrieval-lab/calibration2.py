import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from lens_diagnosis import LAB, cases, maps, gold, neutral, views
from candidate_policy import strength,read,save
rr={f'conv-50/{k}':v for k,v in read(LAB/'fixed-ten-rerank-scores.json').items()}
for corp in ('conv-30','conv-50'):
    rr.update({corp+'/'+k:v for k,v in read(LAB/('diag-rr-'+corp+'-scores.json')).items()})
def logit(x):
 p=np.clip(x,.001,.999);return np.log(p/(1-p))
def relative(x):
 return np.clip((x-np.median(x))/max(np.quantile(x,.95)-np.median(x),.05),-3,4)
def features(k,case):
 ids=np.array(case['ids']); f=views(k,case); score=rr[k]; base,ctx=[np.array([score[label][str(mid)] for mid in ids]) for label in ('center','context')]
 direct=logit(base);bridge=logit(ctx)
 return np.stack([f['original'],f['anchored'],f['neutral'],f['masked'],f['facet'],f['bm25'],f['facts'],relative(direct),relative(bridge),direct/5,bridge/5],axis=1)
def build_data():
 out={}
 for k,case in cases.items():
    ids=np.array(case['ids']);g={maps[k.split('/')[0]][x] for x in gold[k]}
    y=np.isin(ids,list(g));out[k]=(ids,features(k,case),y)
 return out
def fit(data,keys,reg=1):
 X=np.concatenate([data[k][1] for k in keys]); y=np.concatenate([data[k][2] for k in keys])
 # Equal query weight; avoid allowing one long session or enumerated answer to dominate.
 weights=np.concatenate([np.where(yy,1/max(1,yy.sum()),1/max(1,(~yy).sum())) for yy in [data[k][2] for k in keys]])
 return LogisticRegression(C=reg,solver='lbfgs',max_iter=200).fit(X,y,sample_weight=weights)
def measurement(data,keys,pred,cut):
 out=dict(gold=0,sent=0,hit=0,top5=0,top10=0,top20=0,full=0);rows={}
 for k in keys:
    ids,X,y=data[k];prob=pred[k];o=np.lexsort((ids,-prob));sel=o[prob[o]>=cut];sel=o[:max(3,len(sel))]
    hit=int(y[sel].sum());out['hit']+=hit;out['gold']+=int(y.sum());out['sent']+=len(sel);out['full']+=int(y.any() and hit==y.sum())
    for n in (5,10,20):out[f'top{n}']+=int(y[o[:n]].sum())
    rows[k]={'ranked':ids[o].tolist(),'selected':ids[sel].tolist(),'gold_rank':(np.flatnonzero(y[o])+1).tolist()}
 out['avg']=out['sent']/len(keys);return out,rows
if __name__=='__main__':
 data=build_data(); keys=list(data);dev=[k for k in keys if neutral[k]['split']=='development'];diag=[k for k in keys if k not in dev]
 rng=np.random.default_rng(20261130);folds=np.array_split(rng.permutation(keys),5)
 report={}
 for style in ('center','context','both_rr','semantic_rr','crossfit','cross_corpus','fit'):
    p={}
    for i,k in enumerate(keys):
        X=data[k][1]
        if style in ('center','context','both_rr','semantic_rr'):
            c,b=X[:,-2:].T*5
            L=c if style=='center' else b if style=='context' else (.6*c+.4*b)
            if style=='semantic_rr':L+=4*(X[:,0]+X[:,2]-.9)
            p[k]=1/(1+np.exp(-L))
        else:
            keep=keys if style=='fit' else [j for j in keys if j.split('/')[0]!=k.split('/')[0]] if style=='cross_corpus' else [j for j in keys if j not in next(f for f in folds if k in f)]
            p[k]=fit(data,keep,3).predict_proba(X)[:,1]
    by={}
    for cut in (.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.60,.65,.7,.75,.8,.85,.90):
        a,_=measurement(data,dev,p,cut);b,_=measurement(data,diag,p,cut)
        by[str(cut)]={'dev':a,'diagnostic':b}
    report[style]=by
    fits=[(c,v) for c,v in by.items() if v['dev']['hit']==17 and v['dev']['avg']<=40 and v['dev']['top20']>=15 and v['diagnostic']['hit']>=48 and v['diagnostic']['avg']<=40 and v['diagnostic']['top20']>=36]
    near=sorted(by.items(),key=lambda cv:(max(0,cv[1]['dev']['avg']-40)+max(0,cv[1]['diagnostic']['avg']-40),-cv[1]['diagnostic']['hit']-2*cv[1]['dev']['hit']))[0]
    print(style,'PASS',[(c,v['dev']['avg'],v['diagnostic']['avg']) for c,v in fits],'under budget',near[0],near[1],flush=True)
 save(LAB/'calibrate-diagnostics.json',report)


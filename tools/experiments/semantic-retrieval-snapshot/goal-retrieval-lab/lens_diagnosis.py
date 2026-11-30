"""Question-only query perspectives and local scores for development, not a held-out claim."""
from pathlib import Path
import json,numpy as np
from candidate_policy import read,save,strength
LAB=Path(__file__).resolve().parent
V=Path('D:/LoCoMo-v3/runs/qwen-retrieval-validation-1n9140ia')
cases=read(LAB/'lenses-50.json');neutral=read(LAB/'neutral-50.json')
gold={}
for p in (V/'evaluations').glob('*.json'):
    d=read(p)
    for c in d['cases']:
        gold[c['key']]=c['gold']
maps={}
for corpus in ('conv-30','conv-50'):
    maps[corpus]={d['dia_id']:d['id'] for d in read(LAB/'qwen-index'/(corpus+'.docs.json'))}
def views(k,case):
    original,*args=case['lenses']
    n=neutral[k]['neutral_scores'];ori=strength(original['mean'])
    other=np.max([strength(x['mean']) for x in args],axis=0)
    anchor=next((x for x in args if x['kind']=='anchored'),original)
    role=next((x for x in args if x['kind']=='role_neutral'),original)
    sub=[strength(x['mean']) for x in args if x['kind'] not in ('anchored','role_neutral')]
    return {'original':ori,'joint':np.maximum(ori,.33*ori+.67*other),
            'vote':.38*ori+.23*strength(anchor['mean'])+.23*strength(role['mean'])+.16*(np.max(sub,axis=0) if sub else strength(n['mean'])),
            'max+vote':.34*other+.22*ori+.18*strength(anchor['mean'])+.14*strength(role['mean'])+.12*strength(n['mean']),
            'bm25':strength(original['bm25']),'facts':strength(original['facts']),
            'anchored':strength(anchor['mean']),'neutral':strength(role['mean']),'masked':strength(n['mean']),
            'facet':np.max(sub,axis=0) if sub else strength(anchor['mean']),'absolute':np.array(original['mean'])}
def grade(k,ids,score,select):
    cor=k.split('/')[0]; g={maps[cor][x] for x in gold[k]}
    order=np.lexsort((ids,-score));return np.array([len(g),len(g&set(ids[order[:10]])),len(g&set(ids[order[:20]])),len(g&set(ids[select])),len(select),1])
def crossval():
    from sklearn.linear_model import LogisticRegression
    data={}
    for k,case in cases.items():
        f=views(k,case);idx=np.array(case['ids'])
        cor=k.split('/')[0]
        y=np.array([i in {maps[cor][x] for x in gold[k]} for i in idx])
        if not y.any():wt=np.ones(len(y))*.1/len(y)
        else:wt=np.where(y,1/max(y.sum(),1),1/max((~y).sum(),1))
        X=np.column_stack([f[t] for t in ('original','anchored','neutral','masked','facet','facts','bm25','absolute')])
        data[k]=(X,y,wt,idx,f)
    for label in ('original','joint','vote','max+vote','linear'):
      for part in ('all','development','diagnostic'):
        stats=np.zeros(6)
        for n,(k,(X,y,wt,idx,f)) in enumerate(data.items()):
            if part!='all' and neutral[k]['split']!=part:continue
            if label=='linear':
                train=[v for j,v in enumerate(data.values()) if j%5!=n%5]
                model=LogisticRegression(C=10,max_iter=200)
                model.fit(np.concatenate([x[0] for x in train]),np.concatenate([x[1] for x in train]),sample_weight=np.concatenate([x[2] for x in train]))
                score=strength(model.decision_function(X))
            else:score=f[label]
            mask=np.flatnonzero(score>=.4)
            stats+=grade(k,idx,score,mask)
        print(label,part,'gold r10 r20 selected_hit size n',stats.astype(int).tolist(),flush=True)
if __name__=='__main__':crossval()


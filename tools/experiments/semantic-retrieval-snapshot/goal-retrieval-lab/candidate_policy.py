"""Frozen-form candidate ordering and adaptive thresholds; offline experiment on isolated SQLite snapshots."""
import json,sys,argparse
from pathlib import Path
import numpy as np
LAB=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf-8')
def strength(vector):
    a=np.asarray(vector,dtype=float)
    base=np.median(a);span=max(1e-8,a.max()-base)
    return np.clip((a-base)/span,0.,1.)
def channel_rows(stages,ids,c):
    vectors=[]
    for k in ('initial','rewrite'):
        if k in stages:
            m={int(x['id']):x['score'] for x in stages[k][c]}
            vectors.append(strength([m[i] for i in ids]))
    return np.max(vectors,axis=0)
def coarse_scores(stages,docs):
    ids=[d['id'] for d in docs]
    dense=channel_rows(stages,ids,'concat')
    summary=channel_rows(stages,ids,'summary')
    fact=channel_rows(stages,ids,'facts')
    context=channel_rows(stages,ids,'context')
    # Prefer direct evidence supported by the center turn. A context-only signal
    # can still nominate a bridge. An exact rare term cannot dominate by itself.
    lexical=channel_rows(stages,ids,'bm25')
    top2=np.sort(np.stack([dense,summary,fact]),axis=0)[-2:].mean(0)
    multicue=0.65*top2+0.25*context+0.10*lexical
    return dense,top2,multicue,context
def rank_case(stages,docs,rule,rr=None):
    ids=[d['id'] for d in docs]
    dense,top2,c,context=coarse_scores(stages,docs)
    coarse=c if rule['views']=='multiple' else dense
    # Deliberately avoid top-k limits. Promising semantic anchors nominate
    # their adjacent source turns within the same session only.
    dpos=[tuple(map(int,d['dia_id'][1:].split(':'))) for d in docs]
    inverse={dv:i for i,dv in enumerate(dpos)}
    def expand(mask,dist):
        expanded=mask.copy()
        for i in np.flatnonzero(mask):
            sess,num=dpos[i]
            for off in range(-dist,dist+1):
                j=inverse.get((sess,num+off))
                if j is not None:expanded[j]=True
        return expanded
    broad=expand(coarse>=rule['prefetch'],1)
    if not broad.any():broad[:]=True
    if rule['ranker']=='none':
        score=coarse
        choose=broad & (score>=rule['level'])
        conf=score
    else:
        pos=[i for i in np.flatnonzero(broad)]
        cen=np.zeros(len(ids)); ctx=np.zeros(len(ids))
        for i in pos:
            cen[i]=rr['center'][str(ids[i])]
            ctx[i]=rr['context'][str(ids[i])]
        # Keep a center-only score even when surrounding turns discuss another topic.
        cross=np.maximum(cen, .8*ctx+.2*cen)
        score=.80*cross+.20*coarse
        conf=strength(score)
        choose=broad & (conf>=rule['level'])
    if rule['neighbors']:
        # Supplement only the short local neighborhood of a high-confidence anchor.
        choose |= broad & expand(broad & (conf>=.80),rule['neighbors'])
    order=sorted(range(len(ids)),key=lambda i:(not broad[i],-score[i],-coarse[i],ids[i]))
    if len(ids)>=3:choose[order[:3]]=True
    ranking=[ids[i] for i in order]
    return dict(ranked=ranking,selected=[ids[i] for i in order if choose[i]],broad=[ids[i] for i in order if broad[i]])
def evaluate(pred,golds):
    hit=total=terms=r10=r20=full=0
    for n,ans in pred.items():
        golds_n=set(golds[n]); total+=len(golds_n)
        overlap=len(set(ans['selected'])&golds_n)
        hit+=overlap;terms+=len(ans['selected']);full+=golds_n and overlap==len(golds_n) or 0
        r10+=len(set(ans['ranked'][:10])&golds_n);r20+=len(set(ans['ranked'][:20])&golds_n)
    return dict(hit=hit,gold=total,items=terms,avg=terms/len(pred),label_precision=hit/terms if terms else 0,all_found=full,top10=r10,top20=r20)
def main():
    p=argparse.ArgumentParser();p.add_argument('ranks');p.add_argument('--cross');p.add_argument('--rule');p.add_argument('--output',required=True);p.add_argument('--dev',action='store_true')
    a=p.parse_args();ranks=read(a.ranks);cross=read(a.cross) if a.cross else None
    ranks={k if '/' in k else 'conv-50/'+k:v for k,v in ranks.items()}
    if cross:cross={k if '/' in k else 'conv-50/'+k:v for k,v in cross.items()}
    docs={cor:read(LAB/'qwen-index'/(cor+'.docs.json')) for cor in {k.split('/')[0] for k in ranks}}
    if a.rule:
        rule=read(a.rule);pred={k:rank_case(st,docs[k.split('/')[0]],rule,cross[k] if cross else None) for k,st in ranks.items()}
        save(a.output,dict(strategy_id=rule['id'],cases=pred));return
    if not a.dev:raise ValueError('only a frozen rule can run on new cases')
    old=read(Path('D:/LoCoMo-v3/runs/ten-qwen-original-042zi0ne/paired.json'))['cases']
    assert set(ranks)=={'conv-50/'+k for k in old}
    gold={'conv-50/'+k:x['gold'] for k,x in old.items()}
    metrics=[]
    for technique in (['none','cross'] if cross else ['none']):
        for view in ['multiple','current']:
            for level in [.20,.30,.40,.50,.60,.70]:
                for radius in [0,1,2]:
                    rule=dict(views=view,ranker=technique,prefetch=.20,level=level,neighbors=radius)
                    pred={k:rank_case(st,docs[k.split('/')[0]],rule,cross[k] if cross else None) for k,st in ranks.items()}
                    metrics.append(dict(rule=rule,**evaluate(pred,gold)))
    save(a.output,metrics)
    ok=[d for d in metrics if d['hit']==17 and d['avg']<=40 and d['top20']>=15]
    print('passed',len(ok),'best',sorted(ok,key=lambda d:(-d['top20'],-d['top10'],d['avg']))[:3])
    print('frontier 17/17',sorted((d for d in metrics if d['hit']==17),key=lambda d:(d['avg'],-d['top20']))[:3])
if __name__=='__main__':main()


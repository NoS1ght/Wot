"""Apply and audit a question-relative evidence cutoff, with no fixed output cap.
Rankings may be scored on the union of high-signal anchors and adjacent turns.
"""
import argparse,json,hashlib,numpy as np
from pathlib import Path
from candidate_policy import read,save,strength,evaluate
LAB=Path(__file__).resolve().parent
def compute(st, docs, cfg, cross=None):
    q=st['initial'];order=q['mean'];ids=[r['id'] for r in order]
    dense=strength([r['score'] for r in order])
    pos={m:i for i,m in enumerate(ids)}
    docs_by_id={d['id']:d for d in docs}
    dia={tuple(map(int,d['dia_id'][1:].split(':'))):d['id'] for d in docs}
    broad=np.array(dense>=cfg['anchor'],dtype=bool)
    for i in np.flatnonzero(broad).tolist():
        s,t=map(int,docs_by_id[ids[i]]['dia_id'][1:].split(':'))
        for dt in (-1,1):
            if (s,t+dt) in dia:broad[pos[dia[s,t+dt]]]=True
    if cfg['kind']=='mean':
        scores=dense;broad[:]=True
    else:
        # Independently grounded target evidence plus contextual bridge evidence.
        R=np.zeros(len(ids))
        for i in np.flatnonzero(broad):
            m=str(ids[i]);p0,p1=cross['center'][m],cross['context'][m]
            R[i]=max(p0,.2*p0+.8*p1)
        w=cfg['dense_weight']
        scores=(1-w)*R+w*dense
    ranked=sorted(range(len(ids)),key=lambda i:(not broad[i],-scores[i],-dense[i],ids[i]))
    eligible=scores[broad]
    bg=float(np.median(eligible)) if cfg['kind']!='mean' else 0.
    threshold=bg+cfg['fraction']*(float(eligible.max())-bg)
    selected=[ids[i] for i in ranked if broad[i] and scores[i]>=threshold]
    if len(selected)<3:selected=[ids[i] for i in ranked[:3]]
    return dict(ranked=[ids[i] for i in ranked],selected=selected,threshold=threshold,n_scored=int(broad.sum()))
def run(stages,cfg,cross):
    docs={cor:read(LAB/'qwen-index'/(cor+'.docs.json')) for cor in {k.split('/')[0] for k in stages}}
    return {k:compute(st,docs[k.split('/')[0]],cfg,cross.get(k)) for k,st in stages.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--stages',required=True);p.add_argument('--cross');p.add_argument('--config');p.add_argument('--output',required=True);a=p.parse_args()
    key=lambda k:k if '/' in k else 'conv-50/'+k
    d={key(k):v for k,v in read(a.stages).items()};x={key(k):v for k,v in read(a.cross).items()} if a.cross else {}
    if a.config:
        cfg=read(a.config);save(a.output,dict(strategy_id=cfg['id'],strategy_config=cfg,implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=run(d,cfg,x)));return
    old=read('D:/LoCoMo-v3/runs/ten-qwen-original-042zi0ne/paired.json')['cases']
    assert set(d)=={key(k) for k in old}
    gs={key(k):v['gold'] for k,v in old.items()}
    results=[]
    configs=[dict(kind='mean',fraction=f,anchor=.20) for f in (.3,.4,.5)]
    if x:configs.extend(dict(kind='cross',anchor=.20,dense_weight=w,fraction=f) for w in (.2,.4,.6) for f in (.15,.25,.35,.45,.55))
    for cfg in configs:
        pred=run(d,cfg,x);m=evaluate(pred,gs);results.append(dict(config=cfg,**m,coverage=[len(set(gs[k])&set(v['selected'])) for k,v in pred.items()]))
    save(a.output,results)
    good=[v for v in results if v['avg']<=40 and v['hit']==17 and v['top20']>=15]
    print('qualifying',len(good));print(json.dumps(sorted(good,key=lambda v:(-v['top20'],-v['top10'],v['avg']))[:5],ensure_ascii=False))
if __name__=='__main__':main()

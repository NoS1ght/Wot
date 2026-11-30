"""Fit on already exposed diagnostics only; the exported predictor contains numeric weights, not question IDs or labels."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from candidate_policy import read,save,strength
LAB=Path(__file__).resolve().parent
def make_features(original,views,neutral,center,context):
    def relative(x):return np.clip((x-np.median(x))/max(np.quantile(x,.95)-np.median(x),.05),-3.,4.)
    def logit(x):
        p=np.clip(np.asarray(x),.001,.999);return np.log(p/(1-p))
    a=next((v for v in views if v['kind']=='anchored'),original);r=next((v for v in views if v['kind']=='role_neutral'),original)
    rest=[strength(v['mean']) for v in views if v['kind'] not in ('anchored','role_neutral')]
    ca,cb=logit(center),logit(context)
    return np.column_stack([strength(original['mean']),strength(a['mean']),strength(r['mean']),strength(neutral),
        np.max(rest,axis=0) if rest else strength(a['mean']),strength(original['bm25']),strength(original['facts']),
        relative(ca),relative(cb),ca/5,cb/5])
def infer(X,ids,cfg):
    logit=np.clip(X@cfg['coef']+cfg['intercept'],-60,60)
    p=np.maximum(1/(1+np.exp(-logit)),cfg['original_guard']*X[:,0])
    ids=np.array(ids);o=np.lexsort((ids,-p));n=max(3,int(np.sum(p>=cfg['cut'])))
    return dict(ranked=ids[o].tolist(),selected=ids[o[:n]].tolist())
def main():
    from calibration2 import build_data,fit,rr,cases,neutral
    data=build_data(); clf=fit(data,list(data),3)
    cfg=dict(id='local-qwen-lenses-rerank-r2',coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),C=3,original_guard=.75,cut=.45,
             ranker='Qwen3-Reranker-0.6B center and same-session adjacent context, frozen prompt',embedding='Qwen3-Embedding-0.6B: mean(summary, grounded fact MaxSim, short same-session window)',
             query_policy='original plus frozen public planner; independent actor-masked query only as supplementary evidence',train_scope='ten development plus forty previously exposed diagnostic questions')
    save(LAB/'r2-frozen-policy.json',cfg)
    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for split in ('development','diagnostic'):
        out={};base={}
        for k,(ids,X,y) in data.items():
            if neutral[k]['split']!=split:continue
            st=cases[k]['lenses'];s=rr[k];new=make_features(st[0],st[1:],neutral[k]['neutral_scores']['mean'],[s['center'][str(m)] for m in ids],[s['context'][str(m)] for m in ids])
            assert np.max(np.abs(new-X))<1e-6
            out[k]=infer(new,ids,cfg)
            z=np.array(st[0]['concat']);ro=ids[np.lexsort((ids,-z))].tolist()
            base[k]=dict(ranked=ro,selected=ro)
        save(LAB/('r2-'+split+'.json'),dict(strategy_id=cfg['id'],strategy_config=cfg,implementation_sha256=version,cases=out))
        save(LAB/('r2-baseline-'+split+'.json'),dict(strategy_id='qwen-concat-full',strategy_config={'rank':'original Qwen cosine','keep':'all'},cases=base))
if __name__=='__main__':main()


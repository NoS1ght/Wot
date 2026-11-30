"""Retrieval keys are anchored in target text. Never turn a caption or a search question into a stored user assertion."""
from pathlib import Path
import re,sys,json,os
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from local_rank import LAB,Vectors,QWEN_QUERY_PREFIX,read,save
R=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l')
def focus(q):
    # Exclusions are still part of the primary query; this secondary view avoids rewarding the excluded facet.
    p=r'\b(?:apart from|other than|besides|except for|excluding)\b'
    m=re.search(p,q,re.I)
    if not m:return q
    if m.start()>6:return q[:m.start()].strip(' ,-?')+'?'
    if ',' in q[m.end():]:return q[m.end():].split(',',1)[1].strip()
    return q
def run():
 qsets={}
 for corpus in ('conv-30','conv-50','conv-44','conv-48'):
    src=R/'perspectives/perspectives.json' if corpus in ('conv-44','conv-48') else LAB/'question-perspectives-50/perspectives.json'
    qsets[corpus]={k:x for k,x in read(src)['cases'].items() if k.startswith(corpus+'/')}
 out=LAB/'typed-evidence';out.mkdir(exist_ok=True);v=Vectors()
 for corpus,qs in qsets.items():
    docs=read(LAB/'qwen-index'/(corpus+'.docs.json'));ids=[d['id'] for d in docs];mp={d['dia_id']:d for d in docs}
    text=[];caption=[];owners=[]
    for i,d in enumerate(docs):
        sn,t=map(int,d['dia_id'][1:].split(':'))
        prior=next((mp[f'D{sn}:{j}'] for j in range(t-1,max(t-5,0),-1) if f'D{sn}:{j}' in mp and mp[f'D{sn}:{j}']['speaker']==d['speaker']),None)
        core='Current statement by '+d['speaker']+': '+d['summary']
        if prior:core+='\nEarlier statement by the same speaker: '+prior['summary']
        text.append(core)
        cap=re.search(r'\[Image caption:\s*(.*?)\]\s*$',d['raw'],re.I|re.S)
        if cap:caption.append(d['speaker']+' shared an image showing: '+cap[1]);owners.append(i)
    same=v.encode(text);cv=v.encode(caption) if caption else None
    mat=np.load(LAB/'qwen-index'/(corpus+'.npz'))
    result={}
    for k,case in qs.items():
        aux=[case['question'],focus(case['question']),*case['evidence_needs']]
        aux=list(dict.fromkeys(aux));q=v.encode([QWEN_QUERY_PREFIX+s for s in aux]).T
        f=mat['facts']@q;fact=np.full((len(ids),len(aux)),-np.inf)
        np.maximum.at(fact,mat['fact_owner'],f)
        mean=(mat['summary']@q+mat['context']@q+fact)/3
        cs=np.full(mean.shape,-1.)
        if cv is not None:cs[owners,:]=cv@q
        result[k]=dict(ids=ids,phrases=aux,mean=mean.T.tolist(),same=(same@q).T.tolist(),image=cs.T.tolist(),facts=fact.T.tolist())
    save(out/(corpus+'.json'),result);print(corpus,'docs',len(docs),'captions',len(caption),'questions',len(result),flush=True)
 v.close()
if __name__=='__main__':run()


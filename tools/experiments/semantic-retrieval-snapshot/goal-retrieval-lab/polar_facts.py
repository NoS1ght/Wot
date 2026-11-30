import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from local_rank import LAB,read,save,Vectors,QWEN_QUERY_PREFIX
from typed_views import focus
from pathlib import Path
import re,numpy as np
R=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l');v=Vectors();out={}
for corpus in ('conv-30','conv-50','conv-44','conv-48'):
    qs=read((R/'perspectives/perspectives.json') if corpus in ('conv-44','conv-48') else LAB/'question-perspectives-50/perspectives.json')['cases']
    mat=np.load(LAB/'qwen-index'/(corpus+'.npz'));fs=mat['facts'];own=mat['fact_owner']
    docs=read(LAB/'qwen-index'/(corpus+'.docs.json'));ids=[r['id'] for r in docs]
    for k,c in qs.items():
        if not k.startswith(corpus+'/'):continue
        qry=c['question'];pos=focus(qry)
        if pos==qry:continue
        excluded=re.split(r'\b(?:apart from|other than|besides|except for|excluding)\b',qry,flags=re.I)[1]
        excluded=excluded.split(',')[0].rstrip('?.!, ')
        qp,qn=v.encode([QWEN_QUERY_PREFIX+pos,QWEN_QUERY_PREFIX+excluded])
        positive,negative=fs@qp,fs@qn
        def z(x):
            return (x-np.median(x))/max(.015,np.quantile(x,.9)-np.median(x))
        signed=z(positive)-.8*np.maximum(0,z(negative))
        doc=np.full(len(ids),-np.inf);np.maximum.at(doc,own,signed)
        out[k]={'include':pos,'exclude':excluded,'ids':ids,'score':doc.tolist()}
        print(k,pos,'|',excluded,'top',np.array(ids)[np.argsort(-doc)[:5]].tolist(),flush=True)
v.close();save(LAB/'typed-evidence'/'polar-facts.json',out)


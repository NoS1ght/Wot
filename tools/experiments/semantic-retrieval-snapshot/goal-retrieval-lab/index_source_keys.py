"""Encode only local, quote-anchored retrieval hints. These representations cannot certify an answer."""
import json,time
from pathlib import Path
import numpy as np
from local_rank import LAB,read,save,Vectors,QWEN_QUERY_PREFIX
R=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l')
D=LAB/'grounded-keys-linked'
def main():
 vec=Vectors()
 for cor in ('conv-30','conv-50','conv-44','conv-48'):
    p=D/(cor+'.json');docs=read(LAB/'qwen-index'/(cor+'.docs.json'))
    if not p.exists() or len(read(p))!=len(docs):
        print('NOT READY',cor,flush=True);continue
    keydata=read(p);ids=[d['id'] for d in docs]
    qd=read((R/'perspectives/perspectives.json') if cor in ('conv-44','conv-48') else LAB/'question-perspectives-50/perspectives.json')['cases']
    target=[];facets=[];src=[]
    for d in docs:
        key=keydata[str(d['id'])]['key']
        if not key:continue
        assert key['answer'] in d['raw']
        src.append(d['id']);target.append(QWEN_QUERY_PREFIX+key['lookup'])
        facets.append(f"{d['speaker']}. {key['facet']}. {key['lookup']} Evidence: {key['answer']}")
    loc=[ids.index(i) for i in src]
    # Cache matrices separately and bind the hints to an exact physical version.
    targetv=vec.encode(target);facetv=vec.encode(facets)
    out={}
    from typed_views import focus
    for k,info in qd.items():
        if not k.startswith(cor+'/'):continue
        phrases=list(dict.fromkeys([info['question'],focus(info['question']),*info['evidence_needs']]))
        qs=vec.encode([QWEN_QUERY_PREFIX+t for t in phrases]);q2q=np.full((len(phrases),len(ids)),-1.);q2facet=q2q.copy()
        q2q[:,loc]=qs@targetv.T;q2facet[:,loc]=qs@facetv.T
        out[k]={'ids':ids,'phrases':phrases,'lookup':q2q.tolist(),'facet':q2facet.tolist()}
    save(D/(cor+'-scores.json'),out);print('ENCODED KEYS',cor,len(src),len(docs),len(out),flush=True)
 vec.close()
if __name__=='__main__':main()


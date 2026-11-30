import os,sys,re,json,argparse,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
LAB=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab')
sys.path.insert(0,str(LAB))
from local_rank import read,save,Ranking,Vectors
from round2_policy import infer,make_features
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['index','rerank','signals','submit','verify']);p.add_argument('--corpus',required=True)
 a=p.parse_args();c=a.corpus;db=R/'ingestion'/(c+'.sqlite3')
 queries={k:v for k,v in read(R/'unseen-questions.json')['cases'].items() if v['corpus']==c}
 expected=681 if c=='conv-48' else 675
 if a.mode=='index':
    # Only the source map and declared corpus size differ from the original builder.
    import types
    orig=(LAB/'local_rank.py').read_text(encoding='utf8')
    sentinel="assert n==len(mapping)=={'conv-50':568,'conv-30':369}[corpus]"
    assert orig.count(sentinel)==1
    alternative=types.ModuleType('external_indexer');alternative.__file__=str(LAB/'local_rank.py')
    exec(compile(orig.replace(sentinel,'assert n==len(mapping)=='+str(expected)),str(LAB/'local_rank.py'),'exec'),alternative.__dict__)
    alternative.CORPORA[c]=db
    vec=alternative.Vectors()
    try:alternative.build(c,vec)
    finally:vec.close()
 elif a.mode=='rerank':
    import subprocess
    subprocess.run([sys.executable,'-B',str(LAB/'rerank.py'),'--database',str(db),'--conversation',c,'--expected-count',str(expected),'--questions',*[str(v['number']) for v in queries.values()],'--batch-size','32','--output',str(R/(c+'-rerank.json'))],check=True)
 elif a.mode=='signals':
    vec=Vectors();ix=Ranking(c,vec)
    sg=read(R/'perspectives/perspectives.json')['cases']
    names=sorted({d['speaker'] for d in ix.docs},key=len,reverse=True)
    expr=r'\b(?:'+'|'.join(re.escape(x) for x in names)+r')\b'
    out={}
    for k,v in queries.items():
        q=v['question'];who={}
        def sub(m):
            name=m.group().casefold()
            return who.setdefault(name,('one person','the other person')[min(len(who),1)])
        nq=re.sub(expr,sub,q,flags=re.I)
        st=[]
        for clue in [{'kind':'original','query':q}]+sg[k]['perspectives']:
            scores=ix.scores(clue['query'])
            st.append(dict(clue,**{key:scores[key].tolist() for key in ('mean','bm25','concat','facts')}))
        out[k]=dict(ids=ix.ids.tolist(),lenses=st,neutral=ix.scores(nq)['mean'].tolist())
    save(R/(c+'-signals.json'),out);vec.close()
 elif a.mode=='submit':
    d=read(R/(c+'-signals.json'));rr=read(R/(c+'-rerank-scores.json'))
    cfg=read(LAB/'r2-frozen-policy.json')
    base=read(LAB/'r2-baseline-development.json');base['cases']={}
    cand=read(LAB/'r2-development.json');cand['cases']={}
    for k,v in d.items():
        ids=v['ids'];st=v['lenses'];rk=rr[k.split('/')[1]]
        X=make_features(st[0],st[1:],v['neutral'],[rk['center'][str(m)] for m in ids],[rk['context'][str(m)] for m in ids])
        cand['cases'][k]=infer(X,ids,cfg);order=np.array(ids)[np.lexsort((ids,-np.array(st[0]['concat'])))].tolist();base['cases'][k]=dict(ranked=order,selected=order)
    save(R/(c+'-base.json'),base);save(R/(c+'-cand.json'),cand)
 elif a.mode=='verify':
    import subprocess
    for stem,final in [('base','baseline-unseen.json'),('cand','candidate-unseen.json')]:
        one=read(R/('conv-48-'+stem+'.json'));two=read(R/('conv-44-'+stem+'.json'))
        assert one['strategy_id']==two['strategy_id'] and set(one['cases']).isdisjoint(two['cases'])
        one['cases'].update(two['cases']);save(R/final,one)
    subprocess.run([sys.executable,'-B',str(R/'gate.py'),'score-unseen','--baseline',str(R/'baseline-unseen.json'),'--candidate',str(R/'candidate-unseen.json'),'--extraction-config',str(R/'ingestion/extraction-config.json'),'--corpus-dbs',str(R/'ingestion/corpus-dbs.json')],check=True)
if __name__=='__main__':main()


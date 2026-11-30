import sys,os,subprocess
from pathlib import Path
L=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab');T=Path(__file__).resolve().parent
sys.path.insert(0,str(L));from local_rank import Ranking,Vectors,read,save,CORPORA
from round2_policy import infer,make_features
import numpy as np,re
p=read(T/'perspectives.json')['cases'];cfg=read(L/'r2-frozen-policy.json')
S={}
for k,row in p.items():
 c,n=k.split('/');file=T/(c+'-rerank.json')
 subprocess.run([sys.executable,'-B',str(L/'rerank.py'),'--conversation',c,'--questions',n,'--database',str(CORPORA[c]),'--expected-count',str(369 if c=='conv-30' else 568),'--batch-size','12','--output',str(file)],check=True)
v=Vectors()
for k,row in p.items():
 c,n=k.split('/');ix=Ranking(c,v)
 names=sorted({d['speaker'] for d in ix.docs},key=len,reverse=True);who={}
 def sub(m):return who.setdefault(m.group().casefold(),('one person','the other person')[min(len(who),1)])
 q=row['question'];nq=re.sub(r'\b(?:'+'|'.join(re.escape(x) for x in names)+r')\b',sub,q,flags=re.I)
 base=ix.scores(q);plans=[dict(**clue,**ix.scores(clue['query'])) for clue in row['perspectives']]
 rr=read(T/(c+'-rerank-scores.json'))[n];ids=ix.ids.tolist()
 X=make_features(base,plans,ix.scores(nq)['mean'],[rr['center'][str(i)] for i in ids],[rr['context'][str(i)] for i in ids])
 pred=infer(X,ids,cfg);S[k]=pred
v.close()
truth={'conv-30/13':[101],'conv-50/61':[82,84,285]}
for k,a in S.items():
 a['gold_ranks']=[a['ranked'].index(g)+1 for g in truth[k]]
 a['gold_retained']=sorted(set(truth[k])&set(a['selected']));print(k,len(a['selected']),a['gold_ranks'],a['gold_retained'],flush=True)
save(T/'final.json',S)


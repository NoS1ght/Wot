from pathlib import Path
import sys,json,hashlib,shutil,subprocess,tempfile,sqlite3
from contextlib import closing
L=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab');D=L/'chinese-sanity-v1'; O=D/'round2';O.mkdir(exist_ok=True)
sys.path.insert(0,str(L))
from local_rank import Store,Index,load_representations,Vectors,save,read,natural_fact,CACHE
import numpy as np
m=read(D/'manifest.json');mrows=m['rows']
qa=[{'question':q['question']} for q in m['questions']]
dataset={'sample_id':'zh-sanity','qa':qa,'conversation':{}}
for row in mrows:dataset['conversation'].setdefault('session_'+str(row['session']),[]).append({'speaker':row['speaker'],'dia_id':row['dia_id']})
save(O/'question-source.json',[dataset])
rows=[{'key':'zh-sanity/'+str(i),'part':'synthetic stress','question':q['question']} for i,q in enumerate(qa,1)]
save(O/'questions.json',rows)
for name in ('generate.py','prompt.txt'):shutil.copyfile(L/'known-pair-r2'/name,O/name)
spec=read(L/'question-perspectives-50/freeze.json');spec.update(question_sha256=hashlib.sha256((O/'questions.json').read_bytes()).hexdigest(),count=len(qa),max_total_input_tokens=5000)
save(O/'freeze.json',spec)
subprocess.run([sys.executable,'-B',str(O/'generate.py')],check=True)
path=O/'corpus.sqlite3'
with closing(Store(path)) as s:
 if not s.db.execute('select count(*) from messages').fetchone()[0]:
    s.db.execute('create table benchmark_sources(revision_id integer primary key,dia_id text unique, session_date text)')
    for row in mrows:
        op=dict(action='UPDATE' if row['replaces'] else 'ADD',kind=row['kind'],state=row['state'],quote=row['raw'],text=row['summary'],search_terms=row['terms'],facts=row['facts'])
        if row['replaces']:op['target_id']=row['replaces']
        if row['start']:op.update(event_start=row['start'],event_end=row['start'])
        receipt,_=s.commit('会话'+str(row['session']),row['raw'],[op])
        assert receipt[-1]['id']==row['id']
        with s.db:s.db.execute('insert into benchmark_sources values(?,?,?)',(row['id'],row['dia_id'],row['start']))
 ix=Index(s);ix.sync(False);reps=load_representations(s.db,[r['id'] for r in ix.rows],quotes=False)
 active={r['id'] for r in ix.rows}
 by={r['id']:r for r in ix.rows}
 dpos={r['dia_id']:r for r in mrows if r['id'] in active}
 docs=[]
 for r in mrows:
    i=r['id']
    if i not in active:continue
    sn,tn=map(int,r['dia_id'][1:].split(':'));ps=[f"Target turn by {r['speaker']}: {r['summary']}"]
    for dx,label in [(-1,'Previous'),(1,'Following')]:
        a=dpos.get(f'D{sn}:{tn+dx}')
        if a:ps.append(f"{label} turn by {a['speaker']}: {a['summary']}")
    docs.append(dict(id=i,session=r['session'],dia_id=r['dia_id'],speaker=r['speaker'],summary=r['summary'],raw=r['raw'],concat=by[i]['index_text'],context='\n'.join(ps),original_turn=r['speaker']+': '+r['raw'],facts=[natural_fact(f,r['speaker']) for f in reps[i]['facts']]))
save(CACHE/'zh-sanity.docs.json',docs)
vec=Vectors()
try:
 arrays={k:vec.encode(x[k] for x in docs) for k in ('concat','summary','context','original_turn')}
 facts=[];own=[]
 for j,x in enumerate(docs):
    f=x['facts'] or [x['summary']];facts.extend(f);own.extend([j]*len(f))
 arrays['facts']=vec.encode(facts); arrays['fact_owner']=np.array(own); arrays['model_tag']=np.array(vec.tag)
 np.savez(CACHE/'zh-sanity.npz',**arrays)
finally:vec.close()
subprocess.run([sys.executable,'-B',str(O/'rerank_visible.py'),'--dataset',str(O/'question-source.json'),'--database',str(path),'--conversation','zh-sanity','--questions',*[str(i) for i in range(1,len(qa)+1)],'--expected-count',str(len(docs)),'--batch-size','8','--output',str(O/'rerank.json')],check=True)
from round2_policy import make_features,infer
from local_rank import Ranking
import re
v=Vectors();ix=Ranking('zh-sanity',v);rr=read(O/'rerank-scores.json');views=read(O/'perspectives.json')['cases'];cou=read(L/'r2-frozen-policy.json');out={}
for n,q in enumerate(qa,1):
    text=q['question'];idq='zh-sanity/'+str(n);ids=ix.ids.tolist();r=rr[str(n)];base=ix.scores(text)
    perspectives=[dict(**cl,**ix.scores(cl['query'])) for cl in views[idq]['perspectives']]
    names=sorted({a['speaker'] for a in docs},key=len,reverse=True);who={}
    def sub(match):return who.setdefault(match.group().casefold(),('one person','the other person')[min(len(who),1)])
    nq=re.sub(r'\b(?:'+'|'.join(re.escape(x) for x in names)+r')\b',sub,text,flags=re.I)
    X=make_features(base,perspectives,ix.scores(nq)['mean'],[r['center'][str(i)] for i in ids],[r['context'][str(i)] for i in ids])
    record=infer(X,ids,cou);gold=m['questions'][n-1]['gold'];record['hits']=sorted(set(gold)&set(record['selected']));record['gold']=gold;out[idq]=record
v.close();save(O/'result.json',out)
print('CHINESE above cutoff',sum(len(c['hits']) for c in out.values()),'/',sum(len(c['gold']) for c in out.values()),'items',sum(len(c['selected']) for c in out.values()),flush=True)


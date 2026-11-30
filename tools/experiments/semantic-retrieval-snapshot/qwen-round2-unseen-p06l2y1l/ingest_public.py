"""Create isolated benchmark source databases under a capped, resumable public-turn import.
The extractor receives a single five-turn slice. Official QA, observations and answers never enter a request.
"""
import argparse, ast, hashlib, json, os, re, sqlite3, sys, threading, time
from pathlib import Path
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from urllib.parse import urlsplit
import requests
from dotenv import dotenv_values
sys.path.insert(0,str(Path.cwd()))
from v3.src.backend.models import decode_object
from v3.src.backend.store import Store
base=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l')
archive=Path(os.environ['LOCALAPPDATA'])/'LoCoMo-v3/runs'
old=archive/'sample-3_jsyuc0/run_eval.py'
tree=ast.parse(old.read_text(encoding='utf-8'));prompt=next(n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='instruction' for t in n.targets) and isinstance(n.value,ast.Constant))
def digest(x):return hashlib.sha256(x.encode('utf-8')).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf-8');tmp.replace(p)
out=base/'ingestion';out.mkdir(exist_ok=True)
data=read(archive/'20261121-133135/locomo10.json')
settings={**dotenv_values(Path('.env')),**os.environ}
endpoint=settings['MANAGER_BASE_URL'].rstrip('/')
model=settings['MANAGER_MODEL'].strip()
assert (urlsplit(endpoint).scheme,urlsplit(endpoint).hostname)==('https','api.deepseek.com') and model=='deepseek-flash'
spec=dict(model=model,prompt_or_code_sha256=digest(prompt),source_policy='session blocks of five turns, actual speaker, session timestamp, raw text and available image caption only; no answers, annotations, observations or QA; exact quote validation; no extraction fallback',index_policy='shared database per conversation, one physical episode per turn; same source/summary/facts for baseline and candidate',generation='temperature 0, thinking disabled, max output 2300 per attempt',original_source_model_snapshot='unavailable',caps=dict(input_tokens=210000,output_tokens=350000,requests=360))
if (out/'extraction-config.json').exists():assert read(out/'extraction-config.json')==spec
else:save(out/'extraction-config.json',spec)
target=read(base/'manifest.json')['selected_unseen_conversations']
def blocks(corpus):
    c=next(x['conversation'] for x in data if x['sample_id']==corpus)
    for session,turns in c.items():
        if not re.fullmatch(r'session_\d+',session):continue
        stamp=datetime.strptime(c[session+'_date_time'],'%I:%M %p on %d %B, %Y').isoformat()
        texts=[dict(id=m['dia_id'],speaker=m['speaker'],date=stamp,text=m['text']+(' [Image caption: '+m['blip_caption']+']' if m.get('blip_caption') else '')) for m in turns]
        for i in range(0,len(texts),5):yield (corpus,session,i,texts[i:i+5])
def filename(c,s,i):return out/(c+'-'+s+'-'+str(i)+'.json')
def messages(rows,err):
    m=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(rows,ensure_ascii=False))]
    if err:m.append(dict(role='user',content='Return all turns again. Correct this validation error: '+err+'; copy quotes exactly from the target turn.'))
    return m
def validate(data,rows):
    values=decode_object(data)['items'];raw={m['id']:m['text'] for m in rows}
    if len(values)!=len(raw) or {x['id'] for x in values}!=set(raw):raise ValueError('missing or repeated turn id')
    for x in values:
        if not isinstance(x['summary'],str) or not x['summary'].strip():raise ValueError('empty summary')
        if not isinstance(x['terms'],list) or not all(isinstance(t,str) for t in x['terms']):raise ValueError('invalid terms')
        if not isinstance(x['facts'],list):raise ValueError('invalid facts')
        for f in x['facts']:
            if not all(isinstance(f.get(k),str) and f[k].strip() for k in ('subject','relation','object','quote')) or f['quote'] not in raw[x['id']]:
                raise ValueError('ungrounded fact on turn '+x['id'])
    return values
lock=threading.RLock();halt=threading.Event();ledger=out/'usage.json'
entries=read(ledger) if ledger.exists() else []
def start_call(key,est):
    with lock:
        if halt.is_set():raise RuntimeError('stopped at prior error')
        tot_in=sum(r['input'] for r in entries);tot_out=sum(r['output'] for r in entries)
        if len(entries)>=360 or tot_in+est>210000 or tot_out+2300>350000:
            halt.set();raise RuntimeError('overall token/request cap reached')
        rec=dict(key=key,input=est,output=2300,status='reserved');entries.append(rec);save(ledger,entries);return rec
def record(rec,usage):
    with lock:
        assert usage['prompt_tokens']<=rec['input'] and usage['completion_tokens']<=rec['output']
        rec.update(input=usage['prompt_tokens'],output=usage['completion_tokens'],status='charged');save(ledger,entries)
def extract(job):
    c,s,i,rows=job;p=filename(c,s,i);sig=digest(json.dumps([spec,rows],ensure_ascii=False,sort_keys=True))
    if p.is_file():
        assert read(p)['signature']==sig
        return
    previous=sum(x['key']==p.stem for x in entries)
    err=('An earlier attempt had an ungrounded quote. Do not shorten, paraphrase or correct text inside quote. '
         'For every fact copy a complete sentence or the complete exact target text as its quote. '
         'If a fact cannot be attributed to those exact words omit that fact only.' if previous else '')
    for attempt in range(3):
        msgs=messages(rows,err);est=sum(len(m['content'].encode())+8 for m in msgs)+128
        rec=start_call(p.stem,est)
        try:
            res=requests.post(endpoint+'/chat/completions',headers={'Authorization':'Bearer '+settings['MANAGER_API_KEY']},json=dict(model=model,messages=msgs,temperature=0,thinking={'type':'disabled'},stream=False,max_tokens=2300,response_format={'type':'json_object'}),timeout=(12,150),allow_redirects=False)
            if res.status_code!=200:raise RuntimeError('manager HTTP '+str(res.status_code))
            body=res.json();record(rec,body['usage'])
        except Exception:
            halt.set();raise
        try:result=validate(body['choices'][0]['message']['content'],rows)
        except (TypeError,ValueError,KeyError,IndexError) as e:
            err=str(e)[:180]
            if attempt==2:
                # Other verified slices are useful even if a single slice needs a dedicated repair.
                print('UNRESOLVED',p.stem,err,flush=True)
                return
        else:
            save(p,dict(signature=sig,reported_model=body['model'],items=result))
            return
def make_db(c):
    jobs=list(blocks(c));miss=[j for j in jobs if not filename(*j[:3]).exists()]
    if miss:raise ValueError(f'{c} missing {len(miss)} extracted batches')
    dest=out/(c+'.sqlite3')
    if dest.exists():return
    temp=out/(c+'.staging-'+str(os.getpid())+'.sqlite3')
    with closing(Store(temp,out/(c+'.logs.sqlite3'))) as st:
        st.db.execute('CREATE TABLE benchmark_sources(revision_id INTEGER PRIMARY KEY,dia_id TEXT UNIQUE,session_date TEXT)')
        for job in jobs:
            rows=job[3];by={x['id']:x for x in read(filename(*job[:3]))['items']}
            for row in rows:
                x=by[row['id']];d=row['date'][:10]
                op=dict(action='ADD',kind='episode',text=(d+' | '+row['speaker']+' | '+x['summary'])[:1200],quote=row['text'],event_start=d,event_end=d,facts=x['facts'],search_terms=list(dict.fromkeys([row['speaker'],*x['terms']])))
                receipts,_=st.commit(job[1],row['text'],[op]);mid=receipts[-1]['id']
                with st.db:
                    st.db.execute('insert into benchmark_sources values(?,?,?)',(mid,row['id'],row['date']))
                    at=(datetime.fromisoformat(row['date'])+timedelta(microseconds=int(row['id'].split(':')[-1]))).isoformat()+'+00:00'
                    st.db.execute('update memories set created_at=? where id=?',(at,mid))
                    st.db.execute('update messages set created_at=? where id=(select message_id from sources where memory_id=?)',(at,mid))
        assert st.db.execute('select count(*) from benchmark_sources').fetchone()[0]==sum(len(j[3]) for j in jobs)
        assert st.db.execute('pragma integrity_check').fetchone()[0]=='ok' and not st.db.execute('pragma foreign_key_check').fetchall()
    temp.replace(dest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','pilot','build']);args=p.parse_args()
    if args.mode=='prepare':print('FROZEN',spec);sys.exit(0)
    if not (base/'questions-unlocked.json').exists():raise RuntimeError('independent gate is closed')
    jobs=[j for c in target for j in blocks(c)]
    if args.mode=='pilot':jobs=[jobs[0]]
    with ThreadPoolExecutor(4) as pool:
        for n,_ in enumerate(pool.map(extract,jobs),1):
            if n%20==0:print('CHECKPOINT',n,'/',len(jobs),flush=True)
    print('USAGE',len(entries),sum(x['input'] for x in entries),sum(x['output'] for x in entries),flush=True)
    if args.mode=='build':
        for c in target:make_db(c)
        save(out/'corpus-dbs.json',{c:str(out/(c+'.sqlite3')) for c in target})


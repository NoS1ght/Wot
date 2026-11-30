"""Supplementary evidence screening on the six already frozen blind-audit questions.
Uses a bounded public-data manager call after retrieval, separately from the frozen retrieval gate.
"""
from pathlib import Path
import json,sys,time,hashlib
from urllib.parse import urlsplit
from unittest.mock import patch
R=Path(__file__).resolve().parent;L=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab')
sys.path.insert(0,str(L));sys.path.insert(0,str(Path.cwd()))
from linked_review import judge
from v3.src.backend.models import Client,config
from v3.src.backend.evidence_filter import batches
def rd(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8');t.replace(p)
client=Client(config());assert urlsplit(client.settings['MANAGER_BASE_URL']).hostname=='api.deepseek.com' and client.settings['MANAGER_MODEL']=='deepseek-flash'
o=R/'brief-screen';o.mkdir(exist_ok=True)
q=rd(R/'unseen-questions.json')['cases']
keys=rd(R/'blind-audit/protocol.json')['keys'];cor=sys.argv[1]
docs={x['id']:x for x in rd(L/'qwen-index'/(cor+'.docs.json'))}
cand=rd(R/(cor+'-cand.json'))['cases']
usage=rd(o/'usage.json') if (o/'usage.json').exists() else []
real=client.session.post
def budget(url,*args,**kwargs):
 body=kwargs['json'];body.update(max_tokens=1600,thinking={'type':'disabled'},response_format={'type':'json_object'})
 est=sum(len(m['content'].encode('utf-8')) for m in body['messages'])+128
 if (len(usage)>=18 or sum(i['in'] for i in usage)+est>35000 or sum(i['out'] for i in usage)+1600>18000):
    raise RuntimeError('supplementary audit budget exhausted')
 rec={'case':key,'in':est,'out':1600,'status':'reserved'};usage.append(rec);save(o/'usage.json',usage)
 response=real(url,*args,**kwargs);response.raise_for_status();u=response.json()['usage'];rec.update({'in':u['prompt_tokens'],'out':u['completion_tokens'],'status':'charged'});save(o/'usage.json',usage);return response
with patch.object(client.session,'post',side_effect=budget):
 for key in keys:
    if not key.startswith(cor+'/'):continue
    path=o/(key.replace('/','-')+'.json')
    if path.exists():continue
    selected=cand[key]['selected']
    cards=[dict(id=i,source=docs[i]['dia_id'],speaker=docs[i]['speaker'],date=docs[i]['date'],summary=docs[i]['summary'],facts=docs[i]['facts']) for i in selected]
    trials=[];ts=time.monotonic()
    for batch in batches(cards,20,12000):
        try:tests=judge(client,q[key]['question'],batch)
        except (ValueError,RuntimeError) as e:
            tests={'approved':[r['id'] for r in batch],'status':'invalid_or_unavailable_keep','error_type':type(e).__name__}
        trials.append(tests)
    approved=set(i for t in trials for i in t['approved']);sent=[m for m in selected if m in approved]
    result={'case':key,'n':len(selected),'sent':sent,'batches':trials,'seconds':time.monotonic()-ts,'gate_independent':True}
    save(path,result);print(key,'kept',len(sent),'of',len(selected),'seconds',round(result['seconds'],2),flush=True)


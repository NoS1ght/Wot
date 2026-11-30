"""Run the frozen question-only perspective experiment; no corpus, labels or answers are read."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from datetime import timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values

OUT=Path(__file__).resolve().parent
CFG={**dotenv_values(Path.cwd()/'.env'),**os.environ}
BASE=CFG['MANAGER_BASE_URL'].rstrip('/')
assert (urlsplit(BASE).scheme,urlsplit(BASE).hostname)==('https','api.deepseek.com')
KEY=CFG['MANAGER_API_KEY']
MODEL=CFG['MANAGER_MODEL']
assert MODEL=='deepseek-flash'
load=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    temp.replace(p)
spec=load(OUT/'freeze.json')
assert sha(OUT/'questions.json')==spec['question_sha256'] and sha(OUT/'prompt.txt')==spec['prompt_sha256']
qs=load(OUT/'questions.json')
system=(OUT/'prompt.txt').read_text(encoding='utf-8')
ledger_path=OUT/'usage.json'
usage=load(ledger_path) if ledger_path.exists() else []
completed={}
for batchno,offset in enumerate(range(0,len(qs),spec['batch_size']),1):
    path=OUT/f'batch-{batchno:02}.json'
    batch=qs[offset:offset+spec['batch_size']]
    if path.exists():
        stored=load(path);completed.update(stored);continue
    user=json.dumps([{'id':i+1,'question':v['question']} for i,v in enumerate(batch)],ensure_ascii=False,separators=(',',':'))
    body={'model':MODEL,'messages':[{'role':'system','content':system},{'role':'user','content':user}],
          'thinking':{'type':'disabled'},'temperature':0,'max_tokens':spec['max_output_tokens_per_request'],
          'response_format':{'type':'json_object'},'stream':False}
    for attempt in range(2):
        budgeted=sum(rec.get('prompt_tokens',rec['input_allowance']) for rec in usage)
        allowance=len(system.encode('utf-8'))+len(user.encode('utf-8'))+128
        if budgeted+allowance>spec['max_total_input_tokens']:raise RuntimeError('Input budget exhausted.')
        rec={'batch':batchno,'attempt':attempt+1,'input_allowance':allowance,'requested_model':MODEL}
        usage.append(rec);save(ledger_path,usage)
        t=time.monotonic()
        resp=requests.post(BASE+'/chat/completions',headers={'Authorization':'Bearer '+KEY},json=body,
                           timeout=(12,95),allow_redirects=False)
        rec.update(status=resp.status_code,utc=resp.headers.get('Date'),seconds=round(time.monotonic()-t,2))
        if resp.status_code!=200:
            try: rec['error_code']=resp.json().get('error',{}).get('code')
            except ValueError: pass
            save(ledger_path,usage)
            raise RuntimeError(f"Provider HTTP {resp.status_code}: {rec.get('error_code')}")
        answer=resp.json()
        ru=answer['usage']
        rec.update(actual_model=answer.get('model'),request_id=answer.get('id'),usage=ru,prompt_tokens=ru['prompt_tokens'],completion_tokens=ru['completion_tokens'])
        if 'cost' in ru:
            rec['provider_reported_cost']=ru['cost']
        when=parsedate_to_datetime(rec['utc']).astimezone(timezone.utc)
        peak=when.weekday()<5 and (1<=when.hour<4 or 6<=when.hour<10)
        hit=ru.get('prompt_cache_hit_tokens',ru.get('prompt_tokens_details',{}).get('cached_tokens',0))
        miss=ru.get('prompt_cache_miss_tokens',ru['prompt_tokens']-hit)
        assert hit+miss==ru['prompt_tokens']
        ratio=2 if peak else 1
        rec.update(cache_hit_tokens=hit,cache_miss_tokens=miss,tariff='peak' if peak else 'off-peak',
                   list_price_usd=(hit*.003+miss*.15+ru['completion_tokens']*.6)*ratio/1e6)
        save(ledger_path,usage)
        try:
            result=json.loads(answer['choices'][0]['message']['content'])['items']
            assert isinstance(result,list) and len(result)==len(batch)
            by_id={row['id']:row for row in result};assert set(by_id)==set(range(1,len(batch)+1))
            stored={}
            for i,inp in enumerate(batch,1):
                row=by_id[i];views=row['perspectives'];needs=row['evidence_needs']
                assert isinstance(views,list) and 1<=len(views)<=3 and isinstance(needs,list) and 1<=len(needs)<=3
                kinds=[x['kind'] for x in views];assert kinds[0]=='anchored' and len(set(kinds))==len(kinds) and set(kinds)<={'anchored','role_neutral','subproblem'}
                assert all(isinstance(x['query'],str) and x['query'].strip() for x in views)
                assert len({x['query'].casefold().strip() for x in views})==len(views)
                assert all(isinstance(x,str) and x.strip() for x in needs)
                stored[inp['key']]=dict(**inp,perspectives=views,evidence_needs=needs)
            break
        except (ValueError,TypeError,KeyError,AssertionError) as exc:
            rec['validation_failed']=type(exc).__name__;save(ledger_path,usage)
            if attempt==1:raise
    save(path,stored);completed.update(stored)
    print('BATCH',batchno,len(stored),rec['actual_model'],rec['prompt_tokens'],rec['completion_tokens'],flush=True)
assert len(completed)==len(qs)==spec['count']
totals={k:sum(r.get(k,0) for r in usage) for k in ('prompt_tokens','completion_tokens','cache_hit_tokens','cache_miss_tokens','list_price_usd')}
assert totals['prompt_tokens']<=20000
save(OUT/'perspectives.json',{'freeze':spec,'generator':MODEL,'usage_totals':totals,'cases':completed})
save(OUT/'cost.json',{'rate_source':'https://api-docs.deepseek.com/quick_start/pricing/','currency':'USD',
    'uncached_input_per_million_offpeak':.15,'cached_input_per_million_offpeak':.003,'output_per_million_offpeak':.6,
    'peak_multiplier':2,'totals':totals,'provider_supplied_call_cost':all('provider_reported_cost' in r for r in usage),
    'basis':'API metered tokens and time-of-day list price; excludes any account-specific credit/discount.'})
print('COMPLETE',len(completed),totals,flush=True)

"""Bounded end-of-pipeline replay on the two old regression examples, no new retrieval tuning."""
import sys,json,time,os
from pathlib import Path
from urllib.parse import urlsplit
sys.path.insert(0,str(Path.cwd()))
from v3.src.backend.models import Client,config
from v3.src.backend.evidence_filter import select_evidence
from unittest.mock import patch
R=Path('D:/LoCoMo-v3/runs'); dst=R/'goal-retrieval-lab/known-pair-r2'; prior=R/'evidence-screen-_87c45ym'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
result=read(dst/'final.json');qs={i['key']:i['question'] for i in read(dst/'questions.json')}
client=Client(config()); assert urlsplit(client.settings['MANAGER_BASE_URL']).hostname=='api.deepseek.com' and client.settings['MANAGER_MODEL']=='deepseek-flash'
actual=client.session.post;usage=[]
def limited(url,*args,**kw):
    assert len(usage)<4
    kw['json']['max_tokens']=1200
    kw['json']['thinking']={'type':'disabled'}
    kw['json']['response_format']={'type':'json_object'}
    assert sum(x.get('completion_tokens',6000) for x in usage)+kw['json']['max_tokens']<=24000
    ans=actual(url,*args,**kw);ans.raise_for_status();usage.append(ans.json()['usage']);return ans
records={}
with patch.object(client.session,'post',side_effect=limited):
    for k,c in result.items():
        rows=read(prior/(k.replace('/','-')+'.json'))
        by={int(mid):(item,doc) for mid,(item,doc) in rows}
        cards={m:by[m] for m in c['selected']}
        t=time.monotonic()
        got,audit=select_evidence(client,[qs[k]],cards,mode='llm')
        records[k]={'n':len(cards),'approved':sorted(got),'status':audit['status'],'seconds':round(time.monotonic()-t,2),'judgments':audit}
        print(k,len(cards),sorted(got),audit['status'],records[k]['seconds'],flush=True)
        (dst/'live-small-screen-no-thinking.json').write_text(json.dumps({'cases':records,'usage':usage},ensure_ascii=False,indent=1),encoding='utf8')


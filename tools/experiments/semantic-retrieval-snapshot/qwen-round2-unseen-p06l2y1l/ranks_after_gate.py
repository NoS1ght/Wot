import json
from pathlib import Path
R=Path(__file__).resolve().parent
rd=lambda name:json.loads((R/name).read_text(encoding='utf8'))
a=rd('unseen-result.json');qs=rd('unseen-questions.json')['cases'];sub=rd('candidate-unseen.json')['cases'];b=rd('baseline-unseen.json')['cases']
import sqlite3
from contextlib import closing
maps={}
for cor,p in rd('ingestion/corpus-dbs.json').items():
    with closing(sqlite3.connect(Path(p).as_uri()+'?mode=ro',uri=True)) as db:maps[cor]={i:v for i,v in db.execute('SELECT revision_id,dia_id FROM benchmark_sources')}
def norm(x):
 pre,post=x.split(':');return pre+':'+str(int(post))
rows=[]
for case in a['cases']:
 k=case['key'];c=k.split('/')[0];mp=maps[c];gold=case['gold']
 ro=[norm(mp[m]) for m in sub[k]['ranked']];orig=[norm(mp[m]) for m in b[k]['ranked']]
 rows.append(dict(key=k,question=qs[k]['question'],raw_gold=gold,baseline_ranks=[orig.index(g)+1 for g in gold],new_ranks=[ro.index(g)+1 for g in gold],sent_count=len(sub[k]['selected']),lost=case['candidate']['missed']))
(R/'case-ranks.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding='utf8')
print('Cases with truncation losses',len([r for r in rows if r['lost']]))


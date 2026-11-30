"""Rebuild and rank the frozen Chinese synthetic set in an isolated temporary database."""
import os,sys,hashlib,json,tempfile
from pathlib import Path
from contextlib import closing
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
LAB=HERE.parent
sys.path.insert(0,str(LAB))
import local_rank as lr
from fusion_trial import compute
from v3.src.backend.retrieval import Index,cutoff,QWEN_QUERY_PREFIX
from v3.src.backend.store import Store
from v3.src.backend.representations import load_representations
import requests
import numpy as np
assert hashlib.sha256((HERE/'manifest.json').read_bytes()).hexdigest()=='bf4f5cd2c7be5d927c5b35a2d9b9a3c83d72cc199ff72889c689b46729f5d45f'
m=lr.read(HERE/'manifest.json');records={r['id']:r for r in m['rows']}
cfg=lr.read(LAB/'frozen-rule.json');assert cfg['id']=='qwen-role-threeview-relative040-v1' and cfg['kind']=='mean' and cfg['fraction']==.4
def result_rows(ids,scores):
    return [{'id':int(ids[j]),'dia_id':records[int(ids[j])]['dia_id'],'score':float(scores[j])} for j in np.lexsort((ids,-scores))]
def run():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp,closing(Store(Path(tmp)/'corpus.sqlite3')) as s:
        for mid,r in records.items():
            op=dict(action='UPDATE' if r['replaces'] else 'ADD',kind=r['kind'],state=r['state'],quote=r['raw'],text=r['summary'],search_terms=r['terms'],facts=r['facts'])
            if r['replaces']:op['target_id']=r['replaces']
            if r['start']:op.update(event_start=r['start'],event_end=r['start'])
            receipts,_=s.commit('会话'+str(r['session']),r['raw'],[op])
            assert receipts[-1]['id']==mid,receipts
        ix=Index(s);ix.sync(False)
        docs=sorted(ix.rows,key=lambda x:x['id']);ids=np.array([d['id'] for d in docs]);assert len(ids)==47 and 1 not in ids
        reps=load_representations(s.db,ids.tolist(),quotes=False)
        active={records[int(i)]['dia_id']:records[int(i)] for i in ids}
        targets=[records[int(mid)] for mid in ids]
        texts={'concat':[r['index_text'] for r in docs],'summary':[r['text'] for r in docs],'context':[],'facts':[]}
        owners=[]
        for j,r in enumerate(targets):
            sess,turn=map(int,r['dia_id'][1:].split(':'));center=f"Target turn by {r['speaker']}: {r['summary']}";parts=[center]
            for offset,caption in [(-1,'Previous turn'),(1,'Following turn')]:
                adj=active.get(f'D{sess}:{turn+offset}')
                if adj:parts.append(caption+' by '+adj['speaker']+': '+adj['summary'])
            texts['context'].append('\n'.join(parts))
            fact_text=[lr.natural_fact(f,r['speaker']) for f in reps[r['id']]['facts']] or [r['summary']]
            owners.extend([j]*len(fact_text));texts['facts'].extend(fact_text)
        vec=lr.Vectors()
        try:
            mat={k:vec.encode(v) for k,v in texts.items()}
            inputq=[(x['id'],x['question']) for x in m['questions']]
            qs=vec.encode([QWEN_QUERY_PREFIX+q for _,q in inputq]);pred={}
            for (k,q),v in zip(inputq,qs):
                score={name:arr@v for name,arr in mat.items()}
                facts=np.full(len(ids),-np.inf);np.maximum.at(facts,np.array(owners),score['facts'])
                score['facts']=facts
                score['mean']=(score['summary']+score['context']+score['facts'])/3
                order={name:result_rows(ids,val) for name,val in score.items()}
                def use(vals):return compute({'initial':{'mean':vals}},targets,cfg)
                prefix,why=cutoff([r['score'] for r in order['concat']])
                n=max(3,prefix)
                pred[k]=dict(question=q,channels=order,controls={
                    'current':dict(ranked=[r['id'] for r in order['concat']],selected=[r['id'] for r in order['concat'][:n]],reason=why),
                    'concat040':use(order['concat']), 'threeview040':use(order['mean'])})
        finally:vec.close()
    return pred
with patch.object(requests.sessions.Session,'request',side_effect=AssertionError('offline validation tried network')):
    pred=run()
lr.save(HERE/'rankings.json',pred)
res={'fixture_sha256':hashlib.sha256((HERE/'manifest.json').read_bytes()).hexdigest(),'rules':cfg,'metrics':{},'cases':{}}
for case in m['questions']:
    k=case['id'];gs=case['gold'];out=res['cases'][k]={'question':case['question'],'task':case['task'],'gold':gs,'methods':{}}
    for method,p in pred[k]['controls'].items():
        picked=p['selected'];hit=[i for i in gs if i in picked];ranks=[p['ranked'].index(i)+1 for i in gs]
        out['methods'][method]={'ranks':ranks,'selected':picked,'hit':hit,'missing':[g for g in gs if g not in picked]}
for method in list(res['cases']['q1']['methods']):
    allcases=list(res['cases'].values());eligible=[c for c in allcases if c['gold']]
    n=len(allcases);g=sum(len(c['gold']) for c in eligible);hits=sum(len(c['methods'][method]['hit']) for c in eligible)
    sent=sum(len(c['methods'][method]['selected']) for c in allcases)
    rs=[r for c in eligible for r in c['methods'][method]['ranks']]
    res['metrics'][method]=dict(questions=n,answerable=len(eligible),gold=g,gold_hit=hits,recall=hits/g,sent=sent,mean_sent=sent/n,labeled_micro_precision=hits/sent,complete=sum(len(c['gold'])==len(c['methods'][method]['hit']) for c in eligible),top10=sum(r<=10 for r in rs),top20=sum(r<=20 for r in rs),MRR=float(np.mean([1/min(c['methods'][method]['ranks']) for c in eligible])),no_gold_selected=len(allcases[-1]['methods'][method]['selected']))
lr.save(HERE/'report.json',res)
print(res['metrics'])
for k,c in res['cases'].items():
    print(k,c['gold'],[(n,o['ranks'],len(o['selected']),o['missing']) for n,o in c['methods'].items()])


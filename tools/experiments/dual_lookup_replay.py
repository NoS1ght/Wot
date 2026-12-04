"""Offline, source-ID-scored dual lookup replay on the four local LoCoMo corpora."""
import argparse
from collections import defaultdict,Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

import numpy as np


from v3.src.backend.retrieval import QWEN_QUERY_PREFIX,QWEN_MODEL,encoder,curve_cutoff,merge_query_scores


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=1),encoding='utf-8')
    tmp.replace(path)


def norm(text):
    return ' '.join(text.casefold().split())


def rewrite_library(roots, questions):
    found=defaultdict(set)
    def add(q,query,priority,path):
        if isinstance(query,str) and query.strip() and norm(query)!=norm(q):
            found[q].add((priority,query.strip(),str(path)))
    def walk(v,path):
        if isinstance(v,list):
            for row in v:
                if isinstance(row,(dict,list)):walk(row,path)
        elif isinstance(v,dict):
            q=v.get('question',v.get('input',v.get('original')))
            if isinstance(q,str) and q in questions:
                plans=v.get('query_plans',v.get('plans',[]))
                if isinstance(plans,list) and len(plans)==1 and isinstance(plans[0],dict):add(q,plans[0].get('query'),0,path)
                steps=v.get('steps') or []
                if isinstance(v.get('models'),dict):
                    steps=v['models'].get('qwen',{}).get('steps',[]) or steps
                if isinstance(steps,list):
                    for s in steps:
                        if isinstance(s,dict) and '改写' in str(s.get('phase','')):add(q,s.get('query'),0,path)
                if path.name=='perspectives.json':
                    for s in v.get('perspectives',[]):
                        if isinstance(s,dict) and s.get('kind')=='anchored':add(q,s.get('query'),1,path)
                if v.get('rewrite'):add(q,v['rewrite'],2,path)
            for k,w in v.items():
                if isinstance(w,(dict,list)) and k not in ('scoring','distribution','messages','gold','facts','ranked'):
                    walk(w,path)
    for root in roots:
        for path in sorted(root.rglob('*.json')):
            if path.name=='locomo10.json':continue
            try:walk(read(path),path)
            except (ValueError,UnicodeError):continue
        for path in sorted(root.rglob('*.sqlite3')):
            if 'log' not in path.name:continue
            try:
                with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)) as db:
                    for raw, in db.execute('SELECT trace FROM turn_context'):walk(json.loads(raw),path)
            except sqlite3.Error:continue
    return found


def aggregate(rows,field):
    counts=[r[field] for r in rows]; hits=sum(x['hits'] for x in counts);gold=sum(r['gold'] for r in rows)
    kept=sum(x['count'] for x in counts)
    return dict(questions=len(rows),gold=gold,hits=hits,recall=hits/gold if gold else None,
                precision=hits/kept if kept else None,read=kept,average_read=kept/len(rows) if rows else 0,
                complete=sum(x['hits']==r['gold'] for x,r in zip(counts,rows)))

def screen_archived_plan(client, docs, candidates, weak, question, wording):
    from v3.src.backend.evidence_filter import select_evidence
    cards = {}
    for mid in candidates:
        doc = docs[mid]
        packet = dict(summary=doc['summary'], facts=doc['facts'])
        if mid in weak:
            packet['weak_candidate'] = True
        cards[mid] = (dict(text=doc['summary']), packet)
    keep, audit = select_evidence(client, [dict(question=question, query=wording)], cards, mode='fast')
    return [mid for mid in candidates if mid in keep], audit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--screen-plans',action='store_true',help='Replay the local screener for all archived manager rewrites')
    args=parser.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    base=Path('D:/LoCoMo-v3');roots=[Path(os.environ['LOCALAPPDATA'])/'LoCoMo-v3/runs',base/'runs']
    dbs=roots[1]/'goal-retrieval-lab/qwen-index'
    dataset=read(roots[0]/'20261121-133135/locomo10.json')
    corpora={c['sample_id']:c['qa'] for c in dataset if (dbs/(c['sample_id']+'.npz')).exists()}
    qs={x['question'] for qa in corpora.values() for x in qa}
    lib=rewrite_library(roots,qs)
    rewrites={q:dict(zip(('priority','text','source'),min(v))) for q,v in lib.items()}
    dump(out/'query-rewrites.json',rewrites)
    variants={q:sorted({v[1] for v in values}) for q,values in lib.items()}
    for q in qs-rewrites.keys():
        rewrites[q]=dict(priority=4,text=q,source='original only; no archived rewrite')
    print('rewrite inventory',dict(Counter(x['priority'] for x in rewrites.values())),flush=True)
    import torch
    torch.set_num_threads(2)
    model=None
    results=[]
    variant_results=[]
    screening=[]
    if args.screen_plans:
        from v3.src.backend.models import Client
        client=Client(dict(WOT_RELEVANCE_PROVIDER='local',LOCAL_RELEVANCE_BASE_URL='http://127.0.0.1:8529/v1'))
    for cid,qa in corpora.items():
        with np.load(dbs/(cid+'.npz')) as data:
            mat=data['concat'];tag=str(data['model_tag'])
        docs=read(dbs/(cid+'.docs.json'))
        by_id={d['id']:d for d in docs}
        ids=[d['id'] for d in docs]
        dia={d['id']:re.sub(r':0+(?=\d)',':',d['dia_id']) for d in docs}
        alltext=list(dict.fromkeys(t for q in qa for t in [q['question'],*variants.get(q['question'],())]))
        scores={}
        cache=out.parent/'locomo-gap-20261205-final'/(cid+'-cosines.npz')
        if cache.is_file():
            with np.load(cache) as prior:
                if np.array_equal(prior['memory_ids'],ids) and list(prior['dia_ids'])==[d['dia_id'] for d in docs]:
                    scores.update({qa[int(i)]['question']:v for i,v in zip(prior['qa_indices'],prior['scores'])})
        needed=[t for t in alltext if t not in scores]
        embeddings={}
        with closing(sqlite3.connect((dbs/'texts.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
            for text in needed:
                key=hashlib.sha256((tag+'\n'+QWEN_QUERY_PREFIX+text).encode()).hexdigest()
                v=db.execute('select vector from vectors where h=?',(key,)).fetchone()
                if v:embeddings[text]=np.frombuffer(v[0],dtype='float32')
        missing=[x for x in needed if x not in embeddings]
        if missing:
            if model is None:model=encoder(QWEN_MODEL,str(base/'models/Qwen--Qwen3-Embedding-0.6B'))
            v=model.encode([QWEN_QUERY_PREFIX+x for x in missing],normalize_embeddings=True,batch_size=12,show_progress_bar=False)
            embeddings.update(zip(missing,v))
        if needed:
            matrix=mat@np.stack([embeddings[t] for t in needed]).T
            scores.update(zip(needed,matrix.T))
        for i,q in enumerate(qa):
            text=q['question'];rw=rewrites[text]
            lanes=[(s,dict(zip(ids,map(float,scores[s])))) for s in dict.fromkeys([text,rw['text']])]
            o,r=merge_query_scores(ids,lanes,curve_cutoff,.4)
            raw=sorted(ids,key=lambda k:(-lanes[0][1][k],k));k=min(len(ids),max(3,curve_cutoff([lanes[0][1][x] for x in raw])[0]))
            g={re.sub(r':0+(?=\d)',':',x.strip()) for x in q.get('evidence',[])}
            def stats(selected):return dict(count=len(selected),hits=len(g & {dia[x] for x in selected}))
            results.append(dict(corpus=cid,index=i,category=q['category'],gold=len(g),rewrite_source=rw['priority'],
                original=stats(raw[:k]),single_floor=stats(r['lanes'][0]['effective_ids'] or raw[:3]),union=stats(o),
                effective=r['effective_count'],added=len(set(o)-set(raw[:k])),fallback=bool(r['fallback_ids'])))
            if args.screen_plans and rw['priority']==0 and q['category']!=5 and g:
                final,audit=screen_archived_plan(client,by_id,o,r['fallback_ids'],text,rw['text'])
                screening.append(dict(corpus=cid,index=i,question=text,gold=sorted(g),
                                      retrieved=stats(o),selected=stats(final),sent_ids=final,
                                      batch_status=[b['status'] for b in audit['batches']],
                                      filter_status=audit['status'],filter_ms=audit['elapsed_ms']))
                dump(out/'locomo-plan-screen.json',screening)
            for other in variants.get(text,()):
                selected,_=merge_query_scores(ids,[(text,lanes[0][1]),(other,dict(zip(ids,map(float,scores[other]))))],curve_cutoff,.4)
                variant_results.append(dict(corpus=cid,index=i,category=q['category'],gold=len(g),rewrite=other,
                                            original=stats(raw[:k]),union=stats(selected)))
        print('ranked',cid,len(qa),flush=True)
    dump(out/'locomo-questions.json',results)
    dump(out/'archived-variants.json',variant_results)
    tagged=[x for x in results if x['category']!=5 and x['gold']]
    groups=dict(all_tagged=tagged,archived_rewrites=[x for x in tagged if x['rewrite_source']<3],
                recorded_plan=[x for x in tagged if x['rewrite_source']==0],
                recorded_perspective=[x for x in tagged if x['rewrite_source']==1],
                original_only=[x for x in tagged if x['rewrite_source']==4],
                holdout=[x for x in tagged if x['corpus'] in ('conv-44','conv-48')])
    summary={k:{f:aggregate(v,f) for f in ('original','single_floor','union')} for k,v in groups.items()}
    dump(out/'locomo-summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))
    if args.screen_plans:
        client.session.close()


if __name__=='__main__':main()

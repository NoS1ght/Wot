"""Replay each accessible desktop query scope against its historical primary score distribution."""
import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np

from v3.src.backend.evidence import arrange,ordinary_fact_query
from v3.src.backend.evidence_filter import select_evidence
from v3.src.backend.models import Client
from v3.src.backend.retrieval import QWEN_MODEL,QWEN_QUERY_PREFIX,encoder,curve_cutoff,merge_query_scores
from v3.src.backend.representations import load_representations


def ro(p):
    db=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    return closing(db)


def save(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf-8');tmp.replace(p)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--screen',action='store_true')
    args=ap.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    root=Path(r'D:\develop\Agentproject\study\知识表示');runtime=root/'v3/runtime'
    sources=[('desktop',runtime/'logs/turns.sqlite3',runtime/'data/live.sqlite3')]
    sources.extend(('trial-'+p.parent.parent.name,p,root/'Wot/v3/runtime/data/live.sqlite3')
                   for p in (Path(os.environ['LOCALAPPDATA'])/'Wot/Trial').glob('*/logs/turns.sqlite3'))
    sources.extend(('worktree-'+p.parents[3].name,p,p.parents[1]/'data/live.sqlite3') for p in Path('D:/develop/Agentproject/codex/worktree').glob('*/v3/runtime/logs/turns.sqlite3'))
    collect={};duplicate=Counter();excluded=[];totals={};todo=[]
    for origin,logs,data in sources:
        if not logs.is_file() or not data.is_file():continue
        with ro(logs) as l,ro(data) as db:
            totals[origin]=l.execute('select count(*) from turns').fetchone()[0]
            for turn,raw in l.execute('select turn_id,trace from turn_context order by turn_id'):
                t=json.loads(raw);rid=t.get('request_id') or f'{origin}/{turn}';tag=f'{origin}/{turn}'
                if rid in collect:duplicate[origin]+=1;continue
                collect[rid]=True
                items={x['id']:x for x in t.get('intent_items',[]) if 'id' in x}
                qs=[q for q in t.get('query_plans',[]) if not q.get('invalid') and q['intent_id'] in items and ordinary_fact_query(q,items)]
                if not qs:excluded.append((tag,'无独立普通事实查询'));continue
                tasks=[]
                for q in qs:
                    key=q['intent_id'];steps=[s for s in (t.get('retrieval') or {}).get('steps',[]) if s.get('intent_id',key)==key]
                    if not steps or steps[0]['outcome'].get('scoring',{}).get('scoring_profile') not in ('dense-cosine',None):
                        excluded.append((tag+'/'+key,'无首查余弦分布'));continue
                    if not steps[0]['outcome'].get('scoring'):excluded.append((tag+'/'+key,'无首查评分'));continue
                    initial=steps[0];rewrite=q.get('query') or initial['query']
                    tasks.append((q,initial,steps,rewrite))
                if tasks:todo.append((origin,turn,data,t,tasks))
    texts=list(dict.fromkeys(s for _,_,_,_,tasks in todo for q,initial,steps,rw in tasks for s in (initial['query'],rw)))
    import torch
    torch.set_num_threads(2)
    model=encoder(QWEN_MODEL,'D:/LoCoMo-v3/models/Qwen--Qwen3-Embedding-0.6B')
    mat=model.encode([QWEN_QUERY_PREFIX+s for s in texts],batch_size=8,normalize_embeddings=True,show_progress_bar=False)
    vec=dict(zip(texts,mat))
    sums=[]
    client=Client(dict(WOT_RELEVANCE_PROVIDER='local',LOCAL_RELEVANCE_BASE_URL='http://127.0.0.1:8529/v1',
                LOCAL_RELEVANCE_EXE=r'E:\dvelop\tools\llama-b12986-vulkan\llama-server.exe',
                LOCAL_RELEVANCE_GGUF=r'E:\dvelop\models\Qwen3.5-9B-Q4_K_M\Qwen3.5-9B-Q4_K_M.gguf'))
    with closing(client.session):
        for origin,turn,data,t,tasks in todo:
            row=dict(origin=origin,turn=turn,queries=[],old_candidates=len(t.get('candidate_ids',[])),
                old_selected=t.get('selected_ids',[]),old_review_ms=[c['http_ms'] for c in t.get('model_calls',[]) if c.get('stage')=='补查决策' and 'http_ms' in c],
                old_filter_ms=(t.get('evidence_filter') or {}).get('elapsed_ms'))
            eligible={};strong=set();questions=[];groups={};plans={};replay_steps=[]
            with ro(data) as db:
                memories={r['id']:dict(r) for r in db.execute("""select m.* from memories m join readable_revisions v on v.id=m.id
                    where m.active and (m.expires_at is null or julianday(m.expires_at)>julianday('now'))""")}
                embed={i:np.frombuffer(v,dtype='float32') for i,v in db.execute("select memory_id,vector from embeddings where model=?",(QWEN_MODEL,))}
                for q,initial,steps,rw in tasks:
                    sc=initial['outcome']['scoring']
                    orig=initial['query'];a={d['id']:d['cosine'] for d in sc.get('distribution',[])}
                    if sc.get('candidates')!=len(a) or set(a)-memories.keys():
                        excluded.append((f"{origin}/{turn}/{q['intent_id']}",'原快照缺失或当前权限已失效'));continue
                    lanes=[(orig,a)];rebuilt=0
                    if a and ' '.join(orig.casefold().split())!=' '.join(rw.casefold().split()):
                        alt=next((s for s in steps if s['query']==rw),{})
                        b={d['id']:d['cosine'] for d in alt.get('outcome',{}).get('scoring',{}).get('distribution',[]) if d['id'] in a}
                        missing=a.keys()-b.keys()
                        if any(i not in embed or abs(float(embed[i]@vec[orig])-a[i])>.003 for i in missing):
                            excluded.append((f"{origin}/{turn}/{q['intent_id']}",'未保存改写分且当前向量不能复现原排名'));continue
                        for i in missing:b[i]=float(embed[i]@vec[rw])
                        rebuilt=len(missing);lanes.append((rw,b))
                    kept,r=merge_query_scores(list(a),lanes,curve_cutoff,.4)
                    exact=set(initial['outcome'].get('exact_ids',[])) & memories.keys()
                    strengths={d['id']:d['strength'] for d in r['distribution']}
                    hit_ids=sorted(set(kept)|exact,key=lambda i:(i not in exact,-strengths.get(i,0),i))
                    eligible.update(dict.fromkeys(hit_ids));strong.update(exact)
                    key=q['intent_id'];plans[key]=q['plan'];groups[key]=set(hit_ids)
                    outcome=dict(initial['outcome'],hits=hit_ids,exact_ids=sorted(exact),scoring=r)
                    # JSON archives store dictionary keys as strings; the runtime uses integer IDs.
                    outcome['matched_facts']={int(i):v for i,v in outcome.get('matched_facts',{}).items() if int(i) in exact}
                    replay_steps.append(dict(initial,intent_id=key,outcome=outcome))
                    strong.update(set(kept)-set(r['fallback_ids']))
                    fields=('entities','requested_fields','filters','filter_basis','time_constraints','view','operation','completeness')
                    questions.append(dict(question=orig,query=rw,plan={k:q['plan'][k] for k in fields if k in q['plan']},
                                          **({'evidence_need':q['evidence_need']} if q.get('evidence_need') else {})))
                    row['queries'].append(dict(id=q['intent_id'],sizes=[len(l['effective_ids']) for l in r['lanes']],
                        effective=r['effective_count'],kept=kept,weak=r['fallback_ids'],exact=sorted(exact),rebuilt=rebuilt))
                if not questions:continue
                row['candidates']=list(eligible);row['weak']=sorted(set(eligible)-strong)
                if args.screen and eligible:
                    reps=load_representations(db,sorted(eligible),quotes=False)
                    packets={}
                    for mid in eligible:
                        item=memories[mid];packet=dict(label='M'+str(mid))
                        facts=[{k:v for k,v in f.items() if k not in ('message_id','offset','relation_id','original_relation')} for f in reps[mid]['facts']]
                        if facts:packet['facts']=facts
                        if not facts or item['kind']=='episode':packet['summary']=item['text']
                        if item['state']=='plan':packet['state']='plan'
                        if item['kind']=='episode':
                            timing=db.execute('select time_kind,certainty from memory_times where memory_id=?',(mid,)).fetchone()
                            if timing:packet.update({k:v for k,v in zip(('time_kind','certainty'),timing) if v!='unknown'})
                            for k in ('event_start','event_end'):
                                if item[k]:packet[k]=item[k]
                        if mid in row['weak']:packet['weak_candidate']=True
                        packets[mid]=(item,packet)
                    ordered,_=arrange(packets,groups,plans,replay_steps,len)
                    packets={item['id']:packets[item['id']] for item,_ in ordered}
                    row['candidates']=list(packets)
                    keep,audit=select_evidence(client,questions,packets,mode='fast')
                    row.update(selected=[i for i in packets if i in keep],filter_ms=audit['elapsed_ms'],status=audit['status'],
                        filter_batches=len(audit['batches']),attempts=[b.get('attempts') for b in audit['batches']])
                elif not eligible:row.update(selected=[],filter_ms=0,status='empty',filter_batches=0)
            sums.append(row);print(origin,turn,len(eligible),row.get('selected'),row.get('filter_ms'),flush=True)
            save(out/'desktop.json',dict(logs=totals,duplicates=duplicate,excluded=excluded,turns=sums))
if __name__=='__main__':main()

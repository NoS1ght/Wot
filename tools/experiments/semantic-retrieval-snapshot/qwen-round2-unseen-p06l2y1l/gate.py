"""Round 2 stage controller. Does not call a model or ingest a conversation."""
import json, sys, re, sqlite3, argparse, hashlib, statistics
from contextlib import closing
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=Path('D:/LoCoMo-v3/runs/qwen-retrieval-validation-1n9140ia')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def require(x,msg):
    if not x:raise ValueError(msg)
def save(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def lock(path,x):
    if path.exists():require(read(path)==x,f'Frozen run conflict: {path.name}');return
    with path.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def sig(x):
    require(x.get('strategy_id'),'strategy_id required')
    return canonical({k:x.get(k) for k in ('strategy_id','strategy_config','implementation_sha256')})
def norm(v):
    m=re.fullmatch(r'D(\d+):(\d+)',str(v).strip(),re.I)
    require(m,f'invalid dialogue label {v!r}')
    return f'D{int(m[1])}:{int(m[2])}'
def spec(items):return {i['corpus']+'/'+str(i['number']):i for i in items}
def source_maps(paths,corpora,*,complete=False):
    out={}
    for cor,path in paths.items():
        with closing(sqlite3.connect(Path(path).as_uri()+'?mode=ro',uri=True)) as db:
            pairs=[(int(i),norm(d)) for i,d in db.execute('SELECT b.revision_id,b.dia_id FROM benchmark_sources b JOIN memories m ON b.revision_id=m.id WHERE m.active=1')]
            out[cor]=dict(pairs)
            require(len(out[cor])==len(set(out[cor].values()))==len(pairs),'duplicate source map')
            if complete:
                refs={norm(row['dia_id']) for k,v in corpora[cor]['conversation'].items() if re.fullmatch('session_\\d+',k) for row in v}
                require(set(out[cor].values())==refs,'external source map does not cover all original turns')
    return out
def idset(vals,table,eligible):
    require(isinstance(vals,list),'IDs must be a list');ans=[]
    for x in vals:
        if type(x) is int:d=table[x]
        elif isinstance(x,str) and re.fullmatch('M\\d+',x):d=table[int(x[1:])]
        else:d=norm(x)
        require(d in eligible,f'memory outside registered corpus: {d}')
        ans.append(d)
    require(len(ans)==len(set(ans)),'nonunique IDs')
    return ans
def measurement(base,cand,keys,maps,convs):
    require(set(base['cases'])==set(cand['cases'])==set(keys),'submission case set differs')
    out=[]
    for key,k in keys.items():
        cor=k['corpus'];q=convs[cor]['qa'][k['qa_index']];ids=maps[cor];valid=set(ids.values())
        for label,c in [('b',base),('c',cand)]:
            item=c['cases'][key];rank=idset(item['ranked'],ids,valid);sent=idset(item['selected'],ids,valid)
            if label=='b':
                require(set(rank)==set(sent)==valid,'baseline all-send required')
                b=(rank,sent)
            else:ca=(rank,sent)
        # join gold only after ID sets and strategies have been committed
        raw=q.get('evidence',[]);g=set(norm(i) for i in raw)
        require(g<=valid,'unmapped gold / index coverage problem')
        row={'key':key,'corpus':cor,'category':q['category'],'gold':sorted(g)}
        for name,(rank,sent) in [('baseline',b),('candidate',ca)]:
            row[name]={'size':len(sent),'hits':sorted(set(sent)&g),'missed':sorted(g-set(sent)),'head':{str(n):sorted(set(rank[:n])&g) for n in (5,10,20,50)}}
        row['matched_budget']={'k':len(ca[1]),'baseline_hits':sorted(set(b[0][:len(ca[1])])&g),'candidate_hits':row['candidate']['hits']}
        out.append(row)
    return out
def aggregate(rows):
    lab=[i for i in rows if i['gold']];g=sum(len(x['gold']) for x in lab)
    out={'questions':len(rows),'labeled':len(lab),'gold':g}
    ratio=lambda num,den:num/den if den else None
    for a in ('baseline','candidate'):
        hits=sum(len(i[a]['hits']) for i in lab);sizes=[i[a]['size'] for i in rows]
        k={str(n):{'hits':sum(len(i[a]['head'][str(n)]) for i in lab),'recall':ratio(sum(len(i[a]['head'][str(n)]) for i in lab),g),'label_precision':ratio(sum(len(i[a]['head'][str(n)]) for i in lab),len(lab)*n)} for n in (5,10,20,50)}
        out[a]={'hits':hits,'recall':ratio(hits,g),'final_label_precision':ratio(hits,sum(i[a]['size'] for i in lab)),'mean_size':statistics.mean(sizes),'median_size':statistics.median(sizes),'max_size':max(sizes),'total_size':sum(sizes),'fully_covered_count':sum(not i[a]['missed'] for i in lab),'macro_complete':ratio(sum(not i[a]['missed'] for i in lab),len(lab)),'head':k}
    out['equal_k_baseline_hits']=sum(len(i['matched_budget']['baseline_hits']) for i in lab)
    return out
def conditions(summary,stage):
    c=summary['candidate'];b=summary['baseline'];c20=c['head']['20'];b20=b['head']['20']
    chk={'size':c['mean_size']<=40}
    if stage=='development':
        chk.update(all17=c['hits']==summary['gold']==17,top20_plus_one=c20['hits']>=b20['hits']+1)
    else:
        chk.update(recall=c['recall'] is not None and c['recall']>=.90,top20_recall=c20['recall'] is not None and c20['recall']-b20['recall']>=.05-1e-12,top20_precision=c20['label_precision'] is not None and c20['label_precision']>b20['label_precision'])
    return chk
def run():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd',required=True)
    sp.add_parser('status')
    w=sp.add_parser('open-questions')
    for k in ('baseline-dev','candidate-dev','baseline-diagnostic','candidate-diagnostic','extraction-config'):w.add_argument('--'+k,required=True)
    g=sp.add_parser('score-unseen')
    for k in ('baseline','candidate','corpus-dbs','extraction-config'):g.add_argument('--'+k,required=True)
    a=p.parse_args();mf=read(ROOT/'manifest.json')
    require(sha(ROOT/'sealed40.json')==mf['sealed40_sha256'] and sha(mf['dataset_file'])==mf['dataset_sha256'],'dataset or frozen questions changed')
    if a.cmd=='status':
        print('question_gate:',(ROOT/'questions-unlocked.json').exists(),'score_gate:',(ROOT/'score-lock.json').exists());return
    raw=read(mf['dataset_file']);corpus={c['sample_id']:c for c in raw}
    extract=read(a.extraction_config)
    require(isinstance(extract,dict) and all(extract.get(k) for k in ('model','prompt_or_code_sha256','source_policy','index_policy')),'freeze extraction recipe/model, source policy, and index policy before opening')
    if a.cmd=='open-questions':
        prior=read(OLD/'manifest.json');dbs=source_maps(prior['base_corpora'],corpus);frozen=None;reports={}
        for stage,keys,bp,cp in [('development',read(OLD/'dev.json')['cases'],a.baseline_dev,a.candidate_dev),('exposed_diagnostic',spec(read(OLD/'heldout40.json')['cases']),a.baseline_diagnostic,a.candidate_diagnostic)]:
            b,c=read(bp),read(cp)
            identity={'baseline_hash':sig(b),'candidate_hash':sig(c),'extraction_hash':canonical(extract),'sealed':mf['sealed40_sha256'],'evaluator':sha(__file__)}
            if frozen is not None:require(frozen==identity,'strategy changed across gates')
            frozen=identity;s=aggregate(measurement(b,c,keys,dbs,corpus));gates=conditions(s,stage);reports[stage]={'summary':s,'conditions':gates,'baseline_hash':canonical(b),'candidate_hash':canonical(c)}
            if not all(gates.values()):print(stage,'FAILED; new holdout remains sealed',gates);return
        lock(ROOT/'questions-unlocked.json',{'configuration':frozen,'inputs':reports})
        cases=spec(read(ROOT/'sealed40.json')['cases']);questions={}
        for k,i in cases.items():
            q=corpus[i['corpus']]['qa'][i['qa_index']]['question']
            require(hashlib.sha256(q.encode()).hexdigest()==i['question_sha256'],'question changed')
            questions[k]={**i,'question':q}
        save(ROOT/'unseen-questions.json',{'cases':questions})
        print('unsealed question-only file',ROOT/'unseen-questions.json');return
    frozen=read(ROOT/'questions-unlocked.json')['configuration'];b,c=read(a.baseline),read(a.candidate)
    identity={'baseline_hash':sig(b),'candidate_hash':sig(c),'extraction_hash':canonical(extract),'sealed':mf['sealed40_sha256'],'evaluator':sha(__file__)}
    require(identity==frozen,'second-round strategy or extraction differs from frozen version')
    paths=read(a.corpus_dbs);require(set(paths)==set(mf['selected_unseen_conversations']),'new corpus ID mismatch');maps=source_maps(paths,corpus,complete=True)
    keys=spec(read(ROOT/'sealed40.json')['cases'])
    require(set(b['cases'])==set(c['cases'])==set(keys),'incomplete unseen submissions')
    # Validate every final list and full baseline before locking and opening any new evidence labels.
    for key,i in keys.items():
        tb=maps[i['corpus']];eligible=set(tb.values())
        for arm,x in [('b',b),('c',c)]:
            for field in ('ranked','selected'):
                seq=idset(x['cases'][key][field],tb,eligible)
                if arm=='b':require(set(seq)==eligible,'baseline not complete')
    lock(ROOT/'score-lock.json',{'configuration':frozen,'baseline':canonical(b),'candidate':canonical(c),'maps':canonical(maps),'db_hashes':{k:sha(v) for k,v in paths.items()}})
    rows=measurement(b,c,keys,maps,corpus);overall=aggregate(rows);gate=conditions(overall,'unseen')
    result={'passed':all(gate.values()),'gates':gate,'summary':overall,'by_corpus':{k:aggregate([r for r in rows if r['corpus']==k]) for k in paths},'by_category':{str(k):aggregate([r for r in rows if r['category']==k]) for k in sorted({r['category'] for r in rows})},'no_gold':[r['key'] for r in rows if not r['gold']],'cases':rows}
    save(ROOT/'unseen-result.json',result)
    print('unseen',result['passed'],gate)
if __name__=='__main__':run()


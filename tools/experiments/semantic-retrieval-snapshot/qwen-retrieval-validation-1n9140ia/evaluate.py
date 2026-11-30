"""Offline evaluator. Inputs are rankings and final memory IDs, never model answer strings."""
import argparse,collections,hashlib,json,math,os,random,re,sqlite3,statistics
from pathlib import Path
from contextlib import closing
ROOT=Path(__file__).resolve().parent
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def norm(d):
    match=re.fullmatch(r'D(\d+):(\d+)',str(d).strip(),re.I)
    if not match:raise ValueError(f'Unsupported dialogue evidence ID: {d!r}')
    return f'D{int(match[1])}:{int(match[2])}'
def check(test,msg):
    if not test:raise ValueError(msg)
def ratio(x,y):return x/y if y else None
def avg(vals):return statistics.mean(vals) if vals else None
def config_id(x):return digest({k:x.get(k) for k in ('strategy_id','strategy_config','implementation_sha256')})
def read_manifest():
    m=rd(ROOT/'manifest.json')
    for key,v in m['frozen_sha256'].items():check(sha(ROOT/key)==v,f'Sealed file changed: {key}')
    check(sha(m['dataset_file'])==m['dataset_sha256'],'Dataset fingerprint mismatch')
    return m
def audit_report(path,split):
    r=rd(path);check(r['manifest_sha256']==sha(ROOT/'manifest.json') and r['split']==split and r['passed'],'Prior gate did not pass')
    check(r.get('evaluator_sha256')==sha(Path(__file__)),'Evaluator revision differs')
    check(Path(path).resolve().parent==(ROOT/'evaluations').resolve(),'Prior gate report outside this validation area')
    return r
def lock(path,obj):
    if path.exists():check(rd(path)==obj,'Holdout already frozen for a different candidate, dataset, or run');return
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def score(args):
    m=read_manifest()
    base=rd(args.baseline);cand=rd(args.candidate)
    for x in (base,cand):check(bool(x.get('strategy_id')),'strategy_id required')
    check(config_id(base)!=config_id(cand),'baseline and candidate must be separately identified')
    ids=rd(ROOT/'dev.json')['cases'] if args.split=='dev' else {f"{v['corpus']}/{v['number']}":v for v in rd(ROOT/'heldout40.json')['cases']}
    for x in (base,cand):check(set(x['cases'])==set(ids),'Case set mismatch; missing/extra cases')
    if args.split=='heldout':
        fg=ROOT/'holdout-freeze.json';check(fg.exists(),'Run open-holdout with a passing dev report first')
        freeze=rd(fg);check(freeze=={'base_config':config_id(base),'candidate_config':config_id(cand),'manifest':sha(ROOT/'manifest.json')},'Strategy/config differs from frozen dev winner')
    sets={}; corpus_maps={}
    for corpus,dbf in m['base_corpora'].items():
        with closing(sqlite3.connect(Path(dbf).as_uri()+'?mode=ro',uri=True)) as db:
            by_id={int(i):norm(d) for i,d in db.execute('SELECT b.revision_id,b.dia_id FROM benchmark_sources b JOIN memories m ON m.id=b.revision_id WHERE m.active=1')}
            corpus_maps[corpus]=by_id;sets[corpus]=set(by_id.values())
            check(len(sets[corpus])==len(by_id),'Ambiguous revision mapping')
    def decoded(xs,corpus):
        check(isinstance(xs,list),'ranked/selected must be an array')
        ans=[]
        for x in xs:
            if type(x) is int: d=corpus_maps[corpus][x]
            elif isinstance(x,str) and re.fullmatch(r'M\d+',x): d=corpus_maps[corpus][int(x[1:])]
            else:d=norm(x)
            check(d in sets[corpus],f'{corpus} has no active {d}');ans.append(d)
        check(len(set(ans))==len(ans),'Duplicate IDs in ranking/final context')
        return ans
    unmatched={}; qinputs={}
    for key,spec in ids.items():
        corpus=spec['corpus']
        arms={p:{k:decoded(x['cases'][key][k],corpus) for k in ('ranked','selected')} for p,x in [('baseline',base),('candidate',cand)]}
        check(set(arms['baseline']['selected'])==sets[corpus],f'{key}: baseline must actually send all eligible memories')
        check(set(arms['baseline']['ranked'])==sets[corpus],f'{key}: baseline needs complete ranking')
        qinputs[key]=arms
    if args.split=='heldout':
        lock(ROOT/'holdout-score-freeze.json',{'manifest':sha(ROOT/'manifest.json'),'base_submission':digest(base),'candidate_submission':digest(cand)})
    # Join reference evidence only after all paired model outputs have been submitted and validated.
    cv={c['sample_id']:c['qa'] for c in rd(m['dataset_file']) if c['sample_id'] in m['base_corpora']}
    cases=[]
    for key,spec in ids.items():
        corpus=spec['corpus'];q=cv[corpus][spec['qa_index']]
        gold=list(dict.fromkeys(norm(e) for e in q.get('evidence',[])))
        row={'key':key,'corpus':corpus,'category':q['category'],'gold':gold,'mapped_gold':sorted(set(gold)&sets[corpus]),'arms':{}}
        for arm,which in qinputs[key].items():
            rank=which['ranked'];selected=which['selected'];sent=set(selected)
            out={'size':len(sent),'hit_ids':[e for e in gold if e in sent],'missed_ids':[e for e in gold if e not in sent],'head':{}}
            for n in (5,10,20,50):
                out['head'][str(n)]=[e for e in gold if e in rank[:n]]
            row['arms'][arm]=out
        n=len(row['arms']['candidate']['hit_ids']);k=len(qinputs[key]['candidate']['selected'])
        row['matched_budget']={'k':k,'candidate_final_hits':n,'baseline_top_same_k_hits':len(set(gold)&set(qinputs[key]['baseline']['ranked'][:k]))}
        cases.append(row)
    def agg(recs):
        labeled=[i for i in recs if i['gold']]; total=sum(len(i['gold']) for i in labeled); n=len(labeled)
        result={'n':len(recs),'labeled_n':n,'n_without_gold':len(recs)-n,'annotated':total,'unmapped':sum(len(i['gold'])-len(i['mapped_gold']) for i in labeled)}
        for name in ['baseline','candidate']:
            c=[i['arms'][name] for i in labeled]; cnt=sum(len(x['hit_ids']) for x in c);sl=[i['arms'][name]['size'] for i in recs]
            allh=sum(len(x['arms'][name]['hit_ids'])==len(x['gold']) for x in labeled)
            a={'mean_selected':avg(sl),'total_selected':sum(sl),'median_selected':statistics.median(sl) if sl else None,'max_selected':max(sl,default=None),'empty_selected':sum(v==0 for v in sl),'hits':cnt,'micro_R':ratio(cnt,total),'micro_label_P':ratio(cnt,sum(i['size'] for i in c)),'macro_R':avg([len(i['arms'][name]['hit_ids'])/len(i['gold']) for i in labeled]),'macro_label_P':avg([len(i['hit_ids'])/max(i['size'],1) for i in c]),'complete_questions':allh,'complete_rate':ratio(allh,n),'head':{}}
            for k in [5,10,20,50]:
                hit=sum(len(i['head'][str(k)]) for i in c);a['head'][str(k)]={'hits':hit,'micro_R':ratio(hit,total),'micro_label_P':ratio(hit,k*n),'all_hit_questions':sum(len(i['arms'][name]['head'][str(k)])==len(i['gold']) for i in labeled)}
            result[name]=a
        h=sum(i['matched_budget']['baseline_top_same_k_hits'] for i in labeled);u=result['candidate']['hits'];d=sum(i['matched_budget']['k'] for i in labeled)
        result['at_candidate_final_count']={'candidate_hits':u,'baseline_hits':h,'candidate_micro_R':ratio(u,total),'baseline_micro_R':ratio(h,total),'candidate_micro_label_P':ratio(u,d),'baseline_micro_label_P':ratio(h,d)}
        result['retention_vs_all']=ratio(result['candidate']['hits'],result['baseline']['hits'])
        return result
    summary=agg(cases); b=summary['baseline']; c=summary['candidate']; hp=c['head']['20']; bp=b['head']['20']
    check(summary['unmapped']==0,'Official annotated IDs absent from indexed corpora; evaluate data coverage first')
    gates={'avg_selected_at_most_40':c['mean_selected']<=40}
    if args.split=='dev':
        check(summary['annotated']==17 and b['hits']==17,'Development expected 17/17 for the all-send baseline')
        gates.update(all_17_preserved=c['hits']==17,top20_min_one_more=hp['hits']>=bp['hits']+1)
    else:
        gates.update(micro_gold_recall_at_least_90=c['micro_R']>=.90,top20_r_gain_5pp=hp['micro_R']-bp['micro_R']>=.05-1e-12,top20_p_improved=hp['micro_label_P']>bp['micro_label_P'])
    subsets={i:agg([c for c in cases if c['corpus']==i]) for i in sorted(set(c['corpus'] for c in cases))}
    categories={str(i):agg([c for c in cases if c['category']==i]) for i in sorted(set(c['category'] for c in cases))}
    result={'split':args.split,'passed':all(gates.values()),'gate_details':gates,'manifest_sha256':sha(ROOT/'manifest.json'),'evaluator_sha256':sha(__file__),'baseline_id':base['strategy_id'],'candidate_id':cand['strategy_id'],'base_config':config_id(base),'candidate_config':config_id(cand),'summary':summary,'by_corpus':subsets,'by_category':categories,'without_gold':[c['key'] for c in cases if not c['gold']],'cases':cases,'baseline_submission_digest':digest(base),'candidate_submission_digest':digest(cand)}
    dest=ROOT/'evaluations';dest.mkdir(exist_ok=True);target=dest/(args.split+'-'+digest(result)[:16]+'.json');save(target,result);print(result['passed'],gates,str(target))
def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('score');p.add_argument('--split',choices=['dev','heldout'],required=True);p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True)
    p=sub.add_parser('open-holdout');p.add_argument('--dev-report',required=True)
    p=sub.add_parser('open-transfer');p.add_argument('--heldout-report',required=True)
    args=parser.parse_args()
    if args.action=='score':score(args);return
    m=read_manifest()
    if args.action=='open-holdout':
        old=audit_report(args.dev_report,'dev');lock(ROOT/'holdout-freeze.json',{'base_config':old['base_config'],'candidate_config':old['candidate_config'],'manifest':sha(ROOT/'manifest.json')})
        spec=rd(ROOT/'heldout40.json')['cases']
    else:
        old=audit_report(args.heldout_report,'heldout');f=rd(ROOT/'holdout-freeze.json');check(f['candidate_config']==old['candidate_config'] and f['base_config']==old['base_config'],'Frozen strategy differs')
        rng=random.Random(m['transfer']['seed']); chosen=rng.sample(m['transfer']['eligible_ids'],2)
        # Select whole dialogues first, then 10 answerable questions apiece. Do not inspect answers or support IDs when sampling.
        cv={c['sample_id']:c['qa'] for c in rd(m['dataset_file']) if c['sample_id'] in chosen};spec=[]
        for corpus in chosen:
            qs=cv[corpus]
            eligible=[i for i,q in enumerate(qs) if q['category'] in (1,2,3,4)]
            picked=[];used=set()
            def take(pool,count):
                pool=list(pool);rng.shuffle(pool)
                for i in pool:
                    if len(picked)>=count:break
                    normalized=' '.join(re.findall('[a-z0-9]+',qs[i]['question'].lower()))
                    if i not in picked and normalized not in used:picked.append(i);used.add(normalized)
            for cat,qcount in ((1,3),(2,3),(3,1),(4,3)):
                take([i for i in eligible if qs[i]['category']==cat],len(picked)+qcount)
            take(eligible,10);check(len(picked)==10,'Insufficient transfer questions')
            spec.extend(dict(corpus=corpus,number=i+1,qa_index=i,category=qs[i]['category']) for i in sorted(picked))
    need={v['corpus'] for v in spec}
    data={c['sample_id']:c['qa'] for c in rd(m['dataset_file']) if c['sample_id'] in need}
    dataout={}
    for item in spec:
        q=data[item['corpus']][item['qa_index']]['question']
        if 'question_sha256' in item:check(hashlib.sha256(q.encode()).hexdigest()==item['question_sha256'],'Question changed')
        dataout[f"{item['corpus']}/{item['number']}"]={**item,'question':q}
    target=ROOT/('holdout-questions.json' if args.action=='open-holdout' else 'transfer-questions.json');save(target,{'cases':dataout});print(target)
if __name__=='__main__':main()


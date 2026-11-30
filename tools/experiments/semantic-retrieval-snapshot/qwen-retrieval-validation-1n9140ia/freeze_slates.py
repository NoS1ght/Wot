import json,hashlib,random,re,os,difflib,collections,shutil
from pathlib import Path
out=Path(__file__).resolve().parent; archived=Path(os.environ['LOCALAPPDATA'])/'LoCoMo-v3/runs'; exp=out.parent
rd=lambda p:json.loads(p.read_text(encoding='utf-8'))
def wr(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dataset=archived/'20261121-133135/locomo10.json'
corpora={x['sample_id']:x for x in rd(dataset)}
wanted=('conv-30','conv-50')
meta={k:{i+1:dict(question=q['question'],category=q['category'],has_evidence=bool(q.get('evidence'))) for i,q in enumerate(corpora[k]['qa'])} for k in wanted}
seen={k:collections.defaultdict(set) for k in wanted}
def add(k,nums,stage):
 for n in nums:seen[k][n].add(stage)
t=rd(archived/'ten-zc_bz05e/manifest.json')
add('conv-50',[i+1 for i in t['development']+t['holdout']],'fixed ten (all development now)')
add('conv-50',[i+1 for i in rd(archived/'sample-3_jsyuc0/manifest.json')['indices']],'earlier five')
devrows={}
for ix in t['development']+t['holdout']:
    q=meta['conv-50'][ix+1]
    devrows['conv-50/'+str(ix+1)]=dict(corpus='conv-50',number=ix+1,qa_index=ix,question=q['question'],category=q['category'])
wr(out/'dev.json',{'indexing':'question number is 1-based; qa_index is 0-based','cases':devrows})
for d in archived.glob('verification-five-*'):
 for f in d.glob('[0-9]*.json'):
    v=rd(f);q=v.get('input') if isinstance(v,dict) else None
    if q:
        match=[n for n,x in meta['conv-30'].items() if x['question']==q]
        assert len(match)==1
        add('conv-30',match,'five case investigations')
for spec in rd(exp/'qwen-gap-holdout-_5f75zzp/manifest.json')['cases'].values():add(spec['corpus'],[spec['number']],'previous twenty Qwen cutoff tests')
for row in rd(exp/'evidence-screen-_87c45ym/manifest.json'):
 k,n=row['case'].split('/');add(k,[int(n)],'LLM screen slate incl not-run')
for key in rd(exp/'qwen-query-units-mz7ogar1/plan.json')['cases']:
 k,n=key.split('/');add(k,[int(n)],'query/document semantics diagnosis')
# Explicit overlapping targets identified from question text alone, including narrower forms.
closefamilies={'conv-30':[(4,3),(6,47,87),(50,53,54,90),(26,67),(72,77,76),(44,45),(42,84),(48,88),(49,89),(62,96),(33,78,103),(65,98,99)],'conv-50':[(31,4,73,147,159,197),(22,23,93),(61,78,79,163,164),(91,90,168),(124,54),(50,21,59,134),(157,204),(126,100),(149,198,144,195),(33,107,178),(76,83,161,165),(109,36,180),(108,113,118,184),(27,102,173),(119,141),(51,122,187),(70,153,201),(117,183),(110,87,167),(126,52)]}
stop={'what','when','how','why','where','do','a','the','to','as','have','has','did','does','of','was','is','are','would','can','at','in','on','his','her','their','who','which','and','for','from','that','with','both','much','many','he','she','s','own'}
def tokens(q):
 text=q.lower().replace("'s","").replace('calvins','calvin')
 return [('[person]' if t in ('calvin','dave','jon','john','gin','gina','jean') else t) for t in re.findall('[a-z0-9]+',text) if t not in stop]
def sim(k,n,m):
 a,b=meta[k][n]['question'],meta[k][m]['question']; aa,bb=tokens(a),tokens(b)
 if not aa or not bb:return False
 return (aa==bb or (min(len(aa),len(bb))>=4 and (difflib.SequenceMatcher(None,aa,bb).ratio()>=.85 or len(set(aa)&set(bb))/len(set(aa)|set(bb))>=.75)) or any(n in g and m in g for g in closefamilies[k]))
seeds={'conv-30':30261204,'conv-50':50261204}
quotas={'conv-30':[(1,True,3),(2,True,6),(4,True,9),(5,True,2)],'conv-50':[(1,True,4),(2,True,4),(3,False,1),(3,True,1),(4,True,8),(5,True,2)]}
held=[]; exclusions={};flags={}
for k in wanted:
    prior=set(seen[k]); chosen=[];denied={};excluded_sim={n:[m for m in sorted(prior) if sim(k,n,m)] for n in sorted(meta[k]) if n not in prior}
    rng=random.Random(seeds[k])
    for cat,has,count in quotas[k]:
        options=[n for n,x in meta[k].items() if n not in prior and not excluded_sim.get(n) and x['category']==cat and x['has_evidence']==has]
        rng.shuffle(options);keep=[]
        for n in options:
            match=[m for m in chosen if sim(k,n,m)]
            if match:denied[n]=match;continue
            chosen.append(n);keep.append(n)
            if len(keep)==count:break
        assert len(keep)==count,(k,cat,has,options,len(keep),count)
    assert len(chosen)==20 and not set(chosen)&prior
    exclusions[k]={'previously_used':{str(n):sorted(v) for n,v in sorted(seen[k].items())},'close_to_used':{str(n):ms for n,ms in excluded_sim.items() if ms},'same_within_draw_skipped':denied}
    for n in sorted(chosen):
        m=meta[k][n];held.append(dict(corpus=k,number=n,qa_index=n-1,category=m['category'],evidence_present=m['has_evidence'],question_sha256=hashlib.sha256(m['question'].encode()).hexdigest()))
        flags[k+'/'+str(n)]=m['question']
    print(k, 'drawn', sorted(chosen), 'prior',len(prior), 'near prior',sum(bool(x) for x in excluded_sim.values()),'skipped_within',len(denied))
wr(out/'heldout40.json',{'blinded':True,'cases':held})
wr(out/'exclusions.json',exclusions)
mf={'dataset_sha256':sha(dataset),'dataset_name':'LoCoMo locomo10.json','dataset_file':str(dataset),'qa_index':'zero-based; human question number one-based','base_corpora':{'conv-30':str(archived/'20261121-133135/corpus.sqlite3'),'conv-50':str(archived/'sample-3_jsyuc0/corpus.sqlite3')},'selection':{'seeds':seeds,'quotas':quotas,'exact_used_sources':['verification-five-* actual question text','sample-3_jsyuc0/manifest.json','ten-zc_bz05e/manifest.json','qwen-gap-holdout-_5f75zzp/manifest.json','evidence-screen-_87c45ym/manifest.json','qwen-query-units-mz7ogar1/plan.json'],'family_rules':'explicit question-only closefamilies plus person-neutral word normalization + >=.85 ordered token similarity or >=.75 token set Jaccard when shortest query >=4 significant tokens; skip near duplicates against tuned questions and within draw. Not an exhaustive semantic equivalence proof.','no_gold_exposure':'Only question, category, boolean gold-presence used for selection. No evidence IDs/reference answer supplied to runner. conv-30 all questions were historically run in legacy prior baseline; heldout means no earlier tuning, not globally unpublished or previously unexecuted.'},'preregistered_thresholds':{'dev':{'fully_preserve_labeled':True,'mean_selected_max':40,'micro_count_R_at_20_gain_at_least':1},'heldout':{'gold_micro_recall_min':.90,'mean_selected_max':40,'micro_R_at_20_gain_min_percentage_points':5,'micro_P_at_20_gain_strictly_positive':True},'precision_interpretation':'annotated evidence only; actual usefulness requires separate blinded substantive review, not automatic labeling of all unmatched as irrelevant.'},'transfer':{'unopened':True,'eligible_ids':sorted(set(corpora)-set(wanted)),'seed':4816597,'method':'After passing dev and heldout using exactly the same method configuration, sample two previously unused conversation IDs uniformly without replacement, then 10 questions per conversation as defined in protocol. Do not import, index, query, or obtain gold for these before both gates. Selection by IDs and strata only.'},'frozen_sha256':{f:sha(out/f) for f in ('dev.json','heldout40.json','exclusions.json')}}
wr(out/'manifest.json',mf)
print('Q-only audit:');print('\n'.join(k+': '+v for k,v in flags.items()))


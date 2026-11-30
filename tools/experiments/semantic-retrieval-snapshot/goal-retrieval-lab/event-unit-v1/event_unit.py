"""Query-independent units with traceable members, plus equal-count retrieval diagnostics.

Uses only old conv-30/50 public snapshots and the frozen synthetic Chinese fixture.
No chat API, fresh/evaluation conversations, or answer labels used to build/score units.
"""
import json,sqlite3,re,collections,hashlib,sys,os,shutil
from contextlib import closing
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; LAB=HERE.parent; sys.path.insert(0,str(LAB))
import local_rank as lr
from candidate_policy import strength

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):lr.save(Path(p),x)
def norm(x):return ' '.join(str(x).casefold().split()).strip(' .。!?！？,，"“”')
def ref(text):
    return bool(re.search(r'\b(this|that|these|those|it|they|them|there|he|she|his|her|its|their|one of them)\b|[这那此该其她他它]',text,re.I))
def qmark(text):return '?' in text or '？' in text
def sentence(d):return f"{d['speaker']}: {d['summary']}"
def ftxt(f):return lr.natural_fact(f,f['speaker'])
def corp(label):
    if label=='zh':
        man=read(LAB/'chinese-sanity-v1/manifest.json')
        superseded={r['replaces'] for r in man['rows'] if r['replaces']}
        ds=[dict(r,facts=[dict(f,speaker=r['speaker']) for f in r['facts']]) for r in man['rows'] if r['id'] not in superseded]
    else:
        ds=read(LAB/'qwen-index'/(label+'.docs.json'))
        with closing(sqlite3.connect(lr.CORPORA[label].as_uri()+'?mode=ro',uri=True)) as db:
            db.row_factory=sqlite3.Row
            fs=collections.defaultdict(list)
            for row in db.execute('SELECT revision_id,subject,relation,object,quote,qualifiers FROM memory_facts ORDER BY revision_id,subject,relation,object,quote'):
                x=dict(row)|json.loads(row['qualifiers']);fs[x['revision_id']].append(x)
            for d in ds:
                d['facts']=[dict(f,speaker=d['speaker']) for f in fs[d['id']]]
    return {d['id']:d for d in ds}

def event_units(docs):
    units=[];seen=set();pairs={};groups=collections.defaultdict(dict); subjects=collections.defaultdict(list)
    for d in docs.values():
        for f in d['facts']:
            a,b,c=map(norm,[f['subject'],f['relation'],f['object']])
            entry=(d['id'],f)
            groups[a,b].setdefault(d['id'],[]).append(f);subjects[a].append(entry)
    def add(kind,ids,pieces):
        if len(ids)<2 or len(set(ids))!=len(ids):return
        tag=(kind,tuple(ids),tuple(pieces))
        if tag in seen:return
        seen.add(tag);units.append(dict(kind=kind,members=ids,pieces=pieces))
    ordered=list(docs.values())
    def adjacent(a,b):
        x,y=[tuple(map(int,d['dia_id'][1:].split(':'))) for d in (a,b)]
        return x[0]==y[0] and x[1]+1==y[1] and a['session']==b['session']
    for a,b in zip(ordered,ordered[1:]):
        if not adjacent(a,b):continue
        if qmark(a['raw']):tag='question and next turn'
        elif ref(b['raw']):tag='possible antecedent and dependent turn'
        else:continue
        ids=[a['id'],b['id']];pairs[tuple(ids)]=tag
        add(tag,ids,[sentence(a),sentence(b)])
    for a,b,c in zip(ordered,ordered[1:],ordered[2:]):
        if (a['id'],b['id']) in pairs and (b['id'],c['id']) in pairs:
            add('three-turn dialogue continuity',[a['id'],b['id'],c['id']],[sentence(d) for d in (a,b,c)])
    # Rare subject/predicate with distinct sources is a retrieval grouping, not a
    # logical proof of equivalence; preserve each original and its qualifiers.
    for key,hits in groups.items():
        mids=sorted(hits)
        if 2<=len(mids)<=6:
            for left,right in zip(mids,mids[1:]):
                add('shared subject and relation',[left,right],
                    [' '.join(ftxt(f) for f in hits[mid]) for mid in (left,right)])
    # Exact object-to-subject join, avoid generic high-degree nodes/names.
    for d in ordered:
        for f in d['facts']:
            ep=norm(f['object'])
            links=subjects.get(ep,[])
            if not ep or not 1<=len(links)<=6:continue
            for mid,other in links:
                if mid!=d['id']:
                    add('shared object-to-subject reference',[d['id'],mid],[ftxt(f),ftxt(other)])
    for i,u in enumerate(units):u['unit_id']=i
    return units

def unit_text(u,indices):
    return '\n'.join(u['pieces'][i] for i in indices)
def features(label,docs,vec):
    units=event_units(docs); ix={mid:i for i,mid in enumerate(docs)}
    all_text={};joint=[];occ=[];focus=[];without=[]
    def key(t):
        if t not in all_text:all_text[t]=len(all_text)
        return all_text[t]
    for uid,u in enumerate(units):
        inds=list(range(len(u['members'])));joint.append(key(unit_text(u,inds)))
        for j,mid in enumerate(u['members']):
            other=[i for i in inds if i!=j]
            context=unit_text(u,other); rest=u['pieces'][j]
            occ.append((uid,ix[mid]))
            without.append(key(context))
            focus.append(key('Source context:\n'+context+'\nTarget statement:\n'+rest))
    save(HERE/(label+'-units.json'),units)
    matrix=vec.encode(all_text.keys())
    archive=HERE/(label+'-matrix.npz')
    np.savez(archive,matrix=matrix,joint=np.array(joint),focus=np.array(focus),without=np.array(without),occ=np.array(occ))
    print(label,dict(collections.Counter(u['kind'] for u in units)),'unique passages',len(all_text),flush=True)
    return units,matrix,np.array(joint),np.array(occ),np.array(focus),np.array(without)

def score(v,base_raw,units,feat):
    matrix,joint,occ,focus,without=feat
    dot=matrix@v
    joint_raw=dot[joint];joint_s=strength(joint_raw)
    focal_raw=dot[focus];focal_s=strength(focal_raw)
    gain=joint_raw[occ[:,0]]-dot[without]
    base=strength(base_raw)
    n=len(base);outputs={'baseline':base_raw}
    # Uniform spreading is a control. The remaining scorers either attribute
    # relevance only to an involved target, or require positive marginal contribution.
    for method in ('spread','target','marginal','target_marginal'):
        if method=='spread': credit=joint_s[occ[:,0]]
        if method=='target': credit=focal_s
        if method=='marginal':credit=joint_s[occ[:,0]]*np.clip(.5+gain*6,0,1)
        if method=='target_marginal':credit=.5*(joint_s[occ[:,0]]+focal_s)*np.clip(.5+gain*6,0,1)
        best=np.zeros(n);np.maximum.at(best,occ[:,1],credit)
        outputs[method]=.60*base+.40*best
    # Unit-level retrieval with member support: schedule only members accounting
    # for positive marginal similarity or with their own above-background score.
    # Unranked members still have an independent singleton path.
    new=base.copy()
    for e,(uid,j) in enumerate(occ):
        if gain[e]>0 and focal_s[e]>.2:
            new[j]=max(new[j],.50*joint_s[uid]+.25*focal_s[e]+.25*base[j])
    outputs['unit_nominate']=new
    return outputs

def main():
    HERE.mkdir(exist_ok=True)
    prev=read(Path('D:/LoCoMo-v3/runs/ten-qwen-original-042zi0ne/paired.json'))
    held=read(LAB/'heldout40-summary.json')['cases']; fixed=read(LAB/'development-10-rankings.json')
    staged=read(LAB/'heldout40-rankings.json');staged.update({'conv-50/'+k:v for k,v in fixed.items()})
    chinese=read(LAB/'chinese-sanity-v1/rankings.json')
    zhlabels=read(LAB/'chinese-sanity-v1/manifest.json')['questions']
    for k,v in chinese.items():staged['zh/'+k]={'initial':v['channels']}
    cases={'conv-50/'+k:c['question'] for k,c in prev['cases'].items()}
    cases.update({x['case']:x['question'] for x in held})
    cases.update({'zh/'+v['id']:v['question'] for v in zhlabels})
    assert len(cases)==58
    vec=lr.Vectors()
    predictions={}; id_maps={};num_units={}
    try:
        for label in ['conv-30','conv-50','zh']:
            docs=corp(label);ids=np.array(list(docs));id_maps[label]={d['dia_id']:d['id'] for d in docs.values()}
            units,matrix,joint,occ,focus,without=features(label,docs,vec)
            num_units[label]=len(units)
            keys=[k for k in cases if k.split('/')[0]==label];qvecs=vec.encode([lr.QWEN_QUERY_PREFIX+cases[k] for k in keys])
            for k,qvec in zip(keys,qvecs):
                row=staged[k]['initial']['mean'];byid={r['id']:r['score'] for r in row}; raw=np.array([byid[int(mid)] for mid in ids])
                budget=max(3,int(np.sum(strength(raw)>=.4)))
                oscores=score(qvec,raw,units,(matrix,joint,occ,focus,without))
                predictions[k]={'budget':budget,'methods':{m:[int(ids[i]) for i in np.lexsort((ids,-sc))] for m,sc in oscores.items()}}
                assert predictions[k]['methods']['baseline']==[r['id'] for r in row],k
    finally:vec.close()
    save(HERE/'predictions.json',predictions)
    # Labels are used only to evaluate ranked IDs and never in candidate graph construction.
    gold={'conv-50/'+k:v['gold'] for k,v in prev['cases'].items()}
    for x in held:
        label=x['case'].split('/')[0];gold[x['case']]=[id_maps[label][g] for g in x['gold']]
    gold.update({'zh/'+x['id']:x['gold'] for x in zhlabels})
    groups={'english50':[k for k in gold if not k.startswith('zh/')],'chinese8':[k for k in gold if k.startswith('zh/')]}
    groups.update({'english_multi_support':[k for k in groups['english50'] if len(gold[k])>=2],'english_time_wording':[k for k in groups['english50'] if re.search(r'\b(when|how long|what month|what year|what day|what date|how many (?:days|months|years)|before|after|time)\b',cases[k],re.I)]})
    methods=list(next(iter(predictions.values()))['methods'])
    result={'kind':'in-sample diagnostic on previously exposed cases, fixed per-question candidate count from frozen threeview mean at .40','unit_counts':num_units,'summary':{},'cases':{}}
    for k,p in predictions.items():
        item=result['cases'][k]={'query':cases[k],'gold':gold[k],'budget':p['budget'],'ranks':{}}
        for m,ranks in p['methods'].items():item['ranks'][m]=[ranks.index(i)+1 for i in gold[k]]
    for name,keys in groups.items():
        sub=result['summary'][name]={'questions':len(keys),'labeled':sum(bool(gold[k]) for k in keys),'gold':sum(len(gold[k]) for k in keys),'sent':sum(predictions[k]['budget'] for k in keys),'methods':{}}
        for m in methods:
            rows=[(result['cases'][k]['ranks'][m],predictions[k]['budget']) for k in keys]
            hit=sum(sum(i<=n for i in ranks) for ranks,n in rows);n_gold=sub['gold']
            sub['methods'][m]=dict(hit=hit,recall=hit/n_gold,ppv=hit/sub['sent'],complete=sum(bool(rs) and max(rs)<=n for rs,n in rows),top10=sum(sum(i<=10 for i in rs) for rs,n in rows),top20=sum(sum(i<=20 for i in rs) for rs,n in rows),MRR=float(np.mean([1/min(rs) for rs,n in rows if rs])))
        print(name,sub['gold'],sub['sent'],[(m,v['hit'],v['top10'],v['top20']) for m,v in sub['methods'].items()],flush=True)
    save(HERE/'report.json',result)
if __name__=='__main__':main()


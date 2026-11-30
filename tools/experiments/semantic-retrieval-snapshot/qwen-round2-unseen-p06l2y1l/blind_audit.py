"""Blind relevance audit; draw from two per-question shortlists and the rejected set.
No evidence labels, no model scores and no recall metrics are read by this sampler.
"""
import argparse,json,random,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;lab=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab')
def rd(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf8')
def main():
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['freeze','draw','tally']);s=a.parse_args()
 out=R/'blind-audit';out.mkdir(exist_ok=True)
 rng=random.Random(202612052)
 qs=rd(R/'unseen-questions.json')['cases']
 keys=sum([sorted(rng.sample(sorted([k for k,v in qs.items() if v['corpus']==c]),3)) for c in ('conv-48','conv-44')],[])
 spec={'keys':keys,'seed':202612052,'per_question_strata':{'candidate':5,'equal_budget_baseline':5,'candidate_rejected':4},'labels':['direct','support','counter','irrelevant'],'grade':'direct answers exact question; support has concrete entity, time or relationship needed to assemble the answer; counter explicitly corrects the questioned proposition. Topic/name alone is irrelevant. A different speaker can testify about the target. No official gold used.'}
 if s.mode=='freeze':
    save(out/'protocol.json',spec);print('FROZEN',keys);return
 assert spec==rd(out/'protocol.json')
 if s.mode=='tally':
    marked=rd(out/'blind-judgments.json');mapping=rd(out/'draw-keys.json');assert set(marked)==set(mapping)
    stats={s:[0,0] for s in spec['per_question_strata']}
    for code,info in mapping.items():
        assert marked[code]['label'] in spec['labels']
        for group in info['groups']:
            stats[group][0]+=marked[code]['label']!='irrelevant';stats[group][1]+=1
    save(out/'counts.json',stats);print(stats);return
 base=rd(R/'baseline-unseen.json')['cases'];cand=rd(R/'candidate-unseen.json')['cases']
 cards=[];links={};docs={}
 for k in keys:
    cor=qs[k]['corpus']
    if cor not in docs:docs[cor]={r['id']:r for r in rd(lab/'qwen-index'/(cor+'.docs.json'))}
    rank=base[k]['ranked'];keep=cand[k]['selected'];N=len(keep); pool=set(keep)
    strata={'candidate':keep,'equal_budget_baseline':rank[:N],'candidate_rejected':[m for m in rank if m not in pool]}
    selected={}
    for name,n in spec['per_question_strata'].items():
        for mid in rng.sample(sorted(strata[name]),min(n,len(strata[name]))):
            selected.setdefault(mid,[]).append(name)
    for mid,groups in selected.items():
        code=hashlib.sha256(f'comparison-{k}-{mid}'.encode()).hexdigest()[:10]
        row=docs[cor][mid]
        cards.append({'code':code,'question':qs[k]['question'],'speaker':row['speaker'],'date':row['date'],'target':row['raw'],'context':row['context']})
        links[code]={'case':k,'mid':mid,'groups':groups}
 rng.shuffle(cards);save(out/'blind-cards.json',cards);save(out/'draw-keys.json',links);print(len(cards))
if __name__=='__main__':main()


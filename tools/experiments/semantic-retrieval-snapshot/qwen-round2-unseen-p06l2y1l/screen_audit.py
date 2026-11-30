"""Audit post-screen precision separately from the unscreened retrieval gate."""
import json,hashlib,random,sys
from pathlib import Path
R=Path(__file__).resolve().parent; lab=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab')
rd=lambda p:json.loads(p.read_text(encoding='utf8'));save=lambda p,v:p.write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf8')
o=R/'blind-audit';keys=rd(o/'protocol.json')['keys'];qs=rd(R/'unseen-questions.json')['cases']
cor=sys.argv[1];cards=[];mapping={}
for k in keys:
 if not k.startswith(cor+'/'):continue
 seed=int(hashlib.sha256(('postscreen'+k).encode()).hexdigest()[:8],16);rng=random.Random(seed)
 docs={x['id']:x for x in rd(lab/'qwen-index'/(cor+'.docs.json'))}
 pred=rd(R/(cor+'-cand.json'))['cases'][k]['selected'];got=rd(R/'brief-screen'/(k.replace('/','-')+'.json'))['sent']
 for tag,pool in [('sent',got),('eliminated',sorted(set(pred)-set(got)))]:
    for i in rng.sample(sorted(pool),min(len(pool),6)):
        code=hashlib.sha256(f'comparison-{k}-{i}'.encode()).hexdigest()[:10]
        x=docs[i];cards.append({'code':code,'question':qs[k]['question'],'speaker':x['speaker'],'date':x['date'],'target':x['raw'],'context':x['context']})
        mapping[code]={'key':k,'id':i,'stratum':tag,'N':len(pool)}
random.Random(20261206).shuffle(cards)
save(o/(cor+'-screen-cards.json'),cards);save(o/(cor+'-screen-key.json'),mapping)
print(len(cards))


"""Evidence metadata audit, independent of rankings. No changes to official annotations."""
import json,re,argparse,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent; OLD=Path('D:/LoCoMo-v3/runs/qwen-retrieval-validation-1n9140ia')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def norm(d):
    m=re.fullmatch(r'D(\d+):(\d+)',d.strip(),re.I)
    return f'D{int(m[1])}:{int(m[2])}' if m else d
def mentions(text,name):return bool(re.search(r'(?<!\w)'+re.escape(name)+r'(?!\w)',text,re.I))
def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['diagnostic','unseen'],required=True);a=p.parse_args()
    if a.split=='unseen' and not (ROOT/'unseen-result.json').exists():raise SystemExit('Unseen official scoring is still sealed. No source annotation audit performed.')
    m=read(ROOT/'manifest.json');d=Path(m['dataset_file'])
    assert hashlib.sha256(d.read_bytes()).hexdigest()==m['dataset_sha256']
    items=read(OLD/'heldout40.json' if a.split=='diagnostic' else ROOT/'sealed40.json')['cases']; corpus={c['sample_id']:c for c in read(d) if c['sample_id'] in {i['corpus'] for i in items}}
    results=[];counts=Counter()
    for i in items:
        cor=i['corpus'];source=corpus[cor]['conversation'];people=[source['speaker_a'],source['speaker_b']];q=corpus[cor]['qa'][i['qa_index']];turns={norm(r['dia_id']):(r,source[k+'_date_time']) for k,vs in source.items() if re.fullmatch('session_\\d+',k) for r in vs}
        names=[s for s in people if mentions(q['question'],s)];gold=q.get('evidence',[])
        qa=dict(key=f"{cor}/{i['number']}",category=i['category'],question=q['question'],official_gold=gold,question_named_people=names,status=[],evidence=[])
        if not gold:qa['status'].append('no_official_evidence')
        if i['category']==5:qa['status'].append('adversarial_category')
        if len(gold)>len({norm(d) for d in gold}):qa['status'].append('duplicate_official_label')
        for label in gold:
            e=norm(label);m0=re.fullmatch(r'D(\d+):(\d+)',e)
            if e not in turns:
                qa['status'].append('missing_source_turn');qa['evidence'].append({'label':label,'status':['missing_source_turn']});continue
            r,day=turns[e];flags=[]
            if r['speaker'] not in names and len(names)==1:flags.append('sole_named_actor_is_not_source_speaker')
            if len(names)>1:flags.append('multiple_named_actors_verify_direction')
            if r.get('blip_caption'):flags.append('source_has_image_caption')
            if re.search(r'\b(yesterday|recently|today|tomorrow|(?:last|next|this)\s+(?:week|month|year|weekend))\b',r['text'],re.I):flags.append('relative_time_check_session_anchor')
            if re.search(r'\b(he|she|him|her|they|them|it|that|this)\b',r['text'],re.I):flags.append('deictic_or_pronominal_reference')
            neighbor=[]
            if m0:
                for dt in (-1,1):
                    adj=f'D{m0[1]}:{int(m0[2])+dt}'
                    if adj in turns:
                        rr,_=turns[adj];neighbor.append({'dia_id':adj,'speaker':rr['speaker'],'text':rr['text']})
            qa['evidence'].append(dict(label=label,dia_id=e,speaker=r['speaker'],session_date=day,text=r['text'],image_caption=r.get('blip_caption'),flags=flags,adjacent_context=neighbor))
        counts.update(qa['status'])
        for e in qa['evidence']:counts.update(e.get('flags',[]))
        results.append(qa)
    outcome={'note':'Query and official evidence, without model selection or ranking. Flags are observable metadata ONLY, not proof that the gold is wrong. Rows and labels retained verbatim and never passed to the retrieval, labeling, or gate numerator/denominator. A human or blind assessor must separately judge support, direction and conflicts. Adjacent text is distinguishable supplemental context, not automatic gold.','flags':dict(counts),'cases':results}
    name=ROOT/(a.split+'-evidence-quality.json');name.write_text(json.dumps(outcome,ensure_ascii=False,indent=2),encoding='utf-8')
    print(a.split,len(results),counts,name)
if __name__=='__main__':main()


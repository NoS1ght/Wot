"""Additional local retrieval evidence: score visual descriptions and an explicitly bounded same-speaker reference window.
Does not read QA answers or annotated evidence IDs.
"""
from pathlib import Path
import re,json,sys,time
import numpy as np
from local_rank import LAB,read,save
from candidate_policy import strength
from typed_views import focus
from rerank import PREFIX,SUFFIX,MODELS
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
R=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l')
OUT=LAB/'typed-cross';OUT.mkdir(exist_ok=True)
SYSTEM='Judge whether the TARGET provides a concrete fact, an identifiable example of the requested type, or a necessary reference for answering the query. Context clarifies references, but a fact only stated by a different turn must not be attributed to the target. A corresponding image description is evidence for what is depicted, not proof of unstated behavior.'
@torch.inference_mode()
def score(q, docs,tok,model,pre,suf,yn):
    rows=[f'<Instruct>: {SYSTEM}\n<Query>: {q}\n<Document>: {s}' for _,s in docs]
    tokens=tok(rows,truncation=False,padding=False,return_attention_mask=False)['input_ids']
    pairs=sorted([(i,pre+t+suf) for (i,s),t in zip(docs,tokens)],key=lambda p:-len(p[1]))
    out={}
    for i in range(0,len(pairs),12):
        bb=pairs[i:i+12]
        x=tok.pad({'input_ids':[r[1] for r in bb]},padding=True,return_tensors='pt').to('cuda')
        prob=torch.softmax(model(**x,logits_to_keep=1,use_cache=False).logits[:,-1,yn].float(),dim=-1)[:,1].cpu().tolist()
        assert np.isfinite(prob).all()
        out.update((str(row[0]),val) for row,val in zip(bb,prob))
    return out
def main():
 torch.set_num_threads(2)
 tok=AutoTokenizer.from_pretrained(MODELS,padding_side='left',local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(MODELS,torch_dtype=torch.float16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
 pre=tok.encode(PREFIX,add_special_tokens=False);suf=tok.encode(SUFFIX,add_special_tokens=False);yn=[tok.convert_tokens_to_ids(s) for s in ('no','yes')]
 for cor in ('conv-30','conv-50','conv-48','conv-44'):
    stored=read(LAB/'typed-evidence'/(cor+'.json'))
    plans=read((R/'perspectives/perspectives.json') if cor in ('conv-48','conv-44') else (LAB/'question-perspectives-50/perspectives.json'))['cases']
    docs=read(LAB/'qwen-index'/(cor+'.docs.json'));by={r['dia_id']:r for r in docs}
    outpath=OUT/(cor+'.json');out=read(outpath) if outpath.exists() else {};pic=[];same={}
    for doc in docs:
        i=doc['id'];sn,seq=map(int,doc['dia_id'][1:].split(':'))
        cap=re.search(r'\[Image caption:\s*(.*?)\]\s*$',doc['raw'],re.I|re.S)
        if cap:pic.append((i,f"Target visual description shared by {doc['speaker']} on {doc['date']}: {cap[1]}"))
        prev=next((by[f'D{sn}:{j}'] for j in range(seq-1,max(0,seq-5),-1) if f'D{sn}:{j}' in by and by[f'D{sn}:{j}']['speaker']==doc['speaker']),None)
        same[i]=('Earlier turn by same speaker (context only): '+prev['summary']+'\n' if prev else '')+f"Target turn by {doc['speaker']}: {doc['summary']}"
    for key,st in stored.items():
        if key in out:continue
        info=plans[key];q=focus(info['question'])
        if q==info['question']:
            q+='\nEvidence sought: '+'; '.join(info['evidence_needs'])
        ids=st['ids'];features=np.max(np.stack([strength(s) for vals in (st['mean'],st['same']) for s in vals]),axis=0)
        candidates=[i for i,s in zip(ids,features) if s>=.32]
        out[key]={'query':q,'caption':score(q,pic,tok,model,pre,suf,yn),'linked':score(q,[(i,same[i]) for i in candidates],tok,model,pre,suf,yn)}
        save(outpath,out);print(cor,key,len(pic),len(candidates),flush=True)
if __name__=='__main__':main()


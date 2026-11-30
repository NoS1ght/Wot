"""Classify the information request, independently of any corpus, examples, answers or evidence labels."""
from pathlib import Path
import os,sys,json
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
L=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab');R=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l'); modeldir=Path('D:/LoCoMo-v3/models/Qwen--Qwen3-1.7B')
def classify(questions):
 tok=AutoTokenizer.from_pretrained(modeldir,padding_side='left',local_files_only=True)
 m=AutoModelForCausalLM.from_pretrained(modeldir,torch_dtype=torch.float16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
 sysmsg='Classify what constitutes sufficient evidence to answer a question. Never answer the question. Choose just A, B, C or D according to the definitions provided.'
 specs=[
 'A: one explicit value, description or assertion normally suffices. B: list of distinct instances, items, activities, or reasons; multiple statements may be needed. C: compare or combine separate entities, dates, changes, frequency or events; multiple anchors or premises needed. D: inference or uncertain premise, missing referent, indirect clues required. Use the structure of the question only.',
 'What kind of evidence can address this question? A: concrete objects, visual attributes, scene or geographic clues could be directly informative. B: specific spoken facts, events, intentions or properties are required. C: dates or durations are required. D: general shared interests, themes or abstract attitudes are required.']
 ids=[tok.encode(x,add_special_tokens=False)[0] for x in 'ABCD'];result={k:[] for k in questions};ks=list(questions)
 with torch.inference_mode():
    for spec in specs:
        for j in range(0,len(ks),8):
            batch=ks[j:j+8];q=[tok.apply_chat_template([dict(role='system',content=sysmsg),dict(role='user',content=spec+'\nQuestion: '+questions[k])],tokenize=False,enable_thinking=False,add_generation_prompt=True) for k in batch]
            inp=tok(q,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
            vals=m(**inp,logits_to_keep=1,use_cache=False).logits[:,-1,ids].float()
            for k,v in zip(batch,torch.softmax(vals,dim=-1).cpu().tolist()):result[k].append(v)
 return result
if __name__=='__main__':
 rd=lambda p:json.loads(p.read_text(encoding='utf8'))
 qs={k:v['question'] for p in [L/'question-perspectives-50/perspectives.json',R/'perspectives/perspectives.json'] for k,v in rd(p)['cases'].items()}
 out=classify(qs)
 (L/'local-query-demand.json').write_text(json.dumps(out,indent=1),encoding='utf8')
 print('scored obligations for',len(out))


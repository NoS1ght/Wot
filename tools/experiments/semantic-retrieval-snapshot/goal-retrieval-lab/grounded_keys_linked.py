import os,sys,json,hashlib,re,argparse,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
LAB=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab');D=LAB/'grounded-keys-linked';D.mkdir(exist_ok=True);modeldir=Path('D:/LoCoMo-v3/models/Qwen--Qwen3-1.7B')
instruction="""Create one search key for a memory, without answering any existing query. Read the TARGET and use earlier turns only to resolve references. Output exactly one compact JSON object with 3 string fields: {"answer":"a short exact consecutive substring of TARGET that answers your lookup","facet":"broad semantic category of this fact or observation","lookup":"one self-contained question about that fact, naming its subject and relation but omitting its answer"}. Only describe evidence present in the target, keeping conditions, direction and attribution. If an image description supplies useful evidence, distinguish what the image shows from what a person did. If the turn only greets, asks a question, or lacks any answer-bearing span, output {}. No explanation."""
def rd(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False),encoding='utf8');t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--corpus',nargs='+',required=True);p.add_argument('--pilot',type=int);args=p.parse_args()
 tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,padding_side='left')
 model=AutoModelForCausalLM.from_pretrained(modeldir,local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval();torch.set_num_threads(2)
 for corpus in args.corpus:
    docs=rd(LAB/'qwen-index'/(corpus+'.docs.json'));by={d['dia_id']:d for d in docs}
    path=D/(corpus+'.json');out=rd(path) if path.exists() else {}
    spec=dict(model='Qwen3-1.7B',prompt=instruction,thinking=False,max_new_tokens=160)
    for start in range(0,len(docs) if args.pilot is None else min(len(docs),args.pilot),8):
        todo=[]
        for row in docs[start:min(start+8,len(docs) if args.pilot is None else args.pilot)]:
            n,t=map(int,row['dia_id'][1:].split(':'));prev=by.get(f'D{n}:{t-1}')
            target=row['raw']
            inp={'prev_speaker':prev['speaker'] if prev else '', 'previous':prev['raw'] if prev else '', 'previous2':({'speaker':by[f'D{n}:{t-2}']['speaker'],'text':by[f'D{n}:{t-2}']['raw']} if f'D{n}:{t-2}' in by else {}),
                 'speaker':row['speaker'],'recorded_date':row['date'],'TARGET TEXT':target}
            sig=hashlib.sha256(json.dumps([spec,inp],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            if out.get(str(row['id']),{}).get('hash')==sig:continue
            prompt=tok.apply_chat_template([dict(role='system',content=instruction),dict(role='user',content=json.dumps(inp,ensure_ascii=False))],add_generation_prompt=True,enable_thinking=False,tokenize=False)
            todo.append((row,sig,prompt))
        if not todo:continue
        tokens=tok([t[2] for t in todo],padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
        with torch.inference_mode():result=model.generate(**tokens,max_new_tokens=160,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
        for (row,sig,_),raw in zip(todo,tok.batch_decode(result[:,tokens.input_ids.shape[1]:],skip_special_tokens=True)):
            try:
                clean=raw.strip();clean=re.sub(r'^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$','',clean)
                item=json.loads(clean)
                if not isinstance(item,dict) or not all(isinstance(item.get(k),str) and item[k].strip() for k in ('answer','facet','lookup')) or item['answer'] not in row['raw']:item={}
            except ValueError:item={}
            out[str(row['id'])]={'hash':sig,'key':item,'raw_generated':raw}
        save(path,out)
        if len(out)%40<8 or args.pilot:print(corpus,len(out),sum(bool(x['key']) for x in out.values()),flush=True)
    print('FINISHED',corpus,len(out),flush=True)
if __name__=='__main__':main()


import os,sys,json,hashlib,re,argparse,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
LAB=Path('D:/LoCoMo-v3/runs/goal-retrieval-lab');D=LAB/'grounded-keys-v3b';D.mkdir(exist_ok=True);modeldir=Path('D:/LoCoMo-v3/models/Qwen--Qwen3-1.7B')
instruction="""Index the TARGET for later evidence retrieval. It is one original turn, with an identified speaker and recorded date. Context may resolve a reference; it must not supply a new assertion in the target. Return JSON {"keys":[{"cue":"exact text from target","answer":"exact shorter span within cue","event":"self-contained assertion","facet":"broad semantic relation or event type","lookup":"a question whose missing value is in answer"}]}. Produce up to two distinct useful answer keys; use an empty list if the source only greets or asks a question with no answer of its own. Never invent a new name, place, date, feeling or action. Preserve who did what to whom, time, modality, and negatives. Distinguish a pictured observation from a spoken claim. The lookup asks for the answer, never inserts it. Output valid JSON only."""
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
    spec=dict(model='Qwen3-1.7B',prompt=instruction,thinking=False,max_new_tokens=208)
    for start in range(0,len(docs) if args.pilot is None else min(len(docs),args.pilot),8):
        todo=[]
        for row in docs[start:min(start+8,len(docs) if args.pilot is None else args.pilot)]:
            n,t=map(int,row['dia_id'][1:].split(':'));prev=by.get(f'D{n}:{t-1}')
            target=row['raw']
            inp={'prev_speaker':prev['speaker'] if prev else '', 'previous':prev['raw'] if prev else '', 'before_previous':({'speaker':by[f'D{n}:{t-2}']['speaker'],'text':by[f'D{n}:{t-2}']['raw']} if f'D{n}:{t-2}' in by else {}),
                 'speaker':row['speaker'],'recorded_date':row['date'],'TARGET TEXT':target}
            sig=hashlib.sha256(json.dumps([spec,inp],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            if out.get(str(row['id']),{}).get('hash')==sig:continue
            prompt=tok.apply_chat_template([dict(role='system',content=instruction),dict(role='user',content=json.dumps(inp,ensure_ascii=False))],add_generation_prompt=True,enable_thinking=False,tokenize=False)
            todo.append((row,sig,prompt))
        if not todo:continue
        tokens=tok([t[2] for t in todo],padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
        with torch.inference_mode():result=model.generate(**tokens,max_new_tokens=208,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
        for (row,sig,_),raw in zip(todo,tok.batch_decode(result[:,tokens.input_ids.shape[1]:],skip_special_tokens=True)):
            try:
                clean=raw.strip();clean=re.sub(r'^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$','',clean)
                decoded=json.loads(clean)
                rawkeys=decoded['keys']
                if not isinstance(rawkeys,list):raise ValueError('invalid keys')
                keys=[z for z in rawkeys if isinstance(z,dict) and
                      all(isinstance(z.get(k),str) and z[k].strip() for k in ('cue','answer','event','facet','lookup'))
                      and z['cue'] in row['raw'] and z['answer'] in z['cue']]
                status='valid' if len(keys)==len(rawkeys) else 'partial'
            except (KeyError,TypeError,ValueError):keys=[];status='invalid'
            out[str(row['id'])]={'hash':sig,'keys':keys,'status':status}
        save(path,out)
        if len(out)%40<8 or args.pilot:print(corpus,len(out),sum(len(x['keys']) for x in out.values()),flush=True)
    print('FINISHED',corpus,len(out),flush=True)
if __name__=='__main__':main()


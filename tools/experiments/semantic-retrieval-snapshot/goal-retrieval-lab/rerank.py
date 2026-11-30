"""Blind local Qwen reranker scoring for stored dialogue summaries and their same-session neighbours."""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
ROOT = Path('D:/LoCoMo-v3')
RUNTIME = ROOT / 'runtime/qwen-451'
if RUNTIME.is_dir():
    sys.path.insert(0, str(RUNTIME))
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

FIXED = [12,157,110,1,13,23,103,31,62,8]
MODELS = ROOT / 'models/Qwen--Qwen3-Reranker-0.6B'
PUBLIC = Path(os.environ['LOCALAPPDATA']) / 'LoCoMo-v3/runs'
PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
INSTRUCTION = ('Judge whether the target turn provides direct evidence answering the question, or a concrete intermediate '
               'fact needed to connect evidence for the answer. Use nearby turns only to interpret the target speaker, '
               'references, or time. Evidence found only in a nearby turn is insufficient. Match the person and relation '
               'asked about; sharing a topic alone is insufficient.')
ARMS = ('summary_only','session_window')


def digest_json(data):
    content=json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    return hashlib.sha256(content).hexdigest()


def save(path, report):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def export_for_cutoff(path, report):
    """Compact scores only; use the full report for unsaturated logit margins."""
    compact={}
    for question,row in report['queries'].items():
        compact[question]={short:{mid:v['score'] for mid,v in row[arm].items()}
                           for short,arm in [('center','summary_only'),('context','session_window')] if arm in row}
    save(path.with_name(path.stem+'-scores.json'),compact)


def get_data(args):
    corpus=next(c for c in json.loads(args.dataset.read_text(encoding='utf-8')) if c['sample_id']==args.conversation)
    questions={str(q):corpus['qa'][q-1]['question'] for q in args.questions}
    if any(q<1 for q in args.questions) or len(questions)!=len(args.questions):
        raise ValueError('Question numbers must be unique and one-based')
    roles={str(turn['dia_id']):str(turn['speaker']) for session,turns in corpus['conversation'].items()
           if session.startswith('session_') and isinstance(turns,list) for turn in turns}
    with closing(sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        rows=db.execute("""SELECT k.id,k.text,b.dia_id,x.session,x.id FROM memories k
            JOIN benchmark_sources b ON b.revision_id=k.id
            JOIN sources s ON s.memory_id=k.id JOIN messages x ON x.id=s.message_id
            WHERE k.active AND x.usable ORDER BY x.id,k.id""").fetchall()
    if len(rows)!=args.expected_count or len({r[0] for r in rows})!=len(rows):
        raise ValueError('Unexpected candidate count, repeated physical ID, or source ambiguity')
    sessions=defaultdict(list)
    for mid,summary,dia,session,msg in rows:
        speaker=roles[dia]
        parts=summary.split(' | ',2)
        if len(parts)==3 and parts[1]==speaker:
            shown=f'[{speaker}, {parts[0]}] {parts[2]}'
        else:
            shown=f'[{speaker}] {summary}'
        sessions[session].append((mid,shown,dia))
    arms={a:{} for a in ARMS}
    mapping={}
    for session, turns in sessions.items():
        for i,(mid,shown,dia) in enumerate(turns):
            target='Target turn: '+shown
            arms['summary_only'][mid]=target
            lines=[]
            if i:
                lines.append('Previous turn (context only): '+turns[i-1][1])
            lines.append(target)
            if i+1<len(turns):
                lines.append('Next turn (context only): '+turns[i+1][1])
            arms['session_window'][mid]='\n'.join(lines)
            mapping[str(mid)]={'dialogue_id':dia,'session':session,
                               'previous_id':turns[i-1][0] if i else None,
                               'next_id':turns[i+1][0] if i+1<len(turns) else None}
    return questions,arms,mapping


def cli():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--database',type=Path,default=PUBLIC/'sample-3_jsyuc0/corpus.sqlite3')
    args.add_argument('--dataset',type=Path,default=PUBLIC/'20261121-133135/locomo10.json')
    args.add_argument('--conversation',default='conv-50')
    args.add_argument('--questions',type=int,nargs='+',default=FIXED)
    args.add_argument('--expected-count',type=int,default=568)
    args.add_argument('--model',type=Path,default=MODELS)
    args.add_argument('--batch-size',type=int,default=24)
    args.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'fixed-ten-rerank.json')
    return args.parse_args()


def main():
    args=cli()
    questions,arms,mapping=get_data(args)
    verified=json.loads((args.model/'verified-files.json').read_text(encoding='utf-8'))
    fingerprint=digest_json([questions,arms,PREFIX,SUFFIX,INSTRUCTION,verified,transformers.__version__,torch.__version__])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report={'fingerprint':fingerprint,'conversation':args.conversation,'question_numbers':args.questions,
            'candidate_count':len(mapping),'model':'Qwen/Qwen3-Reranker-0.6B','model_files':verified,
            'torch':torch.__version__,'transformers':transformers.__version__,'prefix':PREFIX,'suffix':SUFFIX,
            'instruction':INSTRUCTION,'input_sha256':{arm:digest_json(arms[arm]) for arm in ARMS},
            'score':'softmax([no,yes])[1]; raw yes/no logits and yes-minus-no margin retained',
            'physical_ids':mapping,'queries':{}}
    if args.output.exists():
        report=json.loads(args.output.read_text(encoding='utf-8'))
        if report.get('fingerprint')!=fingerprint:
            raise ValueError('Output belongs to another corpus, model or prompt; select a different --output')
    expected=set(mapping)
    def finished(record,arm):
        return set(record.get(arm,{}))==expected
    if all(finished(report['queries'].get(n,{}),a) for n in questions for a in ARMS):
        export_for_cutoff(args.output,report)
        print('ALREADY COMPLETE',args.output);return
    device='cuda' if torch.cuda.is_available() else 'cpu'
    dtype=torch.float16 if device=='cuda' else torch.float32
    tok=AutoTokenizer.from_pretrained(args.model,padding_side='left',local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=dtype,attn_implementation='sdpa',
                                              local_files_only=True).to(device).eval()
    yes=tok.convert_tokens_to_ids('yes');no=tok.convert_tokens_to_ids('no')
    assert no!=yes and tok.encode('yes',add_special_tokens=False)==[yes] and tok.encode('no',add_special_tokens=False)==[no]
    pre=tok.encode(PREFIX,add_special_tokens=False);post=tok.encode(SUFFIX,add_special_tokens=False)
    report['device']=torch.cuda.get_device_name() if device=='cuda' else 'cpu'
    report['precision']=str(dtype)
    print('MODEL_READY',report['device'],dtype,'batch',args.batch_size,flush=True)
    start=time.perf_counter()
    with torch.inference_mode():
        for n,question in questions.items():
            record=report['queries'].setdefault(n,{'question':question,'timing':{}})
            for arm in ARMS:
                if finished(record,arm):continue
                begin=time.perf_counter()
                docs=arms[arm]
                ids=list(docs)
                prompts=[f'<Instruct>: {INSTRUCTION}\n<Query>: {question}\n<Document>: {docs[i]}' for i in ids]
                # The model card tokenizes the document with the tokenizer's own default
                # special-token setting, then appends the official fixed chat affixes.
                body=tok(prompts,padding=False,truncation=False,return_attention_mask=False)['input_ids']
                tokenized=sorted([(mid,pre+tokens+post) for mid,tokens in zip(ids,body)],key=lambda p:len(p[1]),reverse=True)
                longest=len(tokenized[0][1])
                if longest>8192:
                    raise ValueError('At least one document exceeds the model input length; do not silently truncate it')
                scores={};i=0;batch=args.batch_size
                while i<len(tokenized):
                    items=tokenized[i:i+batch]
                    padded=tok.pad({'input_ids':[t for _,t in items]},padding=True,return_tensors='pt').to(device)
                    try:
                        out=model(**padded,logits_to_keep=1,use_cache=False).logits[:,-1,[no,yes]].float()
                        if not torch.isfinite(out).all():raise ValueError('Nonfinite model score')
                        probs=torch.softmax(out,dim=-1)[:,1]
                        values=torch.cat([out,probs[:,None]],dim=1).cpu().tolist()
                    except torch.cuda.OutOfMemoryError:
                        if batch==1:raise
                        del padded
                        torch.cuda.empty_cache()
                        batch=max(1,batch//2)
                        continue
                    for (mid,_),(negative,positive,probability) in zip(items,values):
                        scores[str(mid)]={'score':probability,'margin':positive-negative,'yes':positive,'no':negative}
                    i+=len(items)
                if set(scores)!=expected:raise ValueError('Physical ID set mismatch')
                elapsed=time.perf_counter()-begin
                record[arm]=scores
                record['timing'][arm]={'seconds':round(elapsed,2),'max_tokens':longest,'batch_size':batch}
                save(args.output,report)
                export_for_cutoff(args.output,report)
                print('SAVED',n,arm,len(scores),'sec',round(elapsed,1),'elapsed',round(time.perf_counter()-start,1),flush=True)
    checked=json.loads(args.output.read_text(encoding='utf-8'))
    assert all(finished(checked['queries'][n],a) for n in questions for a in ARMS)
    print('COMPLETE',args.output,flush=True)


if __name__=='__main__':
    main()


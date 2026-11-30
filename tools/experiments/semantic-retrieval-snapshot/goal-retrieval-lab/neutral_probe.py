"""Probe a subject-neutral supplementary search, alongside the intact relation question."""
from pathlib import Path
import json,re,sys
import numpy as np
from local_rank import LAB,Vectors,Ranking,read,save
val=Path('D:/LoCoMo-v3/runs/qwen-retrieval-validation-1n9140ia')
qs={**read(val/'dev.json')['cases'],**read(val/'holdout-questions.json')['cases']}
allq=[('development',read(val/'dev.json')['cases']),('diagnostic',read(val/'holdout-questions.json')['cases'])]
out={};vec=Vectors();eng={}
for split,qitems in allq:
  for key,qinfo in qitems.items():
    corp=qinfo['corpus'];q=qinfo['question']
    if corp not in eng:eng[corp]=Ranking(corp,vec)
    ix=eng[corp]
    names=sorted(set(d['speaker'] for d in ix.docs),key=len,reverse=True)
    expr=r'\b(?:'+'|'.join(re.escape(s) for s in names)+r')\b'
    who={}
    def replace(m):
        s=m.group().casefold()
        if s not in who:who[s]=('one person','the other person')[min(len(who),1)]
        return who[s]
    neutral=re.sub(expr,replace,q,flags=re.I)
    raw=ix.scores(q);sup=ix.scores(neutral)
    out[key]={'split':split,'question':q,'neutral':neutral,'ids':[int(x) for x in ix.ids],
              'original':{k:raw[k].tolist() for k in ('mean','facts','summary','context')},
              'neutral_scores':{k:sup[k].tolist() for k in ('mean','facts','summary','context')}}
  print(split,len(qitems),flush=True)
vec.close();save(LAB/'neutral-50.json',out)


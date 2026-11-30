import json
from pathlib import Path
from local_rank import LAB,Vectors,Ranking,read,save
from candidate_policy import strength
qf=LAB/'question-perspectives-50/perspectives.json'
v=Vectors();eng={};out={}
for k,info in read(qf)['cases'].items():
 c=k.split('/')[0]
 if c not in eng:eng[c]=Ranking(c,v)
 ix=eng[c]; out[k]={'ids':ix.ids.tolist(),'lenses':[]}
 for clue in [{'kind':'original','query':info['question']},*info['perspectives']]:
    score=ix.scores(clue['query'])
    out[k]['lenses'].append(dict(clue,**{t:score[t].tolist() for t in ('mean','facts','bm25','summary','context','concat')}))
 print(k,flush=True)
v.close();save(LAB/'lenses-50.json',out)


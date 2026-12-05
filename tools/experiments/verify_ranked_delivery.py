"""Replay archived cloud labels and verify the actual reader request over the normal Engine path."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from unittest.mock import patch

import numpy as np
from requests import Response

from v3.src.backend.engine import Engine
from v3.src.backend.models import Client, config
from v3.src.backend.query_plan import parse_plan
from v3.src.backend.retrieval import QWEN_MODEL, QWEN_QUERY_PREFIX, encoder
from v3.src.backend.store import Store
from .dual_lookup_replay import read, dump


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus-db','index','slate','verdict','weights','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--live-answer',action='store_true')
    args=ap.parse_args()
    slate,verdict=read(args.slate),read(args.verdict)
    order=slate['candidates']
    labels=verdict['final_ids']
    if sorted(sum(labels.values(),[]))!=sorted(order) or len(order)!=len(set(order)):
        raise ValueError('存档判定必须恰好覆盖原始候选')
    expected_core=[mid for mid in order if mid in labels['keep']]
    expected_context=[mid for mid in order if mid in labels['uncertain']][:len(expected_core)//10]
    docs=read(args.index/(slate['corpus']+'.docs.json'))
    with np.load(args.index/(slate['corpus']+'.npz')) as archive:
        vectors=dict(zip((d['concat'] for d in docs),archive['concat']))
    class CachedCorpus:
        def encode(self,texts,**options):
            if all(t.startswith(QWEN_QUERY_PREFIX) for t in texts):
                return encoder(QWEN_MODEL,str(args.weights)).encode(texts,**options)
            return np.stack([vectors[t] for t in texts])

    settings=config() if args.live_answer else dict(ANSWER_BASE_URL='http://offline.invalid',ANSWER_MODEL='fixture')
    settings.update(MANAGER_BASE_URL='http://offline.invalid',MANAGER_MODEL='archived',WOT_RELEVANCE_PROVIDER='local',
                    WOT_ASYNC_MEMORY='0',WOT_CONTEXT_CACHE='0',MEMORY_EVIDENCE_TIERS='on')
    settings.pop('WOT_DUAL_DIRECT',None)
    question=slate['question']
    query=dict(intent_id='q',query=slate['rewrite'],plan=parse_plan(dict(operation='lookup')))
    client=Client(settings)
    captured=[]
    classified=[]
    original_call=client.call
    send=client.session.send

    def call(channel,messages,**kw):
        if channel=='ANSWER':
            return original_call(channel,messages,**kw)
        if channel!='EVIDENCE':
            raise AssertionError(f'未预期的模型通道 {channel}')
        ids=[card['id'] for card in json.loads(messages[-1]['content'])['candidates']]
        classified.extend(ids)
        return json.dumps({k:[i for i in ids if i in group] for k,group in labels.items()}),{}

    def inspect_request(request,**kw):
        payload=json.loads(request.body)
        block=next(m['content'] for m in payload['messages'] if m['content'].startswith('分层记忆证据'))
        wire=json.loads(block.split('\n',1)[1])
        core=[int(p['label'][1:]) for p in wire['answer_evidence']]
        context=[int(p['label'][1:]) for p in wire['supporting_context']]
        if (core,context)!=(expected_core,expected_context) or classified!=order:
            raise AssertionError(f'召回或入模与存档不一致：{len(classified)} 条候选，{core=}，{context=}')
        captured.append(dict(answer_evidence=core,supporting_context=context))
        if args.live_answer:
            return send(request,**kw)
        response=Response()
        response.status_code=200
        response._content=json.dumps(dict(choices=[dict(message=dict(content='Offline replay complete.'),finish_reason='stop')])).encode()
        return response

    with tempfile.TemporaryDirectory() as tmp, closing(client.session):
        path=Path(tmp)/'case.sqlite3'
        with closing(sqlite3.connect(args.corpus_db.resolve().as_uri()+'?mode=ro',uri=True)) as src, closing(sqlite3.connect(path)) as dst:
            src.backup(dst)
        with closing(Store(path)) as store, patch.object(client,'call',side_effect=call), patch.object(client.session,'send',side_effect=inspect_request), patch.object(client,'decompose',return_value=([dict(id='q',kind='query',quote=question,goal=question)],{})), patch.object(client,'plan',return_value=([],dict(queries=[query],intent_check={}))):
            result=Engine(store,client,QWEN_MODEL,CachedCorpus()).turn('verify',question)
        if not captured or set(result['ids'])!=set(expected_core+expected_context):
            raise AssertionError('未完成回答调用或回执与请求体不一致')
        args.out.parent.mkdir(parents=True,exist_ok=True)
        dump(args.out,dict(question=question,query=slate['rewrite'],live_answer=args.live_answer,candidates=classified,
                           reader_requests=captured,receipt_ids=result['ids'],answer=result['answer']))
        print(len(classified),'candidates;',len(expected_core),'keep;',expected_context,'background;',len(captured),'reader request(s)')


if __name__=='__main__':
    main()

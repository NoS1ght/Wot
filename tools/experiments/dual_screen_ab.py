"""Compare the two reader paths with a frozen query and eligible candidate set."""
import argparse
import json
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing, ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from v3.src.backend import engine, evidence, models
from v3.src.backend.engine import Engine
from v3.src.backend.store import Store


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True))


def run_arm(db, trace, settings, direct, guard):
    cfg=dict(settings, WOT_DUAL_DIRECT=str(int(direct)), WOT_CONTEXT_CACHE='0', WOT_ASYNC_MEMORY='0')
    client=models.Client(cfg)
    root,=trace['retrieval']['steps']
    scope=root['outcome']
    if not scope.get('scoring',{}).get('dual_lookup') or trace.get('proposed_operations'):
        raise ValueError('需要仅含一项普通双路查询的记录')
    with closing(client.session), closing(Store(db)) as store, ExitStack() as patches:
        rows={m['id']:m for m in store.memories()}
        readable={r[0] for r in store.db.execute('select id from readable_revisions')}
        def frozen(store,index,plan,query,hybrid,previous,anchor,start,end,cursor=0,**kwargs):
            guard()
            if query!=root['query'] or cursor or not set(scope['hits'])<=readable.intersection(rows):
                raise ValueError('回放的查询或可读候选集发生变化')
            kwargs['review_scope'].update(scope['hits'])
            return [dict(rows[i]) for i in scope['hits']],deepcopy(scope)
        patches.enter_context(patch.object(evidence,'execute',frozen))
        arrange=engine.arrange
        def fixed_order(*args,**kwargs):
            ordered,decisions=arrange(*args,**kwargs)
            by_id={item['id']:(item,block) for item,block in ordered}
            ids=trace['candidate_ids']
            if set(by_id)!=set(ids):
                raise ValueError(f'当前可送入的候选集与存档不同：{list(by_id)} / {ids}')
            return [by_id[mid] for mid in ids],decisions
        patches.enter_context(patch.object(engine,'arrange',fixed_order))
        patches.enter_context(patch.object(client,'decompose',return_value=(deepcopy(trace['intent_items']),{})))
        patches.enter_context(patch.object(client,'plan',return_value=([],dict(queries=deepcopy(trace['query_plans']),intent_check=trace['intent_check']))))
        call=client.call
        def guarded_call(*args,**kwargs):
            guard()
            return call(*args,**kwargs)
        patches.enter_context(patch.object(client,'call',guarded_call))
        started=time.monotonic()
        result=Engine(store,client).turn('frozen-comparison',trace['input'],request_id='fixed-comparison',strategy='relevance',evidence_filter_mode='fast')
        wall=round(time.monotonic()-started,3)
        saved=json.loads(store.db.execute('select trace from logs.turn_context order by turn_id desc limit 1').fetchone()[0])
        if saved['candidate_ids']!=trace['candidate_ids']:
            raise ValueError(f"候选不一致：实际 {saved['candidate_ids']}，期望 {trace['candidate_ids']}")
        audit=saved['evidence_filter']
        return dict(mode='direct' if direct else 'screened',seconds=wall,candidates=saved['candidate_ids'],
                    selected=saved['selected_ids'],sent=saved['evidence_ids'],answer=result['answer'],
                    cited=saved['cited'],filter_status=audit['status'],filter_ms=audit['elapsed_ms'],
                    batches=[b['status'] for b in audit['batches']],answer_ms=result['metrics']['answer_ms'],
                    usage=result['metrics'].get('answer_usage'),tiers=saved.get('evidence_tiers'))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--turn',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    path=args.runtime/'data/live.sqlite3'
    with readonly(args.runtime/'logs/turns.sqlite3') as logs:
        trace=json.loads(logs.execute('select trace from turn_context where turn_id=?',(args.turn,)).fetchone()[0])
    with tempfile.TemporaryDirectory() as tmp:
        seed=Path(tmp)/'seed.sqlite3'
        with readonly(path) as live, closing(sqlite3.connect(seed)) as copy:
            live.backup(copy)
            epoch=copy.execute("select value from meta where key='privacy_epoch'").fetchone()
        def guard():
            with readonly(path) as live:
                if live.execute("select value from meta where key='privacy_epoch'").fetchone()!=epoch:
                    raise RuntimeError('原库的可读权限已经变化')
        results=[]
        for direct in (False,True):
            folder=Path(tmp)/str(direct)
            folder.mkdir()
            db=folder/'case.sqlite3'
            shutil.copyfile(seed,db)
            results.append(run_arm(db,trace,models.config(),direct,guard))
            args.out.parent.mkdir(parents=True,exist_ok=True)
            args.out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
            print(results[-1]['mode'],results[-1]['seconds'],results[-1]['filter_status'],flush=True)


if __name__=='__main__':
    main()

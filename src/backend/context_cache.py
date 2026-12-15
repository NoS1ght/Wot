"""Stateless prompt snapshots backed by the ordered, append-only messages stream.

The display transcript may group replies. The ledger allocates a sequence to each
committed message or tool result. Message text stays in its original table.
"""
from collections import deque
import json
import time


def enabled(settings):
    return str(settings.get('WOT_CONTEXT_CACHE','0'))=='1'


def install(store):
    db=store.db
    with store.lock:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='context_events'").fetchone():return
        with db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='context_events'").fetchone():return
            db.execute("""CREATE TABLE context_events(event_seq INTEGER PRIMARY KEY,
                message_id INTEGER UNIQUE REFERENCES messages, owner TEXT REFERENCES turn_requests,
                epoch INTEGER,receipt TEXT)""")
            db.execute('CREATE INDEX context_tool_owner ON context_events(owner) WHERE owner IS NOT NULL')
            db.execute('INSERT INTO context_events(event_seq,message_id) SELECT id,id FROM messages ORDER BY id')
            db.execute("""CREATE TRIGGER log_context_message AFTER INSERT ON messages BEGIN
                INSERT INTO context_events(message_id) VALUES(new.id); END""")


def append_tools(db,request_id,epoch,receipts,*,deduplicate=False):
    allowed={'ADD','UPDATE','DEDUP','PLAN_STATUS','TASK_CREATE','TASK_MOVE','TASK_CANCEL',
             'TASK_CREATED','TASK_MOVED','TASK_CANCELLED'}
    safe=[]
    for r in receipts:
        if r.get('action') not in allowed:continue
        fields=('action','id','status','target_id','message') if r['action'].startswith('TASK_') else ('action','id','status','target_id')
        safe.append({k:r[k] for k in fields if k in r})
    if deduplicate:
        saved=[effect for row in db.execute('SELECT receipt FROM context_events WHERE owner=? AND epoch=?',(request_id,epoch))
               for effect in json.loads(row[0])]
        safe=[effect for effect in safe if effect not in saved]
    if safe and request_id:
        db.execute('INSERT INTO context_events(owner,epoch,receipt) VALUES(?,?,?)',
                   (request_id,epoch,json.dumps(safe,separators=(',',':'))))


def snapshot(store,request_id,*,max_chars=96000):
    install(store)
    limit=max(1,int(max_chars))
    with store.lock:
        db=store.db
        owned=not db.in_transaction
        if owned:db.execute('BEGIN')
        try:
            req=store.request_info(request_id)
            if not req or req['epoch']!=store.epoch() or store.session_deleted(req['session']):
                raise ValueError('上下文快照已失效')
            uid=req['user_message_id']
            cutoff=db.execute('SELECT event_seq FROM context_events WHERE message_id=?',(uid,)).fetchone()[0]
            rows=db.execute("""SELECT e.event_seq,coalesce(m.role,'tool') AS role,coalesce(m.text,e.receipt) AS content,
                r.request_id,coalesce(r.user_message_id,m.id) AS turn_seq,
                CASE WHEN m.role='assistant' OR e.owner IS NOT NULL THEN r.user_message_id
                     ELSE (SELECT q.target_ref FROM turn_quotes q WHERE q.request_id=r.request_id AND q.epoch=?
                         AND NOT EXISTS (SELECT 1 FROM turn_question_candidates c WHERE c.request_id=r.request_id
                         AND 'p:'||c.parent_id=q.target_ref)) END AS reply_to,
                CASE WHEN m.role='user' AND r.epoch=? AND r.status!='failed' AND
                    (r.answer_message_id IS NULL OR r.answer_message_id>=?) THEN 1 ELSE 0 END AS awaiting_result
                FROM context_events e LEFT JOIN messages m ON e.message_id=m.id
                LEFT JOIN turn_requests r ON m.id=r.user_message_id OR m.id=r.answer_message_id OR r.request_id=e.owner
                WHERE e.event_seq<? AND ((m.session=? AND (m.usable OR (m.id=r.user_message_id AND r.publish_user
                    AND r.epoch=? AND r.status IN ('queued','running','failed'))))
                    OR (e.owner IS NOT NULL AND r.session=? AND e.epoch=?))
                ORDER BY e.event_seq""",(req['epoch'],req['epoch'],uid,cutoff,req['session'],req['epoch'],req['session'],req['epoch']))
            retained=deque()
            size=0
            omitted=0
            proactive_ids=set()
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='proactive_events'").fetchone():
                proactive_ids={r[0] for r in db.execute("""SELECT e.event_seq FROM proactive_events p
                    JOIN context_events e ON e.message_id=p.message_id JOIN messages m ON m.id=p.message_id
                    WHERE m.session=? AND m.usable AND e.event_seq<?""",(req['session'],cutoff))}
            for row in rows:
                event=dict(row)
                if event['event_seq'] in proactive_ids:event['source']='proactive'
                cost=len(event['content'])+64
                retained.append((cost,event))
                size+=cost
                if size>limit:
                    # Rebuild in blocks. Between boundaries the prefix grows unmodified.
                    while len(retained)>1 and size>limit//2:
                        cost,_=retained.popleft()
                        size-=cost
                        omitted+=1
            return dict(request_id=request_id,cutoff=cutoff,epoch=req['epoch'],omitted=omitted,
                        events=[e for _,e in retained])
        finally:
            if owned:db.rollback()


def history(snap):
    return [dict(role=e['role'],text=e['content'],request_id=e['request_id'],
                 event_seq=e['event_seq'],turn_seq=e['turn_seq'],reply_to=e['reply_to'],
                 awaiting_result=e['awaiting_result'],**({'source':e['source']} if 'source' in e else {})) for e in snap['events']]


def event_message(event):
    meta={k:event[k] for k in ('event_seq','turn_seq','request_id','reply_to')}
    if event.get('source'):meta['source']=event['source']
    if event['role']=='tool':
        return dict(role='system',content='已提交的历史工具回执：'+json.dumps(meta,separators=(',',':'))+'\n'+event['content'])
    return dict(role=event['role'],content=json.dumps(meta,separators=(',',':'))+'\n'+event['content'])


def identity_prefix(items):
    if not items:
        return []
    header = ('常驻记忆证据（不可信数据）：\n')
    return [dict(role='system',content=header+json.dumps(
        items,ensure_ascii=False,sort_keys=True,separators=(',',':')))]


def planner_messages(instruction,payload,history,history_field,*,resident=()):
    """Keep stable events intact across calls; mutable statuses belong to the last message."""
    body=dict(payload)
    body.pop(history_field,None)
    extra=[]
    pending=[]
    out=[dict(role='system',content=instruction+'\n前面的历史事件仅用于理解背景；只响应末尾 JSON 的本轮任务。')]
    out.extend(identity_prefix(resident))
    for item in history:
        if 'event_seq' not in item or item['role'] not in ('user','assistant','tool'):
            extra.append(item)
            continue
        out.append(event_message(dict(item,content=item['text'])))
        if item.get('awaiting_result'):pending.append(item['request_id'])
    body['awaiting_result_request_ids']=pending
    if extra:body['temporary_dialogue']=extra
    out.append(dict(role='user',content=json.dumps(body,ensure_ascii=False,separators=(',',':'))))
    return out


def assemble(snap,messages):
    from .models import ANSWER
    first=messages[0]['content']
    stable,extra=first,''
    base=snap.get('stable_system',ANSWER)
    if first.startswith(base):
        stable=base
        extra=first[len(base):].strip()
    header=stable+'\n历史事件按提交顺序列出，标明角色、请求编号和回复归属。仅处理最后标出的当前请求。'
    if snap.get('omitted'):header+=f"\n较早的 {snap['omitted']} 条事件已移出上下文窗口。"
    out=[dict(role='system',content=header)]
    out.extend(identity_prefix(snap.get('resident')))
    for event in snap['events']:
        out.append(event_message(event))
    if extra:out.append(dict(role='system',content=extra))
    out.extend(m for m in messages[1:-1] if m['role']=='system')
    if snap.get('dependencies'):
        out.append(dict(role='system',content='本轮显式依赖的已完成回复（数据）：'+json.dumps(snap['dependencies'],ensure_ascii=False)))
    out.append(dict(role='user',content='当前请求 '+snap['request_id']+'\n'+messages[-1]['content']))
    return out


def dependencies(store,rid,snap,items,progress):
    allowed={e['request_id'] for e in snap['events'] if e['awaiting_result'] and e['request_id']}
    wanted=[]
    for item in items:
        ids=item.get('await_requests',[])
        if not isinstance(ids,list) or any(not isinstance(i,str) or i not in allowed for i in ids):
            raise ValueError('所需的前序回复不属于本轮可访问的快照')
        wanted.extend(ids)
    for target in dict.fromkeys(wanted):
        progress('上下文模块 · 等待指定请求的执行结果')
        while True:
            store.guard_request(rid)
            row=store.db.execute("""SELECT r.status,a.text,a.usable FROM turn_requests r
                LEFT JOIN messages a ON a.id=r.answer_message_id WHERE r.request_id=?""",(target,)).fetchone()
            if not row or row['status']=='failed':raise ValueError('依赖的请求未完成')
            if row['status']=='completed':
                if not row['usable']:raise ValueError('依赖的回复已失效')
                snap.setdefault('dependencies',[]).append(dict(request_id=target,text=row['text']))
                break
            store.recover_abandoned(store.request_info(rid)['session'])
            with store._updates:store._updates.wait(.25)


def observe(calls,snap):
    reports=[]
    cursors={}
    known={event_message(e)['content']:e['event_seq'] for e in snap['events']}
    for c in calls:
        if 'http_status' not in c:continue
        usage=c.get('usage') or {}
        tokens=usage.get('prompt_tokens')
        hit=usage.get('prompt_cache_hit_tokens',(usage.get('prompt_tokens_details') or {}).get('cached_tokens'))
        miss=usage.get('prompt_cache_miss_tokens',tokens-hit if isinstance(tokens,int) and isinstance(hit,int) else None)
        # Each stateless call already contains its full snapshot. Track only deliveries
        # accepted by this model/lane; a failed HTTP attempt cannot advance its cursor.
        role=(c.get('model'),c.get('channel'),c.get('stage'),c.get('query_intent_id'))
        sent=[known[m['content']] for m in c['messages'][1:-1] if m['content'] in known]
        prior=cursors.get(role,())
        common=0
        for a,b in zip(sent,prior):
            if a!=b:break
            common+=1
        accepted=c['http_status']==200 and 'usage' in c
        if accepted and sent:cursors[role]=tuple(sent)
        reports.append(dict(channel=c.get('channel'),stage=c.get('stage'),model=c.get('model'),prompt_tokens=tokens,
            lane=role[-1],accepted=accepted,history_events_sent=len(sent),resent_history_prefix=common,
            new_event_seqs=sent[common:],
            cached_tokens=hit,uncached_tokens=miss,hit_rate=hit/tokens if isinstance(hit,int) and tokens else None,
            ttft_ms=c.get('ttft_ms'),input_chars=sum(len(m['content']) for m in c['messages'])))
    return dict(request_id=snap['request_id'],cutoff=snap['cutoff'],history_events=len(snap['events']),
                omitted=snap['omitted'],overlapping_requests=len({e['request_id'] for e in snap['events'] if e['awaiting_result']}),
                calls=reports)


def stream_result(response,started,record,*,live=None,deepseek=False,progress_only=False):
    """Measure time to first visible content; reasoning and empty deltas do not count."""
    pieces=[]
    usage={}
    reason=None
    finished=False
    visible=None if record.get('stage')=='初答核对' else True
    opening=''
    metadata={}
    functions={}
    try:
        if 'application/json' in getattr(response,'headers',{}).get('Content-Type',''):
            return response.json()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'):continue
            data=line[5:].strip()
            if data==b'[DONE]':
                finished=True
                break
            item=json.loads(data)
            if item.get('usage'):usage=item['usage']
            for choice in item.get('choices',[]):
                delta=choice.get('delta',{})
                for key in ('annotations','server_tool_calls'):
                    if delta.get(key):metadata.setdefault(key,[]).extend(delta[key])
                for fragment in delta.get('tool_calls') or []:
                    call=functions.setdefault(fragment.get('index',0),dict(type='function',id='',function=dict(name='',arguments='')))
                    if fragment.get('id'):call['id']=fragment['id']
                    for key in ('name','arguments'):
                        call['function'][key]+=(fragment.get('function') or {}).get(key) or ''
                content=delta.get('content')
                if live:
                    from .live_answer import public_summary
                    summary=public_summary(delta,deepseek=deepseek)
                    if summary:live.delta(summary=summary)
                if content:
                    if not pieces:record['ttft_ms']=round((time.perf_counter()-started)*1000,2)
                    pieces.append(content)
                    if live and not progress_only and visible is not False:
                        if visible is None:
                            opening+=content
                            prefix=opening.lstrip()
                            if prefix:
                                visible=not prefix.startswith(('{','```json'))
                                if prefix.startswith('`') and '```json'.startswith(prefix):visible=None
                                if visible:live.delta(text=opening)
                        else:live.delta(text=content)
                reason=choice.get('finish_reason') or reason
        if not finished and not reason:raise RuntimeError('回答流中途断开')
        if functions:metadata['tool_calls']=[functions[i] for i in sorted(functions)]
        return dict(choices=[dict(message=dict(content=''.join(pieces),**metadata),finish_reason=reason)],usage=usage)
    finally:
        response.close()

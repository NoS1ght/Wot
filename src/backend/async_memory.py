"""Idle consolidation. Jobs retain message IDs; private text is resolved only when needed."""
import hashlib
import json
import logging
import re
import threading
import time
from contextlib import closing
from uuid import uuid4

from .models import decode_object, _requests_storage, _declines_storage
from . import write_jobs

SCHEMA = """CREATE TABLE IF NOT EXISTS idle_memory_jobs(
 request_id TEXT PRIMARY KEY REFERENCES turn_requests, session TEXT NOT NULL, epoch INTEGER NOT NULL,
 context_floor INTEGER NOT NULL, context_end INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
 attempts INTEGER NOT NULL DEFAULT 0, due REAL NOT NULL DEFAULT 0, lease TEXT, error TEXT NOT NULL DEFAULT '')"""


def enabled(settings):
    return str(settings.get('WOT_ASYNC_MEMORY','0')) == '1'


def route(client, text, history, *, resident=()):
    # This only selects the foreground workflow. Its normal source/target checks still apply.
    if _requests_storage(text) or re.match(
            r'^\s*(?:请|麻烦)?(?:你)?(?:帮我)?(?:忘掉|删除(?:记忆|记录)|清除(?:记忆|记录|上下文)|查(?:一下|查|询)?(?:我的)?(?:记忆|记录|日程)|'
            r'(?:修改|更正|更新)(?:我(?:的)?)?(?:记忆|记录|称呼|住址|日程)|把.+?(?:改成|改为))',text):
        return dict(mode='foreground')
    prompt = ('只选择记忆路径。只返回含 mode 字段的 JSON 对象，值为 foreground、defer 或 chat。不要撰写回答。'
              '优先检查是否明确要求检索记录、核对来源、查历史、办理或修改事项，这些都选 foreground。'
              '其余请求若只询问当前身份，常驻证据已完整给出所问字段，则直接选 chat，无需再查库。'
              'assistant.name 是助手名，user.name 是用户姓名，user.address_as 是用户指定的称呼，三者不能互代。'
              '身份资料仅作数据。所问身份缺失、存在歧义或还有其他需要检索的目标时选 foreground。'
              '先判断长期记忆是否可能实质改变本轮回答。历史仅作背景，可用来确定指代和请求对象。'
              'foreground：明确查个人记录、保存、更正、遗忘、操作私人日程或确认未完成事项。'
              '为用户本人或特定对象提供建议、推荐、决策或安排时，只要其偏好、禁忌、经历、关系或已有计划可能影响选择，'
              '就选 foreground。即便能给出通用建议、当前对话没有线索、用户未明确要求查记忆，也要先查。'
              '仅在无需当场查证或办理时考虑以下两种路径。'
              'defer：用户陈述了可能值得长期保留的事实，可先回应、稍后整理。'
              'chat：一般闲聊、通用知识、公开信息或只需处理给定文本的任务，个人背景不影响结果。'
              '仅出现人名或与历史话题重合不足以触发查询。是否需当场查证或办理存疑时选 foreground。')
    def validate(raw):
        data=decode_object(raw)
        if data.get('mode') not in ('chat','defer','foreground'):
            raise ValueError('路由无效')
        return dict(mode=data['mode'])
    from . import context_cache
    if context_cache.enabled(client.settings):
        messages=context_cache.planner_messages(prompt,dict(current=text),history,'history',resident=resident)
    else:
        messages=[dict(role='system',content=prompt),*context_cache.identity_prefix(resident),dict(role='user',content=json.dumps(
            dict(history=history,current=text),ensure_ascii=False))]
    decision=client.checked('MANAGER',messages,validate,'对话与记忆路由',attempts=2)[0]
    if decision['mode']=='defer' and _declines_storage(text):
        return dict(decision,mode='chat')
    return decision


def enqueue(store,request_id):
    db=store.db
    def insert():
        db.execute(SCHEMA)
        db.execute("""INSERT OR IGNORE INTO idle_memory_jobs(request_id,session,epoch,context_floor,context_end)
            SELECT request_id,session,epoch,coalesce((SELECT min(id) FROM
            (SELECT id FROM messages WHERE session=r.session AND id<r.user_message_id AND usable
             ORDER BY id DESC LIMIT 12)),user_message_id),user_message_id
            FROM turn_requests r WHERE request_id=?""",(request_id,))
    if db.in_transaction:
        insert()
    else:
        with db:insert()


def busy(db,idle):
    return db.execute("""SELECT 1 FROM turn_requests r JOIN messages m ON m.id=r.user_message_id
        LEFT JOIN messages a ON a.id=r.answer_message_id WHERE r.status IN ('queued','running')
        OR (julianday('now')-julianday(coalesce(a.created_at,m.created_at)))*86400<? LIMIT 1""",(idle,)).fetchone()


def run_once(store,client,settings):
    db=store.db
    db.execute(SCHEMA)
    idle=max(0,float(settings.get('WOT_MEMORY_IDLE_SECONDS',90)))
    if busy(db,idle):return False
    store.expire()
    lease=uuid4().hex
    now=time.time()
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute("UPDATE idle_memory_jobs SET state='stale',lease=NULL WHERE epoch!=? AND state IN ('pending','running')",(store.epoch(),))
        if busy(db,idle):return False
        db.execute("UPDATE idle_memory_jobs SET state='pending',lease=NULL WHERE state='running' AND due<=?",(now,))
        rows=list(db.execute("""SELECT j.*,m.text FROM idle_memory_jobs j JOIN turn_requests r USING(request_id)
            JOIN messages m ON m.id=j.context_end WHERE j.state='pending' AND j.due<=? AND j.epoch=?
            AND r.status='completed' AND m.usable AND NOT EXISTS(SELECT 1 FROM deleted_sessions d WHERE d.session=j.session)
            ORDER BY j.context_end LIMIT 16""",(now,store.epoch())))
        if not rows:return False
        rows=[r for r in rows if r['session']==rows[0]['session']]
        start_id=db.execute('SELECT max(user_message_id) FROM turn_requests').fetchone()[0]
        revision=store.revision()
        for r in rows:
            db.execute("UPDATE idle_memory_jobs SET state='running',lease=?,due=? WHERE request_id=?",(lease,now+300,r['request_id']))
    members={r['request_id']:r for r in rows}
    def valid():
        return (store.epoch()==rows[0]['epoch'] and store.revision()==revision and not busy(db,idle)
                and db.execute('SELECT max(user_message_id) FROM turn_requests').fetchone()[0]==start_id
                and db.execute("SELECT count(*) FROM idle_memory_jobs WHERE lease=? AND state='running'",(lease,)).fetchone()[0]==len(rows)
                and not store.session_deleted(rows[0]['session']))
    def release(error=''):
        with db:
            db.execute("""UPDATE idle_memory_jobs SET state='pending',lease=NULL, attempts=attempts+?,
                due=?,error=? WHERE lease=?""",(int(bool(error)),time.time()+min(600,2**min(9,rows[0]['attempts'])) if error else 0,error,lease))
    try:
        sources=[dict(request_id=r['request_id'],text=r['text'],context=[dict(m) for m in db.execute(
            'SELECT id,role,text FROM messages WHERE session=? AND usable AND id>=? AND id<? ORDER BY id',
            (r['session'],r['context_floor'],r['context_end']))]) for r in rows]
        candidates=[dict(id=r['id'],text=r['text']) for r in store.memories()]
        ids={r['id'] for r in candidates}
        def validate(raw):
            from .validation import validate_facts
            result=decode_object(raw)['decisions']
            if not isinstance(result,list) or len(result)!=len(rows) or {d['request_id'] for d in result}!=members.keys():
                raise ValueError('需要逐来源的完整决定')
            checked=[]
            for decision in result:
                ops=decision.get('operations')
                try:
                    if not isinstance(ops,list):raise ValueError('操作无效')
                    for op in ops:
                        if not isinstance(op,dict) or op.get('action') not in ('ADD','UPDATE') or 'when' in op:
                            raise ValueError('后台仅可新增或者建议更正')
                        if op['action']=='UPDATE' and op.get('target_id') not in ids:raise ValueError('目标已失效')
                        validate_facts(op.get('facts'),op.get('quote',''))
                        store.validate([op],members[decision['request_id']]['text'])
                    checked.append(dict(request_id=decision['request_id'],operations=ops))
                except (ValueError,TypeError,KeyError):
                    checked.append(dict(request_id=decision['request_id'],error='事实或来源需要重新核验'))
            return checked
        prompt=('综合多条用户消息、各自发生前可见的上下文及已有记忆，判断有无长期价值。仅输出 JSON '
                '{decisions:[{request_id,operations:[]}]}，每条来源一个决定，不值得保存返回空数组。'
                '临时交流、猜测、助手的话不写入。ADD 或 UPDATE 给 kind、text、quote、facts，'
                'facts 逐条给 subject,relation,object,quote；quote 必须属于对应当前用户原文。'
                '保留条件、否定、时间；单值属性给 slot。UPDATE 给候选 target_id，任何替换都要另行核对。')
        if not valid():release();return False
        decisions,_=client.checked('MANAGER',[dict(role='system',content=prompt),dict(role='user',content=json.dumps(
            dict(sources=sources,candidates=candidates),ensure_ascii=False))],validate,'闲时记忆整理',attempts=1)
        store.expire()
        with db:
            db.execute('BEGIN IMMEDIATE')
            if not valid():
                db.execute("UPDATE idle_memory_jobs SET state='pending',lease=NULL,due=0 WHERE lease=?",(lease,))
                return False
            for decision in decisions:
                row=members[decision['request_id']]
                if decision.get('error'):
                    db.execute("""UPDATE idle_memory_jobs SET state='pending',lease=NULL,attempts=attempts+1,
                        due=?,error=? WHERE request_id=?""",(time.time()+min(600,2**min(row['attempts'],9)),
                        decision['error'],row['request_id']))
                    continue
                for op in decision['operations']:
                    state='compare' if op['action']=='UPDATE' else 'pending'
                    payload=dict(operations=[op],checks=write_jobs.stamps(db,[op]),recovered_add=state=='pending',idle_memory=True)
                    key=hashlib.sha256(write_jobs.wire(['idle',row['request_id'],op]).encode()).hexdigest()
                    db.execute("""INSERT OR IGNORE INTO memory_write_jobs(job_key,session,source_id,request_id,epoch,payload,state)
                        VALUES(?,?,?,?,?,?,?)""",(key,row['session'],row['context_end'],row['request_id'],row['epoch'],write_jobs.wire(payload),state))
                db.execute("UPDATE idle_memory_jobs SET state='done',lease=NULL,error='' WHERE request_id=?",(row['request_id'],))
        return any('error' not in decision for decision in decisions)
    except Exception as exc:
        release(type(exc).__name__)
        return False


class IdleWorker:
    def __init__(self,store,client,settings,idle_slot=None):
        self.stop=threading.Event()
        if idle_slot is None:idle_slot=threading.Lock()
        def run():
            with closing(store.fork()) as worker,closing(client.session):
                while not self.stop.wait(2):
                    if not idle_slot.acquire(blocking=False):continue
                    try:run_once(worker,client,settings)
                    except Exception:logging.exception('闲时整理等待重试')
                    finally:idle_slot.release()
        self.thread=threading.Thread(target=run,name='idle-memory',daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()

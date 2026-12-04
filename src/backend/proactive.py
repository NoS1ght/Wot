"""Durable idle conversation scheduling for the single local user."""
import json
import logging
import math
import random
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from .models import decode_object
from .secretary import LOCAL

SCHEMA = """
CREATE TABLE IF NOT EXISTS proactive_schedule(
 id INTEGER PRIMARY KEY CHECK(id=1), session TEXT NOT NULL, anchor TEXT NOT NULL,
 epoch INTEGER NOT NULL, due REAL NOT NULL, sent INTEGER NOT NULL DEFAULT 0,
 lease TEXT, lease_until REAL NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS proactive_events(message_id INTEGER PRIMARY KEY REFERENCES messages,
 source TEXT NOT NULL DEFAULT 'proactive', anchor TEXT NOT NULL, ordinal INTEGER NOT NULL, UNIQUE(anchor,ordinal));
"""


def configured(settings):
    if str(settings.get('WOT_PROACTIVE','0'))!='1':return False
    try:
        sigma=float(settings.get('WOT_PROACTIVE_SIGMA_HOURS',2))
        cooldown=float(settings.get('WOT_PROACTIVE_COOLDOWN_HOURS',6))
        if any(not math.isfinite(v) or v<0 for v in (sigma,cooldown)) or int(settings.get('WOT_PROACTIVE_MAX',1))<0:
            raise ValueError
        quiet_end(time.time(),settings.get('WOT_PROACTIVE_QUIET','22:00-08:00'))
    except (ValueError,TypeError,OverflowError):
        logging.getLogger(__name__).warning('主动对话配置无效，本次启动仅停用主动对话')
        return False
    return True


def sample_delay(settings,gauss=random.gauss):
    sigma=float(settings.get('WOT_PROACTIVE_SIGMA_HOURS',2))
    if not math.isfinite(sigma) or sigma<0:raise ValueError('标准差必须为非负有限数')
    while True:
        h=gauss(5,sigma)
        if h>=1:return h*3600


def quiet_end(ts,window):
    if not window or window=='off':return None
    left,right=(datetime.strptime(v.strip(),'%H:%M').time() for v in window.split('-'))
    current=datetime.fromtimestamp(ts,LOCAL)
    now=current.time()
    if left==right:return None
    quiet=(left<=now<right) if left<right else (now>=left or now<right)
    if quiet:
        day=current.date()+timedelta(days=int(left>right and now>=left))
        return datetime.combine(day,right,LOCAL).timestamp()


def latest(db):
    return db.execute("""SELECT * FROM (
        SELECT 'r:'||r.request_id AS anchor,r.session,u.created_at,u.id AS sequence FROM turn_requests r
        JOIN messages u ON u.id=r.user_message_id WHERE r.publish_user AND
        (u.usable OR r.epoch=(SELECT value FROM meta WHERE key='privacy_epoch') AND r.status IN ('running','queued','failed'))
        UNION ALL SELECT 'c:'||c.submission_id,r.session,c.created_at,r.user_message_id FROM live_clarifications c
        JOIN turn_requests r USING(request_id) WHERE c.followup_id IS NULL AND c.text IS NOT NULL) AS session_owner
        WHERE NOT EXISTS(SELECT 1 FROM deleted_sessions d WHERE d.session=session_owner.session)
        ORDER BY created_at DESC,sequence DESC,anchor DESC LIMIT 1""").fetchone()


def reschedule(store,user,settings,gauss=random.gauss):
    due=datetime.fromisoformat(user['created_at']).timestamp()+sample_delay(settings,gauss)
    previous=store.db.execute("""SELECT p.ordinal,m.created_at FROM proactive_events p
        JOIN messages m ON m.id=p.message_id WHERE p.anchor=? ORDER BY p.ordinal DESC LIMIT 1""",
        (user['anchor'],)).fetchone()
    if previous:
        cooldown=float(settings.get('WOT_PROACTIVE_COOLDOWN_HOURS',6))*3600
        due=max(due,datetime.fromisoformat(previous['created_at']).timestamp()+cooldown)
    store.db.execute("""INSERT OR REPLACE INTO proactive_schedule(id,session,anchor,epoch,due,sent)
        VALUES(1,?,?,?,?,?)""",(user['session'],user['anchor'],store.epoch(),due,previous['ordinal'] if previous else 0))


def occupied(db):
    return (db.execute("SELECT 1 FROM turn_requests WHERE status IN ('queued','running') LIMIT 1").fetchone()
            or db.execute("SELECT 1 FROM memory_write_jobs WHERE state IN ('pending','compare') AND due<=? LIMIT 1",(time.time(),)).fetchone()
            or db.execute("SELECT 1 FROM pending_changes LIMIT 1").fetchone())


def tick(store,client,settings,*,now=None,gauss=random.gauss):
    if str(settings.get('WOT_PROACTIVE','0'))!='1':return False
    db=store.db
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='proactive_schedule'").fetchone():
        db.executescript(SCHEMA)
    clock=time.time if now is None else lambda: now
    stamp=clock()
    maximum=max(0,int(settings.get('WOT_PROACTIVE_MAX',1)))
    cooldown=max(0,float(settings.get('WOT_PROACTIVE_COOLDOWN_HOURS',6)))*3600
    quiet=settings.get('WOT_PROACTIVE_QUIET','22:00-08:00')
    lease=uuid4().hex
    with db:
        db.execute('BEGIN IMMEDIATE')
        user=latest(db)
        if not user:
            db.execute('DELETE FROM proactive_schedule')
            return False
        entry=db.execute('SELECT * FROM proactive_schedule WHERE id=1').fetchone()
        if not entry or entry['anchor']!=user['anchor']:
            reschedule(store,user,settings,gauss)
            return False
        if entry['epoch']!=store.epoch():
            db.execute('UPDATE proactive_schedule SET epoch=?,lease=NULL,lease_until=0 WHERE id=1',(store.epoch(),))
            return False
        if entry['due']>stamp or entry['sent']>=maximum or entry['lease_until']>stamp:return False
        until=quiet_end(stamp,quiet)
        if until or occupied(db):
            db.execute('UPDATE proactive_schedule SET due=?,lease=NULL,lease_until=0 WHERE id=1',(until or stamp+60,))
            return False
        db.execute('UPDATE proactive_schedule SET lease=?,lease_until=? WHERE id=1',(lease,stamp+600))
    def eligible():
        current=latest(db)
        return (current and current['anchor']==entry['anchor'] and store.epoch()==entry['epoch']
            and not occupied(db) and not quiet_end(clock(),quiet) and db.execute(
                'SELECT 1 FROM proactive_schedule WHERE id=1 AND lease=?',(lease,)).fetchone())
    def ask(prompt,payload,validator,stage):
        if not eligible():raise RuntimeError('主动计划已经变化')
        return client.checked('MANAGER',[dict(role='system',content=prompt),dict(role='user',content=json.dumps(
            payload,ensure_ascii=False))],validator,stage,attempts=1)[0]
    try:
        store.expire()
        if not eligible():raise RuntimeError('主动计划已经变化')
        session=user['session']
        sources={'D'+str(r[0]):r[1]+'：'+r[2] for r in reversed(list(db.execute(
            'SELECT id,role,text FROM messages WHERE session=? AND usable ORDER BY id DESC LIMIT 12',(session,))))}
        def plan(raw):
            value=decode_object(raw)
            tools=value.get('tools')
            if not isinstance(tools,list) or any(t not in ('memory','agenda','tasks') for t in tools):raise ValueError('工具无效')
            if 'memory' in tools and not (isinstance(value.get('query'),str) and value['query'].strip()):raise ValueError('缺少查询')
            return value
        reference=dict(now=datetime.fromtimestamp(stamp,LOCAL).isoformat(),recent=sources)
        choice=ask('选择是否需要只读工具。返回 JSON {tools:[],query:""}，可选 memory、agenda、tasks。仅有实际信息缺口时查询。',reference,plan,'主动话题规划')
        if 'memory' in choice['tools']:
            from .retrieval import Index
            rows,_=Index(store).search(choice['query'],hybrid=False)
            sources.update({'M'+str(r['id']):r['text'] for r in rows})
        if 'tasks' in choice['tools']:
            sources.update({'T'+str(r[0]):r[1]+' '+r[2] for r in db.execute(
                "SELECT id,title,due FROM tasks WHERE session=? AND status='pending' ORDER BY due",(session,))})
        if 'agenda' in choice['tools']:
            sources.update({'M'+str(r[0]):r[1] for r in db.execute("""SELECT m.id,m.text FROM memories m
                JOIN memory_versions v ON v.revision_id=m.id LEFT JOIN current_plan_status p ON p.memory_id=v.memory_id
                WHERE m.active AND m.state='plan' AND coalesce(p.status,'') NOT IN ('cancelled','completed','submitted')
                AND (m.event_end IS NULL OR m.event_end>=?) AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))""",
                (datetime.fromtimestamp(stamp,LOCAL).date().isoformat(),))})
        def message(raw):
            value=decode_object(raw)
            body=value.get('message')
            refs=value.get('sources')
            if not isinstance(body,str) or len(body)>1000 or not isinstance(refs,list) or any(k not in sources for k in refs):
                raise ValueError('主动消息或依据无效')
            return body.strip(),refs
        body,refs=ask('根据当前时间和真实材料决定是否主动交流。返回 JSON {message,sources:[依据编号]}。'
                 '提到个人情况、提醒或进展须有直接材料，未知状态用开放问题。避免重复打扰，不执行任何变更。无合适话题返回空字符串。',
                 dict(now=reference['now'],sources=sources),message,'生成主动消息')
        if body:
            def verify(raw):
                check=decode_object(raw)
                if type(check.get('supported'))!=bool or not isinstance(check.get('claims'),list):
                    raise ValueError('主动消息核验格式错误')
                if not check['supported']:return False
                covered=set()
                for claim in check['claims']:
                    key,quote=claim.get('ref'),claim.get('quote')
                    if key not in sources or not isinstance(quote,str) or not quote.strip() or quote not in sources[key]:
                        raise ValueError('主动消息缺少可追溯依据')
                    covered.add(key)
                return set(refs)<=covered
            approved=ask('独立审查候选主动消息。只返回 JSON {supported,claims:[{ref,quote}]}。'
                '逐条检查关于用户的陈述以及问题暗含的前提，核对人、时间、否定和状态。每项须引用来源编号和逐字原句。'
                '没有直接依据或关联不清时 supported=false。没有事实前提的开放问题可以 claims=[]。',
                dict(candidate=body,sources=sources,now=reference['now']),verify,'核验主动消息')
            if not approved:body=''
        with db:
            db.execute('BEGIN IMMEDIATE')
            if not eligible():
                db.execute("UPDATE proactive_schedule SET lease=NULL,lease_until=0,due=? WHERE lease=?",(clock()+60,lease))
                return False
            if body:
                mid=db.execute("INSERT INTO messages(session,role,text,created_at) VALUES(?,'assistant',?,?)",
                    (session,body,datetime.fromtimestamp(clock(),timezone.utc).isoformat())).lastrowid
                db.execute("INSERT INTO proactive_events VALUES(?,'proactive',?,?)",(mid,entry['anchor'],entry['sent']+1))
            db.execute("""UPDATE proactive_schedule SET sent=sent+?,due=?,lease=NULL,lease_until=0,attempts=0
                WHERE lease=?""",(int(bool(body)),clock()+max(cooldown,sample_delay(settings,gauss)),lease))
        if body:store._notify()
        return bool(body)
    except Exception as exc:
        with db:
            db.execute("""UPDATE proactive_schedule SET lease=NULL,lease_until=0,attempts=attempts+1,due=?
                WHERE lease=?""",(clock()+min(3600,60*2**min(entry['attempts'],6)),lease))
        logging.getLogger(__name__).info('主动计划稍后复核 (%s)',type(exc).__name__)
        return False


class Worker:
    def __init__(self,store,client,settings,idle_slot=None):
        store.db.executescript(SCHEMA)
        # The same transaction that accepts user input replaces the old timer.
        store._proactive_settings=settings
        self.stopped=threading.Event()
        if idle_slot is None:idle_slot=threading.Lock()
        def run():
            with closing(store.fork()) as worker,closing(client.session):
                while not self.stopped.wait(2):
                    if not idle_slot.acquire(blocking=False):continue
                    try:tick(worker,client,settings)
                    except Exception:logging.exception('主动计划调度失败')
                    finally:idle_slot.release()
        self.thread=threading.Thread(target=run,daemon=True,name='proactive-chat')
        self.thread.start()

    def close(self):
        self.stopped.set()
        self.thread.join()

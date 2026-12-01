"""秘书设置、事务回执及到期投递。时间统一保存为北京时间。"""
from datetime import date, datetime, timedelta, timezone
import re
import sqlite3

LOCAL = timezone(timedelta(hours=8))
DEFAULT_STYLE = '你是我的私人秘书。用自然、简洁的中文交流，先回应当前需求。安排事务时说清事项和时间，信息不足时只问需要确认的细节。'

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS styles(memory_id INTEGER PRIMARY KEY REFERENCES memories(id),summary TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY,session TEXT NOT NULL,title TEXT NOT NULL,
 due TEXT NOT NULL,repeat TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'pending');
CREATE INDEX IF NOT EXISTS tasks_due ON tasks(status,due);
CREATE TABLE IF NOT EXISTS deliveries(task_id INTEGER,scheduled TEXT,PRIMARY KEY(task_id,scheduled));
"""

def profile(db):
    row = db.execute("SELECT value FROM settings WHERE name='personality'").fetchone()
    learned = db.execute("""SELECT m.id,s.summary FROM styles s JOIN memories m ON m.id=s.memory_id
        WHERE m.active=1 ORDER BY m.id DESC LIMIT 20""").fetchall()
    return (row[0] if row else DEFAULT_STYLE), [dict(r) for r in learned]

def tasks(db):
    return [dict(r) for r in db.execute("SELECT id,title,due,repeat FROM tasks WHERE status='pending' ORDER BY due,id")]

def apply_task(db, session, op, *, relink=False):
    action = op['action']
    if action == 'TASK_ASK':
        question = op.get('question')
        if not isinstance(question,str) or not question.strip():
            raise ValueError('缺少需要确认的问题。')
        return dict(action=action,message=question[:300])
    if action == 'TASK_LIST':
        rows = tasks(db)
        start = date.fromisoformat(op['start']) if op.get('start') else date.min
        end = date.fromisoformat(op['end']) if op.get('end') else date.max
        if start > end:
            raise ValueError('事务查询的开始日期晚于结束日期。')
        selected = []
        for r in rows:
            due = datetime.fromisoformat(r['due'])
            if due.date()<start and r['repeat']!='once':
                interval = 1 if r['repeat']=='daily' else 7
                days = (start-due.date()).days
                due += timedelta(days=((days+interval-1)//interval)*interval)
            if start<=due.date()<=end:
                selected.append(dict(r,due=due.isoformat(timespec='seconds')))
        rows = sorted(selected,key=lambda r:(r['due'],r['id']))
        return dict(action=action,message='\n'.join(describe(r) for r in rows) or '这段时间没有待办提醒。')
    if action in ('TASK_MOVE','TASK_CANCEL'):
        row = db.execute("SELECT * FROM tasks WHERE id=? AND status='pending'",(op.get('id'),)).fetchone()
        if not row:
            raise ValueError('这项提醒已结束或不存在，请重新查看安排。')
        if action=='TASK_CANCEL':
            db.execute("UPDATE tasks SET status='cancelled' WHERE id=?",(row['id'],))
            return dict(action=action,message=f"已取消 #{row['id']}「{row['title']}」。")
    elif action != 'TASK_CREATE':
        raise ValueError('未知事务操作。')
    due = datetime.fromisoformat(str(op.get('due')))
    if due.tzinfo is None or due <= datetime.now(LOCAL):
        raise ValueError('请指定未来的提醒时间（含时区）。')
    due = due.astimezone(LOCAL).isoformat(timespec='seconds')
    linked_plan = op.get('plan_id') if action=='TASK_CREATE' or relink else None
    if linked_plan is not None and not db.execute('''SELECT 1 FROM memory_versions v JOIN memories m ON m.id=v.revision_id
                WHERE v.memory_id=? AND m.active AND m.state='plan' AND NOT EXISTS
                (SELECT 1 FROM current_plan_status s WHERE s.memory_id=v.memory_id AND s.status='cancelled')''',(linked_plan,)).fetchone():
        raise ValueError('关联日程已失效。')
    if action=='TASK_CREATE':
        title, repeat = op.get('title'), op.get('repeat','once')
        if not isinstance(title,str) or not (1<=len(title.strip())<=200) or repeat not in ('once','daily','weekly'):
            raise ValueError('提醒需要简短事项，周期支持单次、每天或每周。')
        existing = db.execute("""SELECT t.* FROM tasks t LEFT JOIN reminder_plans p ON p.task_id=t.id
            WHERE t.status='pending' AND t.session=? AND t.title=? AND t.due=? AND t.repeat=?
            AND p.memory_id IS ? ORDER BY t.id LIMIT 1""",(session,title.strip(),due,repeat,linked_plan)).fetchone()
        if existing:
            return dict(action=action,message='已有相同安排 '+describe(existing))
        tid = db.execute('INSERT INTO tasks(session,title,due,repeat) VALUES(?,?,?,?)',
                         (session,title.strip(),due,repeat)).lastrowid
        if linked_plan is not None:
            db.execute('INSERT INTO reminder_plans VALUES(?,?)',(tid,linked_plan))
    else:
        tid = row['id']
        db.execute('UPDATE tasks SET due=? WHERE id=?',(due,tid))
        if relink:
            db.execute('DELETE FROM reminder_plans WHERE task_id=?',(tid,))
            if linked_plan is not None:
                db.execute('INSERT INTO reminder_plans(task_id,memory_id) VALUES(?,?)',(tid,linked_plan))
    saved = db.execute('SELECT * FROM tasks WHERE id=?',(tid,)).fetchone()
    return dict(action=action,message=('已安排 ' if action=='TASK_CREATE' else '已改期 ')+describe(saved))

def describe(row):
    cycle = {'once':'单次','daily':'每天','weekly':'每周'}[row['repeat']]
    return f"#{row['id']} · {row['due'][:16].replace('T',' ')}（北京时间，{cycle}） · {row['title']}"

def deliver(db, current=None):
    current = (current or datetime.now(LOCAL)).astimezone(LOCAL)
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM tasks WHERE status='pending' AND due<=? ORDER BY due,id",
                          (current.isoformat(timespec='seconds'),)).fetchall()
        for row in rows:
            due = datetime.fromisoformat(row['due'])
            inserted = db.execute('INSERT OR IGNORE INTO deliveries VALUES(?,?)',(row['id'],row['due']))
            if inserted.rowcount:
                message = '到期提醒　'+describe(row)
                db.execute("INSERT INTO messages(session,role,text,created_at) VALUES(?,'assistant',?,?)",
                           (row['session'],message,current.astimezone(timezone.utc).isoformat()))
            if row['repeat']=='once':
                db.execute("UPDATE tasks SET status='done' WHERE id=?",(row['id'],))
            else:
                step = timedelta(days=1 if row['repeat']=='daily' else 7)
                following = due + ((current-due)//step+1)*step
                db.execute('UPDATE tasks SET due=? WHERE id=?',(following.isoformat(timespec='seconds'),row['id']))



def apply_after_lookup(store, session, op, dependencies, reports, steps):
    """Only schedule relative to a unique, confirmed instant from this query."""
    ask = dict(action='TASK_ASK', message='依赖的时间或操作尚未确认。请提供确切的提醒时间。')
    if op['action']=='TASK_ASK':
        return apply_task(store.db,session,op)
    if op['action'] not in ('TASK_CREATE','TASK_MOVE') or type(op.get('offset_minutes')) is not int:
        return ask
    if any(reports.get(key,{}).get('answer_status')!='found' or
           reports[key]['coverage']!='complete' for key in dependencies):
        return ask
    from .representations import representation
    from .models import active_request
    snapshot_revision=store.revision()
    instants = set()
    plan_ids = set()
    for key in dependencies:
        matched = set()
        for step in steps:
            if step['intent_id'] != key:
                continue
            for revision in step['outcome'].get('exact_ids',[]):
                row = store.db.execute('SELECT * FROM memories WHERE id=? AND active=1',(revision,)).fetchone()
                if not row or (row['kind']=='episode' and store.time_details(row)['certainty']!='confirmed'):
                    continue
                for fact in representation(store.db,revision)['facts']:
                    timing = fact.get('time') or {}
                    if fact['relation'] not in ('deadline','submission') or fact.get('negated') or fact.get('condition'):
                        continue
                    if fact.get('certainty') in ('unknown','tentative'):
                        continue
                    value = timing.get('end') or timing.get('start') or fact['object']
                    if not isinstance(value,str):
                        continue
                    if re.fullmatch(r'\d{4}-\d{2}-\d{2}',value):
                        clocks = re.findall(r'(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)',fact['quote'])
                        if len(clocks)!=1:
                            continue
                        hour,minute=clocks[0]
                        value += f'T{int(hour):02}:{minute}'
                    try:
                        dt = datetime.fromisoformat(value)
                    except ValueError:
                        continue
                    # Require clock-time support in the source, not an invented midnight.
                    if not re.search(rf'(?<!\d)0?{dt.hour}:{dt.minute:02}(?!\d)',fact['quote']):
                        continue
                    if row['state']=='plan':
                        logical=store.db.execute('SELECT memory_id FROM memory_versions WHERE revision_id=?',(revision,)).fetchone()
                        plan_ids.add(logical[0])
                    matched.add(dt if dt.tzinfo else dt.replace(tzinfo=LOCAL))
        if len(matched)!=1:
            return ask
        instants.update(matched)
    if len(instants)!=1 or len(plan_ids)>1:
        return ask
    try:
        due = instants.pop() + timedelta(minutes=op['offset_minutes'])
        with store.lock,store.db:
            store.db.execute('BEGIN IMMEDIATE')
            store.guard_request(active_request.get(),inside_transaction=True)
            if store.revision()!=snapshot_revision:
                return ask
            scheduled=dict(op,due=due.isoformat())
            scheduled.pop('plan_id',None)
            if len(plan_ids)==1:
                scheduled['plan_id']=next(iter(plan_ids))
            return apply_task(store.db,session,scheduled,relink=True)
    except (ValueError,OverflowError) as exc:
        return dict(action='TASK_FAILED',message=f'提醒未完成：{exc}')

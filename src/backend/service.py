"""Application service used by the Streamlit frontend."""
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from . import derive_queue, models, representations, store as storage
from .engine import Engine
from .retrieval import ORIGINAL_BGE, QWEN_MODEL
from .scheduler import start_worker
from .secretary import describe, profile, tasks

RUNTIME = Path(__file__).resolve().parents[2] / 'runtime'


def configuration():
    settings = models.config()
    relevant = {k: v for k, v in settings.items() if k.startswith(('MANAGER_', 'ANSWER_')) or k in ('BGE_MODEL', 'V3_QWEN_PATH', 'MEMORY_EVIDENCE_FILTER','MEMORY_EVIDENCE_TIERS')}
    # Streamlit can reload backend modules without clearing cached resources.
    # Invalidate a service which still holds instances of the previous classes.
    generation=(id(SecretaryService),id(Engine),id(models.Client))
    fingerprint = hashlib.sha256(json.dumps([relevant,generation], sort_keys=True).encode()).hexdigest()
    required = ('MANAGER_BASE_URL', 'MANAGER_MODEL', 'ANSWER_BASE_URL', 'ANSWER_MODEL')
    missing = [key for key in required if not settings.get(key, '').strip()]
    return fingerprint, os.getenv('MEMORY_V3_RUNTIME', str(RUNTIME)), missing


class SecretaryService:
    def __init__(self, runtime):
        root = Path(runtime)
        self._store = storage.Store(root / 'data' / 'live.sqlite3', root / 'logs' / 'turns.sqlite3')
        settings = models.config()
        self._settings = settings
        self._pool = ThreadPoolExecutor(max_workers=4,thread_name_prefix='chat-turn')
        self._jobs_lock = threading.Lock()
        self._active = {}
        self._latest = {}
        self._errors = {}
        self._worker = None
        self._derivations = None
        if settings.get('MANAGER_MODEL') and settings.get('MANAGER_BASE_URL'):
            self._derivations = derive_queue.DerivationWorker(self._store, models.Client(settings))
            self._store._derivation_worker = self._derivations
            self._derivations.wake()
        self._store.schedule_review()

    def epoch(self):
        with self._store.lock:
            self._store.expire()
            return self._store.epoch()

    def sessions(self):
        with self._store.lock:
            return self._store.sessions()

    def _execute_turn(self,args,options,original):
        model=(self._settings.get('BGE_MODEL') or ORIGINAL_BGE) if original else QWEN_MODEL
        with closing(self._store.fork()) as store:
            client=models.Client(self._settings)
            try:
                return Engine(store,client,model).turn(*args,**options)
            finally:
                client.session.close()

    def turn(self,*args,original_retrieval=False,**kwargs):
        kwargs.setdefault('request_id',uuid4().hex)
        try:
            return self._execute_turn(args,kwargs,original_retrieval)
        finally:
            self._after_turn()

    def _after_turn(self):
        self._store.schedule_review()
        if self._derivations:
            self._derivations.wake()
        self.pending_tasks()

    def submit_turn(self,session,text,previous=(),hybrid=True,*,request_id,original_retrieval=False,**options):
        """Persist the input in submission order, then release the UI thread."""
        if not isinstance(text,str) or not text.strip() or len(text)>6000:
            raise ValueError('请输入 1～6000 字符。')
        if not isinstance(request_id,str) or not request_id.strip():
            raise ValueError('消息缺少请求编号。')
        with self._store.lock:
            self._store.recover_abandoned(session)
            req=self._store.reserve_request(session,request_id,text)
            with self._jobs_lock:
                if not req['created'] or req['status']!='queued' or request_id in self._active:
                    return request_id
                self._active[request_id]='等待处理'
            try:
                self._pool.submit(self._run_request,session,request_id,text,tuple(previous or ()),
                                  hybrid,original_retrieval,dict(options),req['epoch'])
            except RuntimeError:
                self._mark_failed(request_id)
                with self._jobs_lock:
                    self._active.pop(request_id,None)
                raise
        return request_id

    def _mark_failed(self,request_id):
        self._store.fail_request(request_id)

    def _run_request(self,session,rid,text,previous,hybrid,original,options,epoch):
        def progress(stage):
            with self._jobs_lock:
                self._active[rid]=stage
        try:
            options.update(request_id=rid,progress=progress)
            result=self._execute_turn((session,text,previous,hybrid),options,original)
            with self._store.lock:
                if result['epoch']==self._store.epoch():
                    # The latest input owns the front-end continuity, even if an
                    # older model call happens to finish afterwards.
                    if result['mutated']:
                        result=dict(result,messages=[],memories=[])
                    with self._jobs_lock:
                        prior=self._latest.get(session)
                        if not prior or prior['user_message_id']<=result['user_message_id']:
                            self._latest[session]=result
        except Exception as exc:
            self._mark_failed(rid)
            with self._jobs_lock:
                self._errors[rid]=(epoch,str(exc))
        finally:
            try:
                self._after_turn()
            finally:
                with self._jobs_lock:
                    self._active.pop(rid,None)

    def close(self):
        self._pool.shutdown(wait=True)
        self._store.close()

    def turn_result(self,session,request_id):
        with self._store.lock:
            self._store.expire()
            epoch=self._store.epoch()
            req=self._store.request_info(request_id)
            if not req or req['session']!=session or req['status']!='completed':
                return None
            with self._jobs_lock:
                cached=self._latest.get(session)
                if cached and cached.get('request_id')==request_id and cached['epoch']==epoch:
                    return cached
            if req['epoch']!=epoch:
                return None
            row=self._store.db.execute("""SELECT t.metrics,c.trace FROM logs.turns t
                JOIN logs.turn_context c ON c.turn_id=t.id WHERE t.session=?
                AND json_extract(c.trace,'$.request_id')=? ORDER BY t.id DESC LIMIT 1""",(session,request_id)).fetchone()
            if row is None:
                return None
            trace=json.loads(row['trace'])
            return dict(request_id=request_id,user_message_id=req['user_message_id'],answer_message_id=req['answer_message_id'],
                        answer=trace.get('answer',''),ids=trace.get('evidence_ids',[]),receipts=trace.get('receipts',[]),
                        metrics=json.loads(row['metrics']),messages=trace.get('answer_messages',[]),mutated=False,epoch=epoch)

    def pending_tasks(self):
        with self._store.lock:
            pending = tasks(self._store.db)
            if pending and (self._worker is None or self._worker.poll() is not None):
                self._worker = start_worker(self._store.path)
            return [dict(id=row['id'], description=describe(row)) for row in pending]

    def cancel_task(self, session, task_id):
        with self._store.lock:
            self._store.commit(session, '通过事务页取消提醒。', [dict(action='TASK_CANCEL', id=task_id)])

    def personality(self):
        with self._store.lock:
            self._store.expire()
            return profile(self._store.db)

    def save_personality(self, value):
        with self._store.lock, self._store.db:
            self._store.db.execute("INSERT OR REPLACE INTO settings VALUES('personality',?)", (value.strip(),))

    def source(self, revision):
        with self._store.lock:
            self._store.expire()
            db = self._store.db
            if self._derivations and revision > 0:
                with db:
                    queued = derive_queue.enqueue(db, revision)
                if queued:
                    self._derivations.wake()
            return representations.source(db, revision), representations.version_info(db, revision)

    def retry_derivation(self, revision):
        if not self._derivations:
            return False
        with self._store.lock, self._store.db:
            queued = derive_queue.retry(self._store.db, revision)
        if queued:
            self._derivations.wake()
        return bool(queued)

    def review_report(self):
        with self._store.lock:
            self._store.expire()
            return [(person,[(day,representations.version_info(self._store.db,revision)['memory_id'])
                              for day,revision in json.loads(support)])
                    for person,support in self._store.db.execute('SELECT person,support FROM graph_review ORDER BY person')]

    def memories(self):
        with self._store.lock:
            self._store.expire()
            related = {}
            for source,target in self._store.db.execute('''SELECT DISTINCT a.revision_id,v.memory_id
                FROM memory_facts a JOIN memory_facts b ON a.subject=b.subject AND a.relation=b.relation
                JOIN memories ma ON ma.id=a.revision_id JOIN memories mb ON mb.id=b.revision_id
                JOIN memory_versions v ON v.revision_id=mb.id
                WHERE ma.active AND mb.active AND a.revision_id!=b.revision_id AND a.object!=b.object'''):
                related.setdefault(source,[]).append(target)
            statuses = dict(self._store.db.execute('SELECT memory_id,status FROM current_plan_status'))
            derivations = dict(self._store.db.execute(
                "SELECT revision_id,state FROM derivation_jobs WHERE state!='done'"))
            return [dict(row, derivation_state=derivations.get(row['id']),
                         derivation_available=bool(self._derivations), agenda_status=statuses.get(representations.version_info(self._store.db,row['id'])['memory_id']),
                         related=related.get(row['id'],[]),version=representations.version_info(self._store.db, row['id']),
                         sources=self._store.evidence(row['id'])) for row in self._store.memories()]

    def forget(self, revision):
        with self._store.lock:
            self._store.forget(revision)

    def correct(self, session, row, value):
        with self._store.lock:
            op = {key: row[key] for key in ('kind', 'state', 'slot', 'event_start', 'event_end', 'expires_at')}
            op.update(action='UPDATE', target_id=row['id'], text=value, quote=value)
            self._store.commit(session, value, [op])
            if self._derivations:
                self._derivations.wake()

    def history(self, session):
        return self.chat_view(session)[0]

    def _decorate_history(self,session,history):
        for message in history:
            mid=message['id']
            message['session'] = session
            summary=self._store.db.execute('SELECT summary FROM logs.recall_summaries WHERE message_id=?',(mid,)).fetchone()
            if summary:
                message['recall']=summary[0]
            details=self._store.db.execute('SELECT details FROM logs.intent_details WHERE message_id=?',(mid,)).fetchone()
            if details:
                message['intents']=json.loads(details[0])
            saved=self._store.db.execute('SELECT detail FROM logs.bubble_retrieval WHERE message_id=?',(mid,)).fetchone()
            bound=message.get('request_id')
            trail=json.loads(saved[0]) if saved else (None if bound else self._legacy_trail(message))
            if trail:
                for step in trail['steps']:
                    step['labels']=[label for _,label,_ in self._summaries(step['ids'])]
                trail['evidence']=self._summaries(trail['sent'])
                message['retrieval']=trail
            if bound:
                row=self._store.db.execute('SELECT written,cited FROM bubble_details WHERE message_id=?',(mid,)).fetchone()
                record={k:json.loads(row[k]) for k in ('written','cited')} if row else None
            else:
                record=representations.bubble_record(self._store.db,message)
            if record is not None:
                message['details']={key:self._summaries(ids) for key,ids in record.items()}
        return history

    def chat_view(self,session):
        """Read user/answer pairs and stage information using explicit message IDs."""
        with self._store.lock:
            self._store.expire()
            self._store.recover_abandoned(session)
            with self._store.db:
                self._store.db.execute('BEGIN')
                epoch=self._store.epoch()
                messages={msg['id']:msg for msg in self._store.history(session,40)}
                floor=min(messages,default=0)
                rows=self._store.db.execute("""SELECT r.request_id,r.status,r.epoch,r.publish_user,
                    u.id AS user_id,u.usable AS visible,u.created_at AS submitted_at,
                    CASE WHEN u.usable OR (r.status!='completed' AND r.publish_user AND r.epoch=?)
                         THEN u.text END AS user_text,
                    a.id AS answer_id FROM turn_requests r JOIN messages u ON u.id=r.user_message_id
                    LEFT JOIN messages a ON a.id=r.answer_message_id AND a.usable=1
                    WHERE r.session=? AND (u.id>=? OR a.id>=? OR r.status IN ('queued','running'))
                    ORDER BY u.id""",(epoch,session,floor,floor)).fetchall()
                jobs=[]
                with self._jobs_lock:
                    active=dict(self._active)
                    self._errors={rid:data for rid,data in self._errors.items() if data[0]==epoch}
                    self._latest={name:value for name,value in self._latest.items() if value['epoch']==epoch}
                    errors=dict(self._errors)
                for row in rows:
                    rid=row['request_id']
                    provisional=(row['status']!='completed' and row['publish_user'] and row['epoch']==epoch)
                    for mid in (row['user_id'] if row['visible'] else None,row['answer_id']):
                        if mid is None:
                            continue
                        if mid not in messages:
                            msg=self._store.db.execute('SELECT id,role,text,created_at FROM messages WHERE id=? AND usable=1',(mid,)).fetchone()
                            if msg:
                                messages[mid]=dict(msg)
                        if mid in messages:
                            messages[mid]['request_id']=rid
                    if not row['visible'] and not provisional:
                        continue
                    status={'completed':'done','failed':'error'}.get(row['status'],row['status'])
                    error=errors.get(rid,(None,''))[1]
                    jobs.append(dict(request_id=rid,user_id=row['user_id'],answer_id=row['answer_id'],
                                     text=row['user_text'],submitted_at=row['submitted_at'],
                                     status=status,stage=active.get(rid,''),error=error))
                history=self._decorate_history(session,[messages[i] for i in sorted(messages)])
        return history,jobs

    def _legacy_trail(self,message):
        """Older traces only expose candidate payloads and executed query steps."""
        db=self._store.db
        answer=message if message['role']=='assistant' else db.execute(
            'SELECT * FROM messages WHERE session=? AND id>? ORDER BY id LIMIT 1',(message['session'],message['id'])).fetchone()
        if not answer or answer['role']!='assistant':
            return None
        row=db.execute("""SELECT c.trace FROM logs.turns t JOIN logs.turn_context c ON t.id=c.turn_id
             WHERE t.session=? AND t.created_at>=? AND t.created_at<coalesce(
             (SELECT created_at FROM messages WHERE session=? AND id>? ORDER BY id LIMIT 1),'9999')
             ORDER BY t.id LIMIT 1""",(message['session'],answer['created_at'],message['session'],answer['id'])).fetchone()
        if not row:
            return None
        trace=json.loads(row[0])
        if trace.get('answer')!=answer['text']:
            return None
        from .evidence import recall_summary
        steps=[]
        for call in trace.get('model_calls',[]):
            for m in call.get('messages',[])[-1:]:
                try:
                    payload=json.loads(m['content'])
                except ValueError:
                    continue
                if isinstance(payload,dict) and isinstance(payload.get('candidates'),list):
                    ids=[r['id'] for r in payload['candidates']]
                    steps.append(dict(stage='管理候选快照',ids=ids,count=len(ids),summary='旧日志记录的模型输入'))
        for s in trace.get('retrieval',{}).get('steps',[]):
            outcome=s['outcome']
            ids=outcome.get('hits',[])
            score=outcome.get('scoring',{})
            steps.append(dict(stage='查询 · '+s['query'],ids=ids,count=len(ids),
                              summary=recall_summary(score,len(ids)) if score.get('selection')=='adaptive' else ''))
        return dict(steps=steps,sent=trace.get('evidence_ids',[]) if trace.get('answer_messages') else [])

    def _summaries(self, revisions):
        items = []
        for revision in revisions:
            if revision < 0:
                source = representations.source(self._store.db, revision)
                if source:
                    items.append((revision, f'S{-revision}', source[0]['quote'][:120]))
            else:
                row = self._store.db.execute('''SELECT m.text, v.memory_id FROM memories m
                    JOIN readable_revisions a ON a.id=m.id JOIN memory_versions v ON v.revision_id=m.id
                    WHERE m.id=?''', (revision,)).fetchone()
                if row:
                    items.append((revision, f"M{row['memory_id']}", row['text']))
        return items

    def logs(self, session):
        with self._store.lock:
            self._store.expire()
            return dict(self._store.db.execute('''SELECT t.id,t.created_at FROM logs.turns t
                JOIN logs.turn_context c ON c.turn_id=t.id WHERE t.session=? ORDER BY t.id DESC''', (session,)))

    def trace(self, session, turn_id):
        with self._store.lock:
            self._store.expire()
            row = self._store.db.execute('''SELECT c.trace FROM logs.turn_context c JOIN logs.turns t
                ON t.id=c.turn_id WHERE t.session=? AND t.id=?''', (session, turn_id)).fetchone()
            return json.loads(row[0]) if row else None

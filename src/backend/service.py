"""Application service used by the Streamlit frontend."""
import hashlib
import json
import os
import threading
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from . import derive_queue, models, representations, relation_catalog, store as storage
from .engine import Engine
from .retrieval import Index, ORIGINAL_BGE, QWEN_MODEL
from .scheduler import start_worker
from .progress_estimate import TurnProgress, refresh_portable_profiles
from .secretary import describe, profile, tasks

RUNTIME = Path(__file__).resolve().parents[2] / 'runtime'


def configuration():
    settings = models.config()
    relevant = {k: v for k, v in settings.items() if k.startswith(('MANAGER_', 'ANSWER_', 'LOCAL_RELEVANCE_')) or k in ('BGE_MODEL', 'V3_QWEN_PATH', 'MEMORY_EVIDENCE_FILTER','MEMORY_EVIDENCE_TIERS','WOT_RELEVANCE_PROVIDER')}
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
        logs=Path(os.environ.get('WOT_LOG_DIRECTORY',root / 'logs'))
        self._store = storage.Store(root / 'data' / 'live.sqlite3', logs / 'turns.sqlite3')
        settings = models.config()
        self._settings = settings
        from . import context_cache
        if context_cache.enabled(settings):
            context_cache.install(self._store)
            self._store._context_events=True
        refresh_portable_profiles(self._store.db,settings.get('WOT_TIMING_SAMPLES'))
        self._pool = ThreadPoolExecutor(max_workers=4,thread_name_prefix='chat-turn')
        self._preview_pool = ThreadPoolExecutor(max_workers=4,thread_name_prefix='chat-preview')
        self._direct_pool = ThreadPoolExecutor(max_workers=4,thread_name_prefix='direct-answer')
        self._streams = {}
        self._jobs_lock = threading.Lock()
        self._active = {}
        self._progress = {}
        self._latest = {}
        self._errors = {}
        self._worker = None
        self._derivations = None
        if settings.get('MANAGER_MODEL') and settings.get('MANAGER_BASE_URL'):
            derivation_client = models.Client(settings)
            relation_catalog.configure(self._store.db,derivation_client,Index(self._store))
            derived_store=self._store.fork()
            if str(settings.get('WOT_ASYNC_MEMORY','0'))=='1':
                # Never ask a model to normalize a supplemental predicate inside a SQLite writer.
                derived_store.db.relation_judge=None
            self._derivations = derive_queue.DerivationWorker(derived_store, derivation_client,owns_store=True)
            self._store._derivation_worker = self._derivations
            self._derivations.wake()
        self._store.schedule_review()
        from .write_jobs import Recovery
        self._store._write_recovery=Recovery(self._store,models.Client(settings))
        from . import async_memory, proactive
        idle_slot=threading.Lock()
        self._idle_worker=(async_memory.IdleWorker(self._store,models.Client(settings),settings,idle_slot)
                           if async_memory.enabled(settings) else None)
        self._proactive=(proactive.Worker(self._store,models.Client(settings),settings,idle_slot)
                         if proactive.configured(settings) else None)

    def epoch(self):
        with self._store.lock:
            self._store.expire()
            return self._store.epoch()

    def sessions(self):
        with self._store.lock:
            return self._store.sessions()

    def assistant_name(self):
        from .resident import assistant_name
        with self._store.lock:
            return assistant_name(self._store.db)

    def set_assistant_name(self, session, name, previous):
        from .resident import _assignments
        quote=f'你的名字是{name}'
        if not any(f['object']==name for f in _assignments(quote,quote)):
            raise ValueError('请输入一个简短的名字，可使用中文、字母、数字和空格。')
        with self._store.lock:
            if self.assistant_name()!=previous:
                raise ValueError('名字已更新，请重新打开后再修改。')
            if name!=previous:
                self._store.commit(session,quote,[dict(action='ADD',kind='semantic',slot='assistant.name',
                    text=quote,quote=quote,facts=[dict(subject='助手',relation='name',object=name,quote=quote)])])
            return self.assistant_name()

    def session_list(self):
        with self._store.lock:
            self._store.expire()
            return self._store.session_list()

    def delete_session(self,session):
        self._store.delete_session(session)
        with self._jobs_lock:
            self._latest.pop(session,None)

    def _execute_turn(self,args,options,original):
        model=(self._settings.get('BGE_MODEL') or ORIGINAL_BGE) if original else QWEN_MODEL
        with closing(self._store.fork()) as store:
            settings=self._settings
            engine_options=dict(options)
            judge=engine_options.pop('relevance_provider',None)
            if judge:
                if judge not in ('cloud','local'):raise ValueError('未知的证据相关性判断模型。')
                settings=dict(settings,WOT_RELEVANCE_PROVIDER=judge)
            client=models.Client(settings)
            if self._idle_worker is not None:
                def start_foreground_preview():
                    req=store.request_info(options['request_id'])
                    session=args[0] if args else options['session']
                    text=args[1] if len(args)>1 else options['text']
                    hybrid=args[3] if len(args)>3 else options.get('hybrid',True)
                    self._enable_preview(session,req,text,hybrid,original,options,routed=True)
                client.start_foreground_preview=start_foreground_preview
            try:
                return Engine(store,client,model).turn(*args,**engine_options)
            finally:
                client.session.close()

    def turn(self,*args,original_retrieval=False,quote_ref=None,expected_epoch=None,**kwargs):
        kwargs.setdefault('request_id',uuid4().hex)
        session=args[0] if args else kwargs['session']
        text=args[1] if len(args)>1 else kwargs['text']
        with self._store.lock:
            req=self._store.reserve_request(session,kwargs['request_id'],text,quote_ref=quote_ref,expected_epoch=expected_epoch)
            if req['created']:
                options={k:kwargs[k] for k in ('start','end','strategy','evidence_filter_mode','relevance_provider') if k in kwargs}
                self._enable_preview(session,req,text,args[3] if len(args)>3 else kwargs.get('hybrid',True),original_retrieval,options)
        try:
            return self._execute_turn(args,kwargs,original_retrieval)
        finally:
            self._after_turn()

    def _after_turn(self):
        self._store.schedule_review()
        if self._derivations:
            self._derivations.wake()
        self.pending_tasks()

    def submit_turn(self,session,text,previous=(),hybrid=True,*,request_id,original_retrieval=False,
                    quote_ref=None,expected_epoch=None,**options):
        """Persist the input in submission order, then release the UI thread."""
        if not isinstance(text,str) or not text.strip() or len(text)>6000:
            raise ValueError('请输入 1～6000 字符。')
        if not isinstance(request_id,str) or not request_id.strip():
            raise ValueError('消息缺少请求编号。')
        with self._store.lock:
            self._store.recover_abandoned(session)
            req=self._store.reserve_request(session,request_id,text,quote_ref=quote_ref,expected_epoch=expected_epoch)
            if req['created']:
                self._launch(session,req,text,previous,hybrid,original_retrieval,options)
        return request_id

    def _launch(self,session,req,text,previous,hybrid,original,options):
        rid=req['request_id']
        try:
            tracker=TurnProgress.from_history(self._store.db,self._settings,text)
            self._enable_preview(session,req,text,hybrid,original,options)
            with self._jobs_lock:
                self._active[rid]='等待处理'
                self._progress[rid]=tracker
                from .live_answer import LiveAnswer
                self._streams[rid]=LiveAnswer(session,req['epoch'])
            self._pool.submit(self._run_request,session,rid,text,tuple(previous or ()),hybrid,
                              original,dict(options),req['epoch'])
        except Exception:
            self._mark_failed(rid)
            with self._jobs_lock:
                self._active.pop(rid,None)
                self._progress.pop(rid,None)
                self._streams.pop(rid,None)
            raise

    def _enable_preview(self,session,req,text,hybrid,original,options,*,routed=False):
        if self._idle_worker is not None and not routed:
            return
        saved={k:(v.isoformat() if hasattr(v,'isoformat') else v) for k,v in options.items()
               if k in ('start','end','strategy','evidence_filter_mode','relevance_provider')}
        self._store.enable_experience(req['request_id'],req['epoch'],dict(saved,hybrid=hybrid,original_retrieval=original))
        self._preview_pool.submit(self._generate_preview,session,req,text)

    def submit_clarification(self,session,request_id,text,*,submission_id):
        with self._store.lock:
            self._store.expire()
            result=self._store.add_clarification(session,request_id,text,submission_id)
            if result['mode']=='followup' and result['created']:
                req=self._store.request_info(result['followup_id'])
                opts=dict(result['options'])
                self._launch(session,req,text,(),opts.pop('hybrid',True),opts.pop('original_retrieval',False),opts)
        return {k:v for k,v in result.items() if k!='options'}

    def _generate_preview(self,session,req,text):
        rid,epoch=req['request_id'],req['epoch']
        with closing(self._store.fork()) as store:
            def guard():
                store.expire()
                row=store.request_info(rid)
                if (not row or row['status'] not in ('queued','running') or not row['publish_user']
                        or row['epoch']!=epoch or store.epoch()!=epoch):
                    raise RuntimeError('该请求已结束或上下文已失效')
                if row['quote_ref'] and not store.request_quote(session,rid):
                    raise RuntimeError('引用消息已失效。')
            try:
                guard()
                # Only conversation messages visible when this request was submitted.
                history=list(store.db.execute("""SELECT m.role,substr(m.text,1,1600) AS text
                    FROM messages m LEFT JOIN turn_requests r
                    ON r.user_message_id=m.id OR r.answer_message_id=m.id
                    WHERE m.session=? AND m.usable AND m.id<? AND
                    (r.request_id IS NULL OR (r.status='completed' AND r.answer_message_id<?))
                    ORDER BY m.id DESC LIMIT 8""",(session,req['user_message_id'],req['user_message_id'])))
                recent=[dict(row) for row in reversed(history)]
                from . import context_cache
                if context_cache.enabled(self._settings):
                    recent=context_cache.history(context_cache.snapshot(store,rid,max_chars=self._settings.get('WOT_CONTEXT_MAX_CHARS',96000)))
                parent=store.clarification_context(session,rid,include_quotes=True)
                if parent:
                    recent.append(dict(role='context',text=json.dumps(parent,ensure_ascii=False)))
                recent.extend(store.quote_history(session,rid))
                if not self._settings.get('ANSWER_BASE_URL') or not self._settings.get('ANSWER_MODEL'):
                    store.save_preview(session,rid,storage.PREVIEW_FALLBACK,storage.QUESTION_FALLBACK,epoch)
                    return
                token=models.before_model_use.set(guard)
                client=models.Client(self._settings)
                try:
                    resident=store.resident_context(self._settings)
                    persona,learned=profile(store.db)
                    style={'长期风格':persona,'学习到的交流偏好':learned}
                    store.record_preview_inputs(rid,epoch,resident,[s['id'] for s in learned])
                    body,_=client.preliminary(text,recent,resident_facts=resident['items'],communication_style=style)
                finally:
                    models.before_model_use.reset(token)
                    client.session.close()
                guard()
                store.save_preview(session,rid,body['reply'],body['question'],epoch)
            except (ValueError,RuntimeError):
                store.save_preview(session,rid,storage.PREVIEW_FALLBACK,storage.QUESTION_FALLBACK,epoch)
                return
            except Exception as exc:
                logging.getLogger(__name__).warning('请求初答生成失败 (%s)',type(exc).__name__)

    def _mark_failed(self,request_id):
        self._store.fail_request(request_id)

    def _run_request(self,session,rid,text,previous,hybrid,original,options,epoch):
        from .live_answer import current
        live=self._streams[rid]
        token=current.set(live)
        def progress(stage):
            with self._jobs_lock:
                self._active[rid]=stage
                if rid in self._progress:
                    self._progress[rid].advance(stage)
        try:
            options.update(request_id=rid,progress=progress)
            result=self._execute_turn((session,text,previous,hybrid),options,original)
            with self._store.lock:
                refresh_portable_profiles(self._store.db,self._settings.get('WOT_TIMING_SAMPLES'))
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
            with self._store.lock,self._store.db:
                self._store.db.execute("""UPDATE display_bubbles SET detail=? WHERE ref=?
                    AND EXISTS(SELECT 1 FROM turn_requests WHERE request_id=? AND epoch=(
                        SELECT value FROM meta WHERE key='privacy_epoch'))""",(str(exc),'e:'+rid,rid))
            with self._jobs_lock:
                tracker=self._progress.get(rid)
                self._errors[rid]=(epoch,str(exc),self._active.get(rid,''),tracker.snapshot('error') if tracker else {})
        finally:
            current.reset(token)
            live.finish()
            try:
                self._after_turn()
            finally:
                with self._jobs_lock:
                    self._active.pop(rid,None)
                    self._progress.pop(rid,None)
                    self._streams.pop(rid,None)

    def stream_for(self,session,rid,epoch):
        with self._jobs_lock:
            live=self._streams.get(rid)
            return live if live and (live.session,live.epoch)==(session,epoch) else None

    def direct_answer(self,session,rid,epoch):
        from .live_answer import current,direct_writer,answer_direct
        live=self.stream_for(session,rid,epoch)
        if not live:raise ValueError('这轮回答已经结束')
        def run():
            token=current.set(live)
            writer=direct_writer.set(True)
            try:
                with closing(self._store.fork()) as store:
                    client=models.Client(self._settings)
                    try:result=answer_direct(store,client,session,rid)
                    finally:client.session.close()
                live.result.set_result(result)
            except Exception as exc:
                live.result.set_exception(exc)
            finally:
                direct_writer.reset(writer)
                current.reset(token)
        def start():
            try:self._direct_pool.submit(run)
            except RuntimeError as exc:
                live.result.set_exception(exc)
                raise
        live.choose(start)

    def close(self):
        if self._idle_worker is not None:self._idle_worker.close()
        if self._proactive:self._proactive.close()
        self._pool.shutdown(wait=True)
        self._direct_pool.shutdown(wait=True)
        self._preview_pool.shutdown(wait=True)
        self._store.close()

    def turn_result(self,session,request_id):
        with self._store.lock:
            if self._store.session_deleted(session):
                return None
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
                        answer=trace.get('answer',''),ids=trace.get('evidence_ids',[]),
                        retrieved_ids=trace.get('retrieved_ids',trace.get('evidence_ids',[])),receipts=trace.get('receipts',[]),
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

    def reply_sources(self, session, mid, label=None, *, preview_request=None):
        """Resolve only the physical evidence delivered with this visible reply."""
        import re
        with self._store.lock:
            self._store.expire()
            db=self._store.db
            if preview_request is not None:
                preview=db.execute("""SELECT p.preview,s.ids FROM display_bubbles b
                    JOIN display_preview_text p USING(request_id) JOIN display_preview_sources s USING(request_id)
                    WHERE b.session=? AND b.ref=?""",(session,'p:'+preview_request)).fetchone()
                if not preview or not label:
                    return []
                text=preview['preview']
                delivery={'sent':json.loads(preview['ids'])}
            else:
                row=db.execute("""SELECT m.text,coalesce(h.detail,b.detail) AS detail FROM messages m
                    LEFT JOIN logs.bubble_retrieval b ON b.message_id=m.id LEFT JOIN archived_references h ON h.message_id=m.id
                    WHERE m.session=? AND m.id=? AND m.role='assistant' AND EXISTS(
                        SELECT 1 FROM display_bubbles v WHERE v.session=m.session AND (v.message_id=m.id OR v.confirmed=m.id))""",
                    (session,mid)).fetchone()
                if not row or not row['detail']:
                    return []
                text=row['text']
                delivery=json.loads(row['detail'])
            labels=delivery.get('confirmed') or []
            if label is not None:
                if not isinstance(label,str) or label not in re.findall(r'\[([MS]\d+(?:@v\d+)?)[ \t]*\]',text):
                    return []
                labels=[label]
            sent=set(delivery.get('sent') or [])
            mapping=delivery.get('citation_map')
            result=[]
            for key in labels:
                if mapping is not None:
                    revision=mapping.get(key)
                elif key.startswith('S'):
                    revision=-int(key[1:]) if key[1:].isdigit() else None
                else:
                    logical,_,version=key[1:].partition('@v')
                    rows=db.execute('SELECT revision_id,version FROM memory_versions WHERE memory_id=?',(logical,))
                    matches=[r[0] for r in rows if r[0] in sent and (not version or r[1]==int(version))]
                    revision=matches[0] if len(matches)==1 else None
                if revision in sent:
                    sources=representations.source(db,revision)
                    if sources:
                        result.append(dict(label=key,sources=sources))
            return result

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

    def unfinished_writes(self,session):
        with self._store.lock:
            rows=self._store.db.execute("""SELECT state,attempts,error,payload FROM memory_write_jobs
                WHERE session=? AND state!='done' AND epoch=? ORDER BY rowid""",(session,self._store.epoch()))
            return [dict(state=r['state'],attempts=r['attempts'],reason=r['error'],
                         quotes=list(dict.fromkeys(op['quote'] for op in json.loads(r['payload'])['operations']
                                                   if isinstance(op.get('quote'),str)))) for r in rows]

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

    def display_page(self,session,before=None,limit=30,*,since=None):
        from .transcript import page
        with self._store.lock:
            self._store.recover_abandoned(session)
            db=self._store.db
            with db:
                db.execute('BEGIN')
                bubbles,cursor=page(db,session,before,limit,since=since)
                active=dict(db.execute("""SELECT request_id,status FROM turn_requests WHERE session=?
                    AND status IN ('queued','running')""",(session,)))
                for bubble in bubbles:
                    ref=bubble.pop('quote_ref',None)
                    if ref:
                        quote=db.execute("""SELECT m.text,b.kind,p.preview,p.question,b.detail FROM display_bubbles b
                            LEFT JOIN messages m ON m.id=b.message_id LEFT JOIN display_preview_text p USING(request_id)
                            WHERE b.session=? AND b.ref=?""",(session,ref)).fetchone()
                        if quote:
                            body=quote['text'] or ('\n\n'.join(filter(None,(quote['preview'],quote['question'])))
                                                  if quote['kind']=='preview' else quote['detail'])
                            if body:bubble['quote']=dict(id=ref,s=body)
                    rid=bubble.get('request')
                    status=active.get(rid)
                    if bubble['me'] and status:
                        bubble['read']=status!='queued'
                        if rid in getattr(self,'_streams',{}):bubble['streaming_request']=True
                    if status and bubble['id'].startswith('p:'):
                        with self._jobs_lock:
                            progress=self._progress.get(rid)
                            timing=(progress or TurnProgress()).snapshot(status)
                        total=timing['stage_total']
                        bubble['followup']=dict(memory=100*(timing['time_fraction'] or 0),
                            compose=100*timing['stage_index']/max(1,total),index=timing['stage_index'],
                            total=total,eta=timing['eta_seconds'],sample_basis=timing['eta_basis'],open=1)
                return bubbles,cursor,bool(active)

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

    def chat_view(self,session,*,details=True):
        """Read user/answer pairs and stage information using explicit message IDs."""
        with self._store.lock:
            self._store.expire()
            if self._store.session_deleted(session):
                return [],[]
            self._store.recover_abandoned(session)
            with self._store.db:
                self._store.db.execute('BEGIN')
                epoch=self._store.epoch()
                messages={m['id']:dict(m) for m in self._store.db.execute("""SELECT id,role,text,created_at
                    FROM chat_messages WHERE session=? ORDER BY id DESC LIMIT ?""",(session,40 if details else -1))}
                floor=min(messages,default=0)
                rows=self._store.db.execute("""SELECT r.request_id,r.status,r.epoch,r.publish_user,q.target_ref,q.epoch AS quote_epoch,
                    u.id AS user_id,(u.usable OR h.id IS NOT NULL) AS visible,u.created_at AS submitted_at,
                    CASE WHEN u.usable OR h.id IS NOT NULL OR (r.status!='completed' AND r.publish_user AND r.epoch=?)
                         THEN u.text END AS user_text,
                    a.id AS answer_id, coalesce(json_array_length(b.detail,'$.confirmed'),p.confirmed) AS confirmed,
                    p.preview AS archived_preview,p.question AS archived_question
                    FROM turn_requests r JOIN messages u ON u.id=r.user_message_id
                    LEFT JOIN displayed_history h ON h.id=u.id
                    LEFT JOIN chat_messages a ON a.id=r.answer_message_id LEFT JOIN turn_quotes q ON q.request_id=r.request_id
                    LEFT JOIN display_preview_text p ON p.request_id=r.request_id
                    LEFT JOIN logs.bubble_retrieval b ON b.message_id=a.id
                    WHERE r.session=? AND (u.id>=? OR a.id>=? OR r.status IN ('queued','running'))
                    ORDER BY u.id""",(epoch,session,floor,floor)).fetchall()
                jobs=[]
                with self._jobs_lock:
                    active=dict(self._active)
                    progress={row['request_id']:self._progress[row['request_id']].snapshot(row['status'])
                              for row in rows if row['request_id'] in self._progress}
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
                            msg=self._store.db.execute('SELECT id,role,text,created_at FROM chat_messages WHERE id=?',(mid,)).fetchone()
                            if msg:
                                messages[mid]=dict(msg)
                        if mid in messages:
                            messages[mid]['request_id']=rid
                    if not row['visible'] and not provisional:
                        if row['answer_id'] in messages:
                            messages[row['answer_id']].pop('request_id',None)
                        continue
                    status={'completed':'done','failed':'error'}.get(row['status'],row['status'])
                    _,error,last_stage,stopped_progress=errors.get(rid,(None,'','',{}))
                    experience=self._store.request_experience(session,rid)
                    if not experience and row['archived_preview']:
                        experience=dict(preview=row['archived_preview'],clarifying_question=row['archived_question'])
                    quote=(self._store.resolve_quote(session,row['target_ref']) if
                           row['target_ref'] and row['quote_epoch']==epoch and row['epoch']==epoch else None)
                    timing=progress.get(rid,stopped_progress)
                    if experience and not timing:
                        timing=TurnProgress().snapshot(status)
                    jobs.append(dict(request_id=rid,user_id=row['user_id'],answer_id=row['answer_id'],
                                     text=row['user_text'],submitted_at=row['submitted_at'],
                                     quote_ref=quote['id'] if quote else None,quote=quote,
                                     status=status,confirmed=bool(row['confirmed']),stage=active.get(rid,last_stage),error=error,**experience,**timing))
                history=[messages[i] for i in sorted(messages)]
                if details:
                    history=self._decorate_history(session,history)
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
            if self._store.session_deleted(session):
                return {}
            return dict(self._store.db.execute('''SELECT t.id,t.created_at FROM logs.turns t
                JOIN logs.turn_context c ON c.turn_id=t.id WHERE t.session=? ORDER BY t.id DESC''', (session,)))

    def trace(self, session, turn_id):
        with self._store.lock:
            self._store.expire()
            if self._store.session_deleted(session):
                return None
            row = self._store.db.execute('''SELECT c.trace FROM logs.turn_context c JOIN logs.turns t
                ON t.id=c.turn_id WHERE t.session=? AND t.id=?''', (session, turn_id)).fetchone()
            return json.loads(row[0]) if row else None

"""SQLite 存储：原始片段、两类记忆、来源关系、版本及持久化向量。"""
import hashlib
import json
import os
import sqlite3
import threading
import time
from datetime import date, datetime, timezone
from pathlib import Path

_QUOTE_UNSET = object()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


from . import graph_review, provenance, representations as reps, resident, relation_catalog, chat_archive, transcript, write_jobs
from .calendar_query import KINDS, CERTAINTIES, legacy_time
from .secretary import SCHEMA, apply_task
from .communication_scope import turn_only_reason, confirmed_interpretation

PREVIEW_FALLBACK='我先按你目前提供的信息来处理。'
QUESTION_FALLBACK=''

class Store:
    def __init__(self, path, log_path=None):
        self.path = str(Path(path).resolve())
        self.log_path = str(Path(log_path or Path(path).with_suffix('.logs.sqlite3')).resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        self._updates = threading.Condition()
        self._connect()
        self.db.executescript("""
        PRAGMA main.journal_mode=DELETE;
        PRAGMA logs.journal_mode=DELETE;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
        INSERT OR IGNORE INTO meta VALUES('revision',0);
        INSERT OR IGNORE INTO meta VALUES('privacy_epoch',0);
        INSERT OR IGNORE INTO meta VALUES('read_generation',0);
        CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY, session TEXT NOT NULL, role TEXT NOT NULL,
            text TEXT NOT NULL, created_at TEXT NOT NULL, usable INTEGER NOT NULL DEFAULT 1);
        CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session,id);
        CREATE TABLE IF NOT EXISTS empty_sessions(session TEXT PRIMARY KEY,created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS turn_requests(
            request_id TEXT PRIMARY KEY, session TEXT NOT NULL,
            user_message_id INTEGER NOT NULL UNIQUE REFERENCES messages(id),
            answer_message_id INTEGER UNIQUE REFERENCES messages(id),
            status TEXT NOT NULL, owner_pid INTEGER NOT NULL, epoch INTEGER NOT NULL,
            generation INTEGER NOT NULL, phase TEXT NOT NULL DEFAULT 'unknown', snapshot_ready INTEGER NOT NULL DEFAULT 0,
            publish_user INTEGER NOT NULL DEFAULT 1, confirmation_answer_id INTEGER);
        CREATE INDEX IF NOT EXISTS turn_requests_session ON turn_requests(session,user_message_id);
        CREATE TABLE IF NOT EXISTS turn_experience(
            request_id TEXT PRIMARY KEY REFERENCES turn_requests(request_id), epoch INTEGER NOT NULL,
            parent_id TEXT REFERENCES turn_requests(request_id), options TEXT NOT NULL,
            preview TEXT, question TEXT, sealed INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS turn_preview_inputs(
            request_id TEXT PRIMARY KEY REFERENCES turn_experience(request_id) ON DELETE CASCADE,
            audit TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS turn_reader_evidence(
            request_id TEXT PRIMARY KEY REFERENCES turn_experience(request_id) ON DELETE CASCADE,
            verified_ids TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS turn_clarifications(
            submission_id TEXT PRIMARY KEY, request_id TEXT NOT NULL REFERENCES turn_experience(request_id)
            ON DELETE CASCADE, text TEXT, followup_id TEXT REFERENCES turn_requests(request_id), created_at TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS clarifications_by_request ON turn_clarifications(request_id);
        CREATE TABLE IF NOT EXISTS turn_quotes(
            request_id TEXT PRIMARY KEY REFERENCES turn_requests(request_id),
            target_ref TEXT NOT NULL, epoch INTEGER NOT NULL,
            integrated_into TEXT REFERENCES turn_requests(request_id));
        CREATE INDEX IF NOT EXISTS turn_quote_parent ON turn_quotes(integrated_into);
        CREATE INDEX IF NOT EXISTS turn_quote_target ON turn_quotes(target_ref,epoch);
        CREATE TABLE IF NOT EXISTS turn_question_candidates(
            request_id TEXT NOT NULL REFERENCES turn_requests(request_id),
            parent_id TEXT NOT NULL REFERENCES turn_experience(request_id) ON DELETE CASCADE,
            PRIMARY KEY(request_id,parent_id));
        CREATE TABLE IF NOT EXISTS memories(
            id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('semantic','episode')),
            text TEXT NOT NULL, slot TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'fact', event_start TEXT, event_end TEXT,
            expires_at TEXT, created_at TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
            reason TEXT NOT NULL DEFAULT '', supersedes INTEGER,
            content_hash TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_memory_active ON memories(active,kind);
        CREATE INDEX IF NOT EXISTS idx_active_memory_hash ON memories(content_hash) WHERE active=1;
        CREATE INDEX IF NOT EXISTS idx_active_memory_slot ON memories(slot) WHERE active=1 AND slot!='';
        CREATE TABLE IF NOT EXISTS embeddings(
            memory_id INTEGER REFERENCES memories(id), model TEXT NOT NULL,
            content_hash TEXT NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY(memory_id,model));
        CREATE TABLE IF NOT EXISTS memory_times(memory_id INTEGER PRIMARY KEY REFERENCES memories(id),
            time_kind TEXT NOT NULL,certainty TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS pending_changes(session TEXT PRIMARY KEY, answer_id INTEGER NOT NULL,
            source_id INTEGER NOT NULL, choices TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.bubble_retrieval(message_id INTEGER PRIMARY KEY, detail TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.recall_summaries(message_id INTEGER PRIMARY KEY, summary TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.turn_context(turn_id INTEGER PRIMARY KEY REFERENCES turns(id), trace TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.turns(
            id INTEGER PRIMARY KEY, session TEXT, created_at TEXT, metrics TEXT NOT NULL);
        """ + SCHEMA + reps.SCHEMA + graph_review.SCHEMA + chat_archive.SCHEMA + transcript.SCHEMA + write_jobs.SCHEMA)
        try:
            if 'snapshot_ready' not in {r['name'] for r in self.db.execute('PRAGMA table_info(turn_requests)')}:
                with self.db:
                    self.db.execute('BEGIN IMMEDIATE')
                    if 'snapshot_ready' not in {r['name'] for r in self.db.execute('PRAGMA table_info(turn_requests)')}:
                        self.db.execute('ALTER TABLE turn_requests ADD COLUMN snapshot_ready INTEGER NOT NULL DEFAULT 0')
            provenance.migrate(self.db)
            relation_catalog.install(self.db)
            resident.install(self.db)
            from . import derive_queue
            derive_queue.install(self.db)
            chat_archive.recover(self.db)
            transcript.install(self.db)
        except Exception:
            self.db.close()
            raise

    def _connect(self):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=15, factory=relation_catalog.Connection)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('ATTACH DATABASE ? AS logs',(self.log_path,))

    def fork(self):
        """A worker owns its connection, indexes and transactions, and shares only notifications."""
        child = object.__new__(Store)
        child.path,child.log_path,child._updates = self.path,self.log_path,self._updates
        child._connect()
        child._proactive_settings=getattr(self,'_proactive_settings',None)
        child.db.relation_model = self.db.relation_model
        child._context_events=getattr(self,'_context_events',False)
        child.db.relation_min_similarity = self.db.relation_min_similarity
        child.db.relation_encoder = self.db.relation_encoder
        child.db.relation_judge = self.db.relation_judge
        return child

    def _notify(self):
        with self._updates:
            self._updates.notify_all()

    def request_info(self, request_id):
        with self.lock:
            row = self.db.execute("""SELECT r.*,q.target_ref AS quote_ref,q.epoch AS quote_epoch FROM turn_requests r
                LEFT JOIN turn_quotes q USING(request_id) WHERE r.request_id=?""",(request_id,)).fetchone()
            return dict(row) if row else None

    def reserve_request(self, session, request_id, text, *, quote_ref=_QUOTE_UNSET, expected_epoch=None):
        if not isinstance(request_id,str) or not request_id.strip() or not isinstance(text,str) or not text.strip() or len(text)>6000:
            raise ValueError('需要有效的请求编号与 1～6000 字符的消息。')
        self.expire()
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if expected_epoch is not None and (type(expected_epoch) is not int or expected_epoch!=self.epoch()):
                raise ValueError('会话上下文已变化，请刷新后重新发送。')
            old=self.request_info(request_id)
            if old and expected_epoch is not None and old['epoch']!=expected_epoch:
                raise ValueError('请求对应的会话版本已失效。')
            inferred=old and self.db.execute("""SELECT 1 FROM turn_question_candidates WHERE request_id=?
                AND ('p:'||parent_id)=?""",(request_id,old['quote_ref'])).fetchone()
            original_ref=None if inferred else old and old['quote_ref']
            if old and quote_ref is not _QUOTE_UNSET and (quote_ref!=original_ref
                    or (quote_ref is not None and old['quote_epoch']!=self.epoch())):
                raise ValueError('同一请求编号不能更换引用。')
            target=None
            if quote_ref is not _QUOTE_UNSET and quote_ref is not None:
                target=self.resolve_quote(session,quote_ref)
                if not target:
                    raise ValueError('引用的消息在当前会话中不可见。')
            req=self._reserve_in_transaction(session,request_id,text)
            if req['created'] and target:
                parent=None
                if target['kind']=='preview':
                    key=quote_ref[2:]
                    parent_row=self.db.execute("""SELECT e.sealed,r.status FROM turn_experience e
                        JOIN turn_requests r USING(request_id) WHERE e.request_id=?""",(key,)).fetchone()
                    if not parent_row['sealed'] and parent_row['status'] in ('queued','running'):
                        parent=key
                self.db.execute('INSERT INTO turn_quotes VALUES(?,?,?,?)',(request_id,quote_ref,req['epoch'],parent))
                req.update(quote_ref=quote_ref,quote_epoch=req['epoch'])
                if quote_ref!='m:'+str(req['confirmation_answer_id']):
                    self.db.execute('UPDATE turn_requests SET confirmation_answer_id=NULL WHERE request_id=?',(request_id,))
                    req['confirmation_answer_id']=None
            elif req['created']:
                # Freeze the questions actually visible when the user submitted this
                # message. A preview which arrives while decomposition runs is ineligible.
                self.db.execute("""INSERT INTO turn_question_candidates
                    SELECT ?,r.request_id FROM turn_requests r JOIN live_experience e USING(request_id)
                    LEFT JOIN messages a ON a.id=r.answer_message_id
                    WHERE r.session=? AND r.user_message_id<? AND r.epoch=? AND e.epoch=r.epoch
                    AND r.publish_user AND length(trim(e.question))>0 AND length(trim(e.preview))>0
                    AND (r.status IN ('queued','running') OR (r.status='completed' AND a.usable AND
                        NOT EXISTS(SELECT 1 FROM messages later LEFT JOIN turn_requests newer
                            ON newer.user_message_id=later.id WHERE later.session=r.session
                            AND later.id>a.id AND later.id<? AND (later.usable OR
                                (newer.publish_user AND newer.epoch=r.epoch AND newer.status IN ('queued','running'))))))
                    AND NOT EXISTS(SELECT 1 FROM turn_clarifications c WHERE c.request_id=r.request_id)
                    AND NOT EXISTS(SELECT 1 FROM turn_quotes q WHERE q.target_ref='p:'||r.request_id
                                   AND q.epoch=r.epoch)""",(request_id,session,req['user_message_id'],req['epoch'],req['user_message_id']))
            return req

    def followup_candidates(self,session,rid):
        rows=self.db.execute("""SELECT p.request_id AS id, u.text AS original_question, e.question
            FROM turn_question_candidates c JOIN turn_requests child ON child.request_id=c.request_id
            JOIN turn_requests p ON p.request_id=c.parent_id JOIN live_experience e ON e.request_id=p.request_id
            JOIN messages u ON u.id=p.user_message_id
            WHERE child.request_id=? AND p.session=? AND child.session=p.session AND child.epoch=p.epoch
            AND child.publish_user AND p.publish_user AND e.epoch=p.epoch AND p.status!='failed'
            AND child.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')
            AND NOT EXISTS(SELECT 1 FROM turn_quotes q WHERE q.request_id=child.request_id)
            ORDER BY u.id DESC""",(rid,session)).fetchall()
        return [dict(r) for r in rows]

    def bind_followup(self,session,rid,parent):
        """Resolve sealing races transactionally. Only an older visible parent can be selected."""
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if parent not in {row['id'] for row in self.followup_candidates(session,rid)}:
                return False
            req=self.request_info(rid)
            exp=self.request_experience(session,parent)
            already_answered=self.db.execute('SELECT 1 FROM turn_quotes WHERE target_ref=? AND epoch=? LIMIT 1',
                                             ('p:'+parent,req['epoch'])).fetchone()
            if not exp or exp['clarifications'] or already_answered or req['status']!='running':
                return False
            integrated=not exp['sealed'] and self.request_info(parent)['status'] in ('queued','running')
            self.db.execute('INSERT INTO turn_quotes VALUES(?,?,?,?)',
                (rid,'p:'+parent,req['epoch'],parent if integrated else None))
            self.db.execute("""INSERT INTO turn_experience(request_id,epoch,parent_id,options) VALUES(?,?,?,'{}')
                ON CONFLICT(request_id) DO UPDATE SET parent_id=excluded.parent_id""",(rid,req['epoch'],parent))
            self.db.execute('UPDATE turn_requests SET confirmation_answer_id=NULL WHERE request_id=?',(rid,))
        self._notify()
        return True

    def resolve_quote(self,session,ref):
        """Look up only a bubble currently visible to this session; never accept supplied text."""
        if not isinstance(ref,str):
            return None
        if not self.db.in_transaction:
            self.expire()
        kind,sep,key=ref.partition(':')
        if not sep or not key:
            return None
        if kind=='m':
            if not key.isascii() or not key.isdigit() or key.startswith('0') or len(key)>19:
                return None
            mid=int(key)
            if mid>9223372036854775807:
                return None
            row=self.db.execute("""SELECT m.role,m.text FROM messages m
                LEFT JOIN turn_requests r ON r.user_message_id=m.id
                WHERE m.session=? AND m.id=? AND m.role IN ('user','assistant') AND
                (m.usable OR (r.status IN ('queued','running','failed') AND r.publish_user
                 AND r.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')))""",(session,mid)).fetchone()
            return dict(id=ref,s=row['text'],role=row['role'],kind='message') if row else None
        if kind=='p':
            row=self.db.execute("""SELECT e.preview,e.question FROM live_experience e
                JOIN turn_requests r USING(request_id) WHERE r.session=? AND e.request_id=?
                AND e.epoch=r.epoch AND r.publish_user AND e.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')
                AND e.preview IS NOT NULL""",(session,key)).fetchone()
            return dict(id=ref,s='\n\n'.join(x for x in row if x),role='assistant',kind='preview') if row else None
        if kind=='c':
            row=self.db.execute("""SELECT c.text FROM live_clarifications c
                JOIN turn_experience e USING(request_id) JOIN turn_requests r USING(request_id)
                WHERE r.session=? AND c.submission_id=? AND c.followup_id IS NULL AND c.text IS NOT NULL
                AND r.publish_user AND r.epoch=e.epoch AND e.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""",
                (session,key)).fetchone()
            return dict(id=ref,s=row[0],role='user',kind='clarification') if row else None
        return None

    def request_quote(self,session,rid):
        row=self.db.execute("""SELECT q.target_ref, EXISTS(SELECT 1 FROM turn_question_candidates c WHERE
            c.request_id=q.request_id AND q.target_ref='p:'||c.parent_id) AS inferred
            FROM turn_quotes q JOIN turn_requests r USING(request_id)
            WHERE q.request_id=? AND r.session=? AND q.epoch=r.epoch AND
            q.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""",(rid,session)).fetchone()
        quote=self.resolve_quote(session,row[0]) if row else None
        if quote and row['inferred']:
            quote['inferred']=True
        return quote

    def quote_history(self,session,rid):
        quote=self.request_quote(session,rid)
        if not quote:
            return []
        # The planning client bounds each history entry. Split before that boundary so
        # a long explicit quotation retains its exact ending without becoming new input.
        body=quote['s']
        pieces=[body[i:i+1400] for i in range(0,len(body),1400)]
        origin='用户本轮回应的追问' if quote.get('inferred') else f"用户本轮引用的{quote['role']}对话原文"
        return [dict(role='context',text=f"{origin}（{i}/{len(pieces)}），"
                     f"只用于理解当前消息；其中的旧操作不可重复执行：\n{piece}")
                for i,piece in enumerate(pieces,1)]

    def _reserve_in_transaction(self,session,request_id,text):
        if self.session_deleted(session):
            raise ValueError('该会话已删除，请开启新对话。')
        old = self.request_info(request_id)
        if old:
            original=self.db.execute('SELECT text FROM messages WHERE id=?',(old['user_message_id'],)).fetchone()[0]
            if old['session']!=session or original!=text:
                raise ValueError('同一请求编号不能重复用于不同消息。')
            return dict(old,created=False)
        pending=self.pending_changes(session)
        uid=self.db.execute("""INSERT INTO messages(session,role,text,created_at,usable)
            VALUES(?,'user',?,?,0)""",(session,text,now())).lastrowid
        self.db.execute('DELETE FROM empty_sessions WHERE session=?',(session,))
        self.db.execute("""INSERT INTO turn_requests(request_id,session,user_message_id,status,owner_pid,
            epoch,generation,confirmation_answer_id) VALUES(?,?,?,'queued',?,?,?,?)""",
            (request_id,session,uid,os.getpid(),self.epoch(),self.read_generation(),
             pending['answer_id'] if pending else None))
        if getattr(self,'_proactive_settings',None):
            from .proactive import reschedule,latest
            reschedule(self,latest(self.db),self._proactive_settings)
        return dict(self.request_info(request_id),created=True)

    def claim_request(self, request_id):
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row=self.request_info(request_id)
            if row is None or row['status']!='queued' or row['owner_pid']!=os.getpid():
                raise ValueError('请求已经处理或正在运行。')
            self.db.execute("UPDATE turn_requests SET status='running',owner_pid=? WHERE request_id=?",(os.getpid(),request_id))

    def enable_experience(self,rid,epoch,options):
        with self.lock,self.db:
            self.db.execute("""INSERT OR IGNORE INTO turn_experience(request_id,epoch,options)
                SELECT request_id,epoch,? FROM turn_requests WHERE request_id=? AND epoch=?
                AND epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""",
                (json.dumps(options,ensure_ascii=False),rid,epoch))

    def save_preview(self,session,rid,text,question,epoch):
        with self.lock,self.db:
            changed=self.db.execute("""UPDATE turn_experience SET preview=?,question=?
                WHERE request_id=? AND epoch=? AND sealed=0 AND preview IS NULL
                AND epoch=(SELECT value FROM meta WHERE key='privacy_epoch')
                AND EXISTS(SELECT 1 FROM turn_requests WHERE request_id=? AND session=?
                    AND status IN ('queued','running') AND publish_user)""",
                (text,question,rid,epoch,rid,session)).rowcount
        self._notify()
        return bool(changed)

    def record_preview_inputs(self,rid,epoch,resident,style_ids):
        audit=dict(version_ids=[item['version_id'] for item in resident['items']],tokens=resident['tokens'],
                   budget=resident['budget'],style_ids=style_ids)
        with self.lock,self.db:
            self.db.execute("""INSERT OR REPLACE INTO turn_preview_inputs SELECT request_id,? FROM turn_experience
                WHERE request_id=? AND epoch=? AND epoch=(SELECT value FROM meta WHERE key='privacy_epoch') AND sealed=0""",
                (json.dumps(audit),rid,epoch))
            self.db.execute("""INSERT OR REPLACE INTO display_preview_sources SELECT request_id,json_extract(audit,'$.version_ids'),json_extract(audit,'$.style_ids')
                FROM turn_preview_inputs WHERE request_id=?""",(rid,))

    def request_experience(self,session,rid):
        row=self.db.execute("""SELECT e.*,p.audit FROM live_experience e JOIN turn_requests r USING(request_id)
            LEFT JOIN turn_preview_inputs p USING(request_id)
            WHERE e.request_id=? AND r.session=? AND e.epoch=r.epoch AND r.publish_user
            AND e.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""",(rid,session)).fetchone()
        if not row:
            return {}
        clarifications=[dict(c) for c in self.db.execute("""SELECT c.submission_id,c.followup_id,
            coalesce(c.text,m.text) AS text FROM live_clarifications c LEFT JOIN turn_requests r
            ON r.request_id=c.followup_id LEFT JOIN messages m ON m.id=r.user_message_id
            WHERE c.request_id=? ORDER BY c.ordinal""",(rid,))]
        return dict(experience_enabled=True,preview=row['preview'] or '',clarifying_question=row['question'] or '',
                    parent_id=row['parent_id'],sealed=bool(row['sealed']),clarifications=clarifications,
                    preview_inputs=json.loads(row['audit']) if row['audit'] else None)

    def seal_experience(self,session,rid,wait_seconds=0):
        """The writer and submit_clarification share this exact cutoff."""
        exp=self.request_experience(session,rid)
        if not exp:
            return {}
        deadline=time.monotonic()+wait_seconds
        while not exp['preview'] and time.monotonic()<deadline:
            with self._updates:
                self._updates.wait(min(.10,max(0.,deadline-time.monotonic())))
            exp=self.request_experience(session,rid)
            if not exp:
                return {}
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute("""UPDATE turn_experience SET sealed=1,
                preview=coalesce(preview,?),question=coalesce(question,?)
                WHERE request_id=? AND epoch=(SELECT value FROM meta WHERE key='privacy_epoch')
                AND EXISTS(SELECT 1 FROM turn_requests WHERE request_id=? AND session=?)""",
                (PREVIEW_FALLBACK,QUESTION_FALLBACK,rid,rid,session))
            exp=self.request_experience(session,rid)
            if exp:
                exp['linked_dialogue']=self.linked_dialogue(session,rid)
                exp['quoted_replies']=[row['user_reply'] for row in exp['linked_dialogue']]
            return exp

    def record_reader_evidence(self,rid,epoch,ids):
        with self.lock,self.db:
            self.db.execute("""INSERT OR REPLACE INTO turn_reader_evidence SELECT request_id,? FROM turn_experience
                WHERE request_id=? AND epoch=? AND epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""",
                (json.dumps(list(dict.fromkeys(ids))),rid,epoch))

    def linked_dialogue(self,session,parent):
        """Snapshot only visible children bound to this parent; never wait for child work."""
        rows=self.db.execute("""SELECT child.request_id,m.text,e.preview,e.question,a.text AS answer,
            proof.verified_ids,details.cited FROM turn_quotes q
            JOIN turn_requests child ON child.request_id=q.request_id JOIN messages m ON m.id=child.user_message_id
            LEFT JOIN live_experience e ON e.request_id=child.request_id AND e.epoch=q.epoch
            LEFT JOIN messages a ON a.id=child.answer_message_id AND a.usable
            LEFT JOIN bubble_details details ON details.message_id=a.id
            LEFT JOIN turn_reader_evidence proof ON proof.request_id=child.request_id
            WHERE q.integrated_into=? AND child.session=? AND child.publish_user AND child.epoch=q.epoch
            AND q.epoch=(SELECT value FROM meta WHERE key='privacy_epoch') ORDER BY m.id""",(parent,session))
        result=[]
        for row in rows:
            ids=list(dict.fromkeys(json.loads(row['verified_ids'] or '[]')+json.loads(row['cited'] or '[]')))
            visible=dict(self.db.execute("""SELECT m.id,'M'||v.memory_id FROM memories m
                JOIN memory_versions v ON v.revision_id=m.id JOIN readable_revisions allow ON allow.id=m.id
                WHERE m.active=1 AND m.id IN (SELECT value FROM json_each(?))
                UNION ALL SELECT -id,'S'||id FROM messages WHERE usable AND -id IN (SELECT value FROM json_each(?))""",
                (json.dumps(ids),json.dumps(ids)))) if ids else {}
            result.append(dict(request_id=row['request_id'],user_reply=row['text'],preliminary_reply=row['preview'],
                               clarifying_question=row['question'],final_reply=row['answer'],
                               verified_ids=[mid for mid in ids if mid in visible],verified_labels=[visible[mid] for mid in ids if mid in visible]))
        return result

    def add_clarification(self,session,rid,text,submission_id):
        if not isinstance(text,str) or not text.strip() or len(text)>6000 or not isinstance(submission_id,str) or not submission_id.strip():
            raise ValueError('需要补充内容与提交编号，最多 6000 字。')
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            exp=self.request_experience(session,rid)
            row=self.request_info(rid)
            if not exp or row['status']=='failed':
                raise ValueError('原请求已失效，请从聊天输入框重新发送。')
            old=self.db.execute('SELECT request_id,followup_id FROM turn_clarifications WHERE submission_id=?',(submission_id,)).fetchone()
            options=json.loads(self.db.execute('SELECT options FROM turn_experience WHERE request_id=?',(rid,)).fetchone()[0])
            if old:
                entry=next((c for c in exp['clarifications'] if c['submission_id']==submission_id),None)
                if old['request_id']!=rid or not entry or entry['text']!=text:
                    raise ValueError('该提交编号已用于另一条补充。')
                child=old['followup_id']
                return dict(mode='followup' if child else 'integrated',followup_id=child,created=False,options=options)
            child=None
            if exp['sealed'] or row['status']=='completed':
                import uuid
                child=uuid.uuid4().hex
                self._reserve_in_transaction(session,child,text)
                self.db.execute('UPDATE turn_requests SET confirmation_answer_id=NULL WHERE request_id=?',(child,))
                self.db.execute('INSERT INTO turn_experience(request_id,epoch,parent_id,options) VALUES(?,?,?,?)',
                                (child,row['epoch'],rid,json.dumps(options,ensure_ascii=False)))
            self.db.execute('INSERT INTO turn_clarifications VALUES(?,?,?,?,?)',(submission_id,rid,None if child else text,child,now()))
            if not child and getattr(self,'_proactive_settings',None):
                from .proactive import reschedule,latest
                reschedule(self,latest(self.db),self._proactive_settings)
        self._notify()
        return dict(mode='followup' if child else 'integrated',followup_id=child,created=True,options=options)

    def _parent_link(self,session,rid,include_quotes):
        return self.db.execute("""SELECT parent.request_id,parent.status,q.integrated_into,
            u.text AS original_question,CASE WHEN a.usable THEN a.text END AS prior_reply,
            child.user_message_id,cu.created_at
            FROM turn_requests child JOIN messages cu ON cu.id=child.user_message_id
            LEFT JOIN turn_experience e ON e.request_id=child.request_id AND e.epoch=child.epoch
            LEFT JOIN turn_quotes q ON q.request_id=child.request_id AND q.epoch=child.epoch
            JOIN turn_requests parent ON parent.request_id=coalesce(e.parent_id,
                CASE WHEN ? AND substr(q.target_ref,1,2)='p:' THEN substr(q.target_ref,3) END)
            JOIN messages u ON u.id=parent.user_message_id LEFT JOIN messages a ON a.id=parent.answer_message_id
            WHERE child.request_id=? AND child.session=? AND parent.session=child.session AND parent.publish_user
            AND child.publish_user AND parent.epoch=child.epoch AND u.id<cu.id
            AND child.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""",(include_quotes,rid,session)).fetchone()

    def clarification_context(self,session,rid,*,include_quotes=False):
        """Keep a marked follow-up attached to its actual question across interleaved chat."""
        ancestry=[]
        while True:
            parent=self._parent_link(session,rid,include_quotes)
            if not parent:break
            rid=parent['request_id']
            exp=self.request_experience(session,rid)
            if not exp:break
            previous=self.db.execute("""SELECT c.text AS detail,c.created_at AS stamp FROM live_clarifications c
                WHERE c.request_id=? AND c.followup_id IS NULL AND c.created_at<=?
                UNION ALL SELECT m.text,m.created_at FROM turn_requests s JOIN messages m ON m.id=s.user_message_id
                LEFT JOIN turn_experience e ON e.request_id=s.request_id LEFT JOIN turn_quotes q ON q.request_id=s.request_id
                WHERE s.session=? AND s.publish_user AND (e.parent_id=? OR q.integrated_into=?) AND m.id<?
                AND s.epoch=(SELECT value FROM meta WHERE key='privacy_epoch') ORDER BY stamp""",
                (rid,parent['created_at'],session,rid,rid,parent['user_message_id']))
            ancestry.append(dict(original_question=parent['original_question'],preliminary_reply=exp['preview'],
                                 clarifying_question=exp['clarifying_question'],
                                 user_details=[r[0] for r in previous],
                                 prior_reply=parent['prior_reply']))
        return list(reversed(ancestry))

    def await_parent_answer(self,session,rid,progress):
        # A late continuation may retrieve in parallel; its final answer can
        # also use the parent's published reply. The parent never waits on it.
        notified=False
        while True:
            parent=self._parent_link(session,rid,True)
            if not parent or parent['integrated_into'] or parent['status'] not in ('queued','running'):
                return self.clarification_context(session,rid,include_quotes=True)
            self.guard_request(rid)
            if not notified:
                progress('回答助手 · 等待原问题的终答')
                notified=True
            self.recover_abandoned(session)
            with self._updates:
                self._updates.wait(.15)

    def completed_request(self, request_id):
        with self.lock:
            self.expire()
            row=self.db.execute("""SELECT r.*,m.text FROM turn_requests r JOIN messages m ON m.id=r.answer_message_id
                WHERE r.request_id=? AND r.status='completed' AND m.usable AND r.epoch=(
                    SELECT value FROM meta WHERE key='privacy_epoch')""",(request_id,)).fetchone()
            if not row:
                raise RuntimeError('之前完成的回复已失效。')
            delivery=self.db.execute('SELECT detail FROM logs.bubble_retrieval WHERE message_id=?',(row['answer_message_id'],)).fetchone()
            sent=json.loads(delivery[0]).get('sent',[]) if delivery else []
            return dict(answer=row['text'],receipts=[],memories=[],ids=sent,messages=[],metrics={'request_id':request_id,'answer_mode':'already_completed'},
                        mutated=False,epoch=row['epoch'],request_id=request_id,user_message_id=row['user_message_id'],
                        answer_message_id=row['answer_message_id'])

    def fail_request(self, request_id):
        with self.lock,self.db:
            self.db.execute("UPDATE turn_requests SET status='failed' WHERE request_id=? AND status IN ('queued','running')",(request_id,))
        self._notify()

    def recover_abandoned(self, session=None):
        import psutil
        with self.lock:
            sql = """SELECT r.request_id,r.owner_pid,m.created_at FROM turn_requests r
                JOIN messages m ON m.id=r.user_message_id WHERE r.status IN ('queued','running')"""
            rows = list(self.db.execute(sql if session is None else sql+' AND r.session=?',() if session is None else (session,)))
        abandoned = []
        for rid,pid,created in rows:
            try:
                proc=psutil.Process(pid)
                dead = proc.create_time()>datetime.fromisoformat(created).timestamp()+1 or proc.status()==psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                dead=True
            except (psutil.AccessDenied, OSError):
                continue
            if dead:
                abandoned.append((rid,pid))
        if abandoned:
            with self.lock,self.db:
                changed=self.db.executemany("""UPDATE turn_requests SET status='failed' WHERE request_id=? AND owner_pid=?
                    AND status IN ('queued','running')""",abandoned).rowcount
            self._notify()
            return changed
        return 0

    def read_generation(self):
        return self.db.execute("SELECT value FROM meta WHERE key='read_generation'").fetchone()[0]

    def guard_request(self, request_id, *, inside_transaction=False):
        if not request_id:
            return
        with self.lock:
            if not inside_transaction:
                self.expire()
            row=self.request_info(request_id)
            if (not row or row['status']!='running' or row['epoch']!=self.epoch()
                    or (row['snapshot_ready'] and row['generation']!=self.read_generation()) or (inside_transaction and self.db.execute(
                       """SELECT 1 FROM memories WHERE (active=1 OR reason='superseded')
                          AND expires_at IS NOT NULL AND julianday(expires_at)<=julianday(?) LIMIT 1""",(now(),)).fetchone())):
                raise RuntimeError('处理期间来源权限、版本或状态已变化，请重新提问。')
            if (row['quote_ref'] and row['quote_epoch']==row['epoch']
                    and not self.resolve_quote(row['session'],row['quote_ref'])):
                raise RuntimeError('所引用的消息已失效，请重新提问。')

    def request_phase(self, request_id, phase):
        with self.lock,self.db:
            self.db.execute("UPDATE turn_requests SET phase=? WHERE request_id=? AND status='running'",(phase,request_id))
        self._notify()

    def wait_for_prior_effects(self, request_id, progress=None, *, resources=()):
        current=self.request_info(request_id)
        if resources:
            with self.lock,self.db:
                self.db.executemany('INSERT OR IGNORE INTO turn_write_scopes VALUES(?,?)',
                                    [(request_id,key) for key in resources])
        notified=False
        while True:
            self.guard_request(request_id)
            with self.lock:
                blocked=self.db.execute("""SELECT 1 FROM turn_requests r WHERE session=? AND user_message_id<?
                    AND status IN ('queued','running') AND phase NOT IN ('readonly','ready') AND
                    (?=0 OR NOT EXISTS(SELECT 1 FROM turn_write_scopes s WHERE s.request_id=r.request_id)
                    OR EXISTS(SELECT 1 FROM turn_write_scopes s JOIN turn_write_scopes mine USING(resource)
                              WHERE s.request_id=r.request_id AND mine.request_id=?)) LIMIT 1""",
                    (current['session'],current['user_message_id'],len(resources),request_id)).fetchone()
            if not blocked:
                with self.lock,self.db:
                    self.db.execute('BEGIN IMMEDIATE')
                    self.guard_request(request_id,inside_transaction=True)
                    self.db.execute('UPDATE turn_requests SET generation=?,snapshot_ready=1 WHERE request_id=?',
                                    (self.read_generation(),request_id))
                return
            if progress and not notified:
                progress('等待前一条消息的写入结果')
                notified=True
            self.recover_abandoned(current['session'])
            with self._updates:
                self._updates.wait(.10)

    def schedule_review(self, delay=60):
        with self.lock:
            timer = getattr(self,'_review_timer',None)
            if timer:
                timer.cancel()
            def run():
                with self.lock:
                    if self._review_timer is timer:
                        graph_review.refresh(self)
            timer = threading.Timer(delay,run)
            timer.daemon = True
            self._review_timer = timer
            timer.start()

    def close(self):
        recovery=getattr(self,'_write_recovery',None)
        if recovery:recovery.close()
        with self.lock:
            worker = getattr(self, '_derivation_worker', None)
            if worker:
                worker.close()
            timer = getattr(self,'_review_timer',None)
            if timer:
                timer.cancel()
                self._review_timer = None
            self.db.close()

    def resident_context(self,settings,exclude_ids=()):
        with self.lock:
            if not self.db.in_transaction:
                self.expire()
            return resident.context(self.db,settings or {},exclude_ids)

    def language_habits(self):
        rows=self.db.execute("""SELECT f.object,f.quote,f.qualifiers,x.text FROM memory_facts f
            JOIN messages x ON x.id=f.message_id AND x.usable AND x.role='user'
            JOIN memories m ON m.id=f.revision_id JOIN readable_revisions a ON a.id=m.id
            WHERE m.active AND f.relation='interpretation' AND f.subject='用户'
              AND NOT coalesce(json_extract(f.qualifiers,'$.negated'),0)
              AND coalesce(json_extract(f.qualifiers,'$.certainty'),'confirmed')='confirmed'""")
        return list(dict.fromkeys(value for value,quote,qualifiers,raw in rows
            if confirmed_interpretation(dict(relation='interpretation',object=value,quote=quote,**json.loads(qualifiers)),raw)))

    def shown_dates(self):
        shown = {}
        for revision,day in self.db.execute("""SELECT j.value,date(msg.created_at,'+8 hours')
            FROM bubble_details b JOIN messages msg ON msg.id=b.message_id, json_each(b.cited) j
            WHERE msg.role='assistant' AND msg.usable GROUP BY j.value,date(msg.created_at,'+8 hours')"""):
            shown.setdefault(revision,[]).append(day)
        return shown

    def revision(self):
        return self.db.execute("SELECT value FROM meta WHERE key='revision'").fetchone()[0]

    def epoch(self):
        return self.db.execute("SELECT value FROM meta WHERE key='privacy_epoch'").fetchone()[0]

    def bump(self, privacy=False, *, keep_display=False, clear_display=False):
        self.db.execute("UPDATE meta SET value=value+1 WHERE key='revision'")
        self.db.execute("DELETE FROM graph_review")
        if privacy:
            if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='context_events'").fetchone():
                self.db.execute('UPDATE context_events SET receipt=NULL WHERE owner IS NOT NULL AND receipt IS NOT NULL')
            if not keep_display:
                self.db.execute('DELETE FROM memory_write_jobs')
                self.db.execute('DELETE FROM displayed_history')
                if clear_display:
                    transcript.purge(self.db)
                self.db.execute("DELETE FROM archived_previews WHERE 'p:'||request_id NOT IN (SELECT ref FROM display_bubbles)")
                self.db.execute("DELETE FROM display_preview_sources WHERE 'p:'||request_id NOT IN (SELECT ref FROM display_bubbles)")
                self.db.execute("""DELETE FROM archived_references WHERE message_id NOT IN (
                    SELECT message_id FROM display_bubbles WHERE message_id IS NOT NULL UNION
                    SELECT confirmed FROM display_bubbles WHERE confirmed IS NOT NULL)""")
                self.db.execute("""DELETE FROM display_bubbles WHERE kind='user' AND message_id IN(
                    SELECT user_message_id FROM turn_requests WHERE status!='completed' AND publish_user)""")
            self.db.execute('DELETE FROM turn_experience')
            self.db.execute('DELETE FROM pending_changes')
            self.db.execute("DELETE FROM logs.intent_details")
            self.db.execute("DELETE FROM review_questions")
            self.db.execute('DELETE FROM logs.turn_context')
            self.db.execute('DELETE FROM logs.recall_summaries')
            self.db.execute('DELETE FROM logs.bubble_retrieval')
            self.db.execute("UPDATE meta SET value=value+1 WHERE key='privacy_epoch'")

    def memories(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM memories WHERE active=1 ORDER BY id")]

    def query_memories(self, historical):
        """Read versions, indexed time roles and source presence together for one plan."""
        visibility = ('JOIN readable_revisions a ON a.id=m.id' if historical else 'WHERE m.active=1')
        return [dict(row) for row in self.db.execute(f"""
            SELECT m.*, coalesce(v.memory_id,m.id) AS memory_id, coalesce(v.version,1) AS version,
                   t.time_kind, EXISTS(SELECT 1 FROM sources s WHERE s.memory_id=m.id) AS has_source
            FROM memories m LEFT JOIN memory_versions v ON v.revision_id=m.id
            LEFT JOIN memory_times t ON t.memory_id=m.id {visibility} ORDER BY m.id""")]

    def time_details(self,row):
        saved=self.db.execute('SELECT time_kind,certainty FROM memory_times WHERE memory_id=?',(row['id'],)).fetchone()
        return self._format_time(row,saved)

    @staticmethod
    def _format_time(row,saved):
        kind,certainty = saved if saved else legacy_time(row['text'])
        if not row['event_start']:
            certainty='unknown'
        return {'time_kind':kind,'certainty':certainty}

    def packet_metadata(self, rows):
        """Fetch version and episode timing in the same read for each batch of selected IDs."""
        by_id = {row['id']: row for row in rows}
        result = {mid: (dict(memory_id=mid,version=1), {}) for mid in by_id}
        ids = [mid for mid in by_id if mid > 0]
        for start in range(0,len(ids),500):
            batch = ids[start:start+500]
            marks = ','.join('?' for _ in batch)
            records = self.db.execute(f"""SELECT m.id,coalesce(v.memory_id,m.id),coalesce(v.version,1),
                t.time_kind,t.certainty FROM memories m
                LEFT JOIN memory_versions v ON v.revision_id=m.id
                LEFT JOIN memory_times t ON t.memory_id=m.id WHERE m.id IN ({marks})""",batch)
            for mid, logical, version, kind, certainty in records:
                row = by_id[mid]
                saved = (kind,certainty) if kind is not None else None
                timing = self._format_time(row,saved) if row['kind']=='episode' else {}
                result[mid] = (dict(memory_id=logical,version=version),timing)
        return result

    def plans(self, start=None, end=None):
        sql = "SELECT * FROM memories WHERE active=1 AND state='plan'"
        sql += """ AND NOT EXISTS (SELECT 1 FROM current_plan_status s JOIN memory_versions v
            ON v.memory_id=s.memory_id WHERE v.revision_id=memories.id AND s.status='cancelled')"""
        args = []
        if start:
            sql += " AND event_end>=?"
            args.append(str(start))
        if end:
            sql += " AND event_start<=?"
            args.append(str(end))
        sql += " ORDER BY event_start IS NULL,event_start,id"
        return [dict(row) for row in self.db.execute(sql,args)]

    def raw(self):
        return [dict(r) for r in self.db.execute("""SELECT m.* FROM messages m WHERE m.usable=1 AND m.role='user'
            AND NOT EXISTS(SELECT 1 FROM turn_requests r WHERE r.user_message_id=m.id AND r.status IN ('queued','running'))
            ORDER BY m.id""")]

    def sessions(self):
        return [r['sid'] for r in self.session_list()]

    def session_deleted(self, session):
        return self.db.execute('SELECT 1 FROM deleted_sessions WHERE session=?',(session,)).fetchone() is not None

    def delete_session(self,session):
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.db.execute('INSERT OR IGNORE INTO deleted_sessions VALUES(?)',(session,))
            self.db.execute('DELETE FROM memory_write_jobs WHERE session=?',(session,))
            self.db.execute('DELETE FROM display_bubbles WHERE session=?',(session,))
            self.db.execute('DELETE FROM display_preview_sources WHERE request_id IN (SELECT request_id FROM turn_requests WHERE session=?)',(session,))
            self.db.execute('DELETE FROM empty_sessions WHERE session=?',(session,))
            self.db.execute('UPDATE messages SET usable=0 WHERE session=?',(session,))
            self.db.execute("""UPDATE turn_requests SET status='failed',publish_user=0 WHERE session=?
                AND status IN ('running','queued')""",(session,))
            for table in ('archived_previews','turn_experience'):
                self.db.execute(f'DELETE FROM {table} WHERE request_id IN (SELECT request_id FROM turn_requests WHERE session=?)',(session,))
            self.db.execute('DELETE FROM pending_changes WHERE session=?',(session,))
            self.db.execute('DELETE FROM displayed_history WHERE id IN (SELECT id FROM messages WHERE session=?)',(session,))
            self.db.execute('DELETE FROM archived_references WHERE message_id IN (SELECT id FROM messages WHERE session=?)',(session,))
            self.db.execute('DELETE FROM logs.turn_context WHERE turn_id IN (SELECT id FROM logs.turns WHERE session=?)',(session,))
            self.db.execute('DELETE FROM logs.turns WHERE session=?',(session,))
            self.bump()
        self._notify()

    def create_session(self,session):
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            if self.session_deleted(session):
                raise ValueError('该会话已删除。')
            self.db.execute("""INSERT OR IGNORE INTO empty_sessions SELECT ?,? WHERE NOT EXISTS
                (SELECT 1 FROM messages WHERE session=?)""",(session,now(),session))

    def session_list(self):
        return [dict(r) for r in self.db.execute("""WITH visible AS (
            SELECT b.session,b.kind AS role,m.text,b.created_at,row_number() OVER (PARTITION BY b.session
                ORDER BY CASE WHEN b.kind='user' THEN 0 ELSE 1 END,b.turn_id,b.position) AS ordinal
            FROM display_bubbles b LEFT JOIN messages m ON m.id=b.message_id)
            SELECT sid,name FROM (
              SELECT session AS sid,coalesce(max(CASE WHEN ordinal=1 AND role='user' THEN substr(text,1,13) END),'新对话') AS name,
                     coalesce(max(CASE WHEN role='user' THEN created_at END),min(created_at)) AS activity
              FROM visible GROUP BY session
              UNION ALL SELECT session,'新对话',created_at FROM empty_sessions e
              WHERE NOT EXISTS(SELECT 1 FROM messages m WHERE m.session=e.session)
            ) ORDER BY activity DESC,sid""")]

    def history(self, session, limit=8):
        rows = self.db.execute(
            "SELECT id,role,text,created_at FROM messages WHERE session=? AND usable=1 ORDER BY id DESC LIMIT ?",
            (session, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def planning_history(self,session,limit=8,*,before_user_id=None):
        """Use derived context for earlier user turns; the chat screen still displays the originals."""
        rows=self.db.execute("""SELECT m.id,m.role,m.created_at,CASE WHEN m.role='assistant' THEN substr(m.text,1,1600)
            ELSE coalesce((SELECT group_concat(text,'；') FROM (
                SELECT k.text FROM source_ranges s JOIN memories k ON k.id=s.memory_id
                JOIN readable_revisions a ON a.id=k.id WHERE s.message_id=m.id AND k.active
                GROUP BY k.id ORDER BY min(s.source_id))),
                 (SELECT details FROM logs.intent_details WHERE message_id=m.id),'先前对话') END AS text
            FROM messages m
            LEFT JOIN turn_requests r ON r.user_message_id=m.id OR r.answer_message_id=m.id
            WHERE m.session=? AND m.usable AND (r.request_id IS NULL OR r.status='completed')
              AND (? IS NULL OR coalesce(r.user_message_id,m.id)<?)
            ORDER BY coalesce(r.user_message_id,m.id) DESC,m.id DESC LIMIT ?""",
            (session,before_user_id,before_user_id,limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def evidence(self, memory_id):
        return [dict(r) for r in self.db.execute("""
            SELECT s.message_id,s.quote,
                   CASE WHEN m.usable=1 THEN m.text ELSE s.quote END AS text,
                   m.created_at,m.session
            FROM source_ranges s JOIN messages m ON m.id=s.message_id
            JOIN memories k ON k.id=s.memory_id JOIN readable_revisions a ON a.id=k.id
            WHERE s.memory_id=? AND k.active=1 ORDER BY m.id,s.source_id
        """, (memory_id,))]

    def _revoke(self, memory_ids=(), message_ids=(), reason="forgotten", source_quote=None):
        """撤销目标及原句重叠的派生记忆；原始整段隐藏，独立原句的事实保留。"""
        ids = set(memory_ids)
        pending = []
        sources = set()
        def include_memory(mid):
            rows = self.db.execute('SELECT message_id,starts,char_length FROM source_ranges WHERE memory_id=?',(mid,))
            for sid, starts, length in rows:
                pending.extend((sid,p,p+length) for p in json.loads(starts))
        for mid in ids:
            include_memory(mid)
        for sid in message_ids:
            raw = self.db.execute('SELECT text FROM messages WHERE id=?',(sid,)).fetchone()[0]
            if source_quote:
                pending.extend((sid,p,p+len(source_quote)) for p in provenance.occurrences(raw,source_quote))
            else:
                pending.append((sid,0,len(raw)))
        seen = set()
        linked = {}
        while pending:
            sid, start, end = pending.pop()
            sources.add(sid)
            if reason=='superseded' or (sid,start,end) in seen:
                continue
            seen.add((sid,start,end))
            if sid not in linked:
                linked[sid] = [(mid,json.loads(starts),length) for mid,starts,length in self.db.execute(
                    'SELECT memory_id,starts,char_length FROM source_ranges WHERE message_id=?',(sid,))]
            for mid, starts, length in linked[sid]:
                if mid not in ids and any(p<end and start<p+length for p in starts):
                    ids.add(mid)
                    # A broad overlapping summary may also cover independent sibling facts.
                    # Hide its other complete messages without extending the user's forgotten span.
                    sources.update(r[0] for r in self.db.execute(
                        'SELECT message_id FROM source_ranges WHERE memory_id=?',(mid,)))
        if reason!='superseded':
            transcript.revoke(self.db,ids,sources)
        if sources:
            q = ','.join('?' * len(sources))
            self.db.execute(f"UPDATE messages SET usable=0 WHERE id IN ({q})", tuple(sources))
        if ids:
            q = ','.join('?' * len(ids))
            self.db.execute(f"UPDATE memories SET active=0,reason=? WHERE id IN ({q}) AND (active=1 OR reason='superseded')", (reason, *ids))
            if reason!='superseded':
                self.db.execute(f'DELETE FROM plan_status_entries WHERE memory_id IN (SELECT memory_id FROM memory_versions WHERE revision_id IN ({q}))',tuple(ids))
                self.db.execute(f'DELETE FROM fact_entries WHERE revision_id IN ({q})',tuple(ids))
                self.db.execute(f'DELETE FROM representations WHERE revision_id IN ({q})',tuple(ids))
                self.db.execute(f'DELETE FROM source_links WHERE memory_id IN ({q})',tuple(ids))
                self.db.execute(f'DELETE FROM derivation_jobs WHERE revision_id IN ({q})',tuple(ids))
                self.db.execute('''DELETE FROM quote_refs WHERE NOT EXISTS(SELECT 1 FROM source_links WHERE ref_id=quote_refs.id)
                    AND NOT EXISTS(SELECT 1 FROM fact_entries WHERE ref_id=quote_refs.id)
                    AND NOT EXISTS(SELECT 1 FROM plan_status_entries WHERE ref_id=quote_refs.id)''')
            self.db.execute(f"DELETE FROM embeddings WHERE memory_id IN ({q})", tuple(ids))
        # 助手回复可能转述了任意旧记忆，全部退出上下文。原始用户片段按来源组撤销。
        self.db.execute("UPDATE messages SET usable=0 WHERE role='assistant'")
        return sorted(ids)

    def expire(self):
        with self.lock, self.db:
            ids = [r[0] for r in self.db.execute(
                "SELECT id FROM memories WHERE (active=1 OR reason='superseded') AND expires_at IS NOT NULL AND julianday(expires_at)<=julianday(?)", (now(),))]
            if ids:
                self._revoke(ids, reason="expired")
                self.bump(privacy=True)
            return ids

    @staticmethod
    def _fingerprint(op):
        data = {k: op[k] for k in ('kind', 'text', 'state', 'event_start', 'event_end', 'expires_at')}
        return digest(json.dumps(data, ensure_ascii=False, sort_keys=True))

    def _match_add(self, op, fingerprint, source_text):
        """Return an equivalent active revision, or an unambiguous conflicting slot."""
        incoming = op.get('facts') or []
        terms = op.get('search_terms', [])
        if not isinstance(terms, list) or not all(isinstance(term, str) for term in terms):
            return None, None
        if not isinstance(incoming, list) or not all(
            isinstance(f, dict) and all(isinstance(f.get(k), str) and f[k].strip()
                                        for k in ('subject', 'relation', 'object', 'quote'))
            and f['quote'] in op['quote'] and f.get('verified', True) is True for f in incoming
        ):
            return None, None
        keys = {reps.fact_key(f) for f in incoming}
        scopes = {reps.fact_key(f, include_object=False) for f in incoming}
        # Two undated accounts of an event can describe separate occurrences.
        cross_summary = bool(incoming) and (op['kind'] == 'semantic' or bool(op['event_start']))
        candidates = ['SELECT id FROM memories WHERE active=1 AND content_hash=?']
        params = [fingerprint]
        if cross_summary:
            candidates.append('SELECT revision_id FROM memory_facts WHERE subject=? AND relation=? AND object=?')
            params.extend(incoming[0][key] for key in ('subject', 'relation', 'object'))
        if op['slot']:
            candidates.append("SELECT id FROM memories WHERE active=1 AND slot!='' AND slot=?")
            params.append(op['slot'])
        rows = self.db.execute(f"""WITH candidates(id) AS ({' UNION '.join(candidates)})
            SELECT m.id,m.text,t.time_kind,t.certainty,s.summary AS style
            FROM candidates c JOIN memories m ON m.id=c.id
            LEFT JOIN memory_times t ON t.memory_id=m.id LEFT JOIN styles s ON s.memory_id=m.id
            WHERE m.active=1 AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))
              AND m.kind=? AND m.state=? AND m.slot=? AND m.event_start IS ? AND m.event_end IS ?
              AND m.expires_at IS ? ORDER BY (m.text=?) DESC,m.id""",
            [*params, *(op[k] for k in ('kind', 'state', 'slot', 'event_start', 'event_end', 'expires_at', 'text'))]).fetchall()
        stored = reps.load_representations(self.db, (row['id'] for row in rows), quotes=False, core_only=True)
        conflicts = []
        for row in rows:
            if op['kind'] == 'episode':
                timing = (row['time_kind'], row['certainty']) if row['time_kind'] else legacy_time(row['text'])
                if timing != (op['time_kind'], op['certainty']):
                    continue
            mid = row['id']
            old = stored[mid]
            same_text = row['text'] == op['text']
            if row['style'] == (op.get('style') or None):
                if keys and old['status'] == 'ready':
                    if (same_text or cross_summary) and keys == {reps.fact_key(f) for f in old['facts']}:
                        return mid, None
                    # A replay of the exact same dated episode may refine a legacy model's
                    # predicate wording. Keep both sourced representations on the same event.
                    if (same_text and op['kind']=='episode' and op['event_start']
                            and self._same_source_wording(mid,op['quote'],source_text)):
                        original=reps.load_representations(self.db,[mid],core_only=True)[mid]['facts']
                        def witnesses(facts):
                            return sorted((f['quote'],reps.fact_key(dict(f,relation=''))) for f in facts)
                        if (all(source_text.count(f['quote'])==1 for f in incoming)
                                and witnesses(incoming)==witnesses(original)):
                            return mid,None
                elif same_text and self._same_source_wording(mid, op['quote'], source_text):
                    # Legacy entries have no complete fact set; require the same source wording.
                    return mid, None
            if op['slot'] and not same_text:
                if scopes == {reps.fact_key(f, include_object=False) for f in old['facts']}:
                    conflicts.append(mid)
        return None, conflicts[0] if len(conflicts) == 1 else None

    def _same_source_wording(self, mid, quote, text):
        return self.db.execute("""SELECT 1 FROM sources s JOIN messages m ON m.id=s.message_id
            WHERE s.memory_id=? AND s.quote=? AND m.text=? LIMIT 1""", (mid, quote, text)).fetchone() is not None

    def verified_style_scope(self,candidate_ids):
        from .style_maintenance import scope
        with self.lock:
            return scope(self.db,candidate_ids)

    def validate(self, operations, user_text, *, bind_relations=False,allow_replace=True):
        if not isinstance(operations, list) or len(operations) > 1000:
            raise ValueError("operations 必须是数组，且不能超过 1000 项。")
        active = {r['id']: r for r in self.memories()}
        raw_ids = {r['id'] for r in self.raw()}
        clean, touched = [], set()
        for op in operations:
            if not isinstance(op, dict):
                raise ValueError("记忆操作必须是对象。")
            action = op.get('action')
            if action=='LINK':
                quote = op.get('quote')
                if op.get('target_id') not in active or not isinstance(quote,str) or not quote.strip() or quote not in user_text:
                    raise ValueError('合并来源缺少有效目标或原文。')
                if not self._same_source_wording(op['target_id'], quote, user_text):
                    raise ValueError('LINK 需要相同原始消息和引文；新的措辞请用 ADD 提供事实与限定，交由存储层核对。')
                clean.append(dict(action=action,target_id=op['target_id'],quote=quote) |
                             ({'intent_id':op['intent_id']} if op.get('intent_id') else {}))
                continue
            if action=='PLAN_STATUS':
                target = active.get(op.get('target_id'))
                if not target or target['state']!='plan' or op.get('status') not in ('cancelled','written','submitted','completed'):
                    raise ValueError('日程状态或目标无效。')
                quote = op.get('quote')
                if not isinstance(quote,str) or not quote.strip() or quote not in user_text:
                    raise ValueError('日程变更需要本轮原文依据。')
                clean.append(dict(action=action,target_id=target['id'],status=op['status'],quote=quote))
                continue
            if action == 'CLEAR_CONTEXT':
                if {'action': action} not in clean:
                    clean.append({'action': action})
                continue
            if action == 'FORGET_SOURCE':
                target = op.get('message_id')
                if type(target) is not int or target not in raw_ids:
                    raise ValueError("原始消息不存在或已失效。")
                quote=op.get('quote')
                source_text=self.db.execute('SELECT text FROM messages WHERE id=?',(target,)).fetchone()[0]
                if not isinstance(quote,str) or not quote.strip() or quote not in source_text:
                    raise ValueError('遗忘原始片段必须指定该片段中的连续原句。')
                clean.append({'action':action, 'message_id':target,'quote':quote})
                continue
            if action not in ('ADD','UPDATE','DELETE'):
                raise ValueError("未知操作类型。")
            item = {'action':action}
            if op.get('intent_id'):
                item['intent_id']=op['intent_id']
            if action != 'ADD':
                target = op.get('target_id')
                if action=='UPDATE' and type(target) is int and target in touched:
                    prev=next((r for r in clean if r['action']=='UPDATE' and r.get('target_id')==target),None)
                    next_op=self.validate([op],user_text,bind_relations=bind_relations)[0]
                    if prev is not None and not write_jobs.conflicts(prev,next_op) and not prev.get('style_sources') and not next_op.get('style_sources'):
                        prev['_update_sources']=list(dict.fromkeys([*prev.get('_update_sources',[prev['quote']]),next_op['quote']]))
                        prev['facts']=[*(prev.get('facts') or []),*(next_op.get('facts') or [])]
                        prev['search_terms']=list(dict.fromkeys([*prev['search_terms'],*next_op['search_terms']]))
                        continue
                historical_delete=action=='DELETE' and type(target) is int and self.db.execute(
                    'SELECT 1 FROM readable_revisions WHERE id=?',(target,)).fetchone()
                if type(target) is not int or (target not in active and not historical_delete) or target in touched:
                    raise ValueError("目标记忆不存在或本轮重复修改。")
                touched.add(target)
                item['target_id'] = target
            if action == 'DELETE':
                clean.append(item)
                continue
            text, quote = op.get('text'), op.get('quote')
            if turn_only_reason(op,user_text) or any(isinstance(f,dict) and not confirmed_interpretation(f,user_text)
                                                    for f in op.get('facts') or []):
                raise ValueError('当前原话不足以作为长期交流偏好或用语约定的依据。')
            if not isinstance(text,str) or not text.strip() or len(text)>1200:
                raise ValueError("每条记忆需包含 1～1200 字符。")
            if not isinstance(quote,str) or not quote.strip() or quote not in user_text:
                raise ValueError("记忆必须引用本轮用户消息中的原句，不能编造来源。")
            kind, state = op.get('kind'), op.get('state','fact')
            if kind not in ('semantic','episode') or state not in ('fact','plan'):
                raise ValueError("记忆类别或事实状态无效。")
            if state == 'plan' and kind != 'episode':
                raise ValueError("出行等计划应归入情景记忆。")
            slot = op.get('slot','')
            if not isinstance(slot,str) or len(slot)>120:
                raise ValueError("slot 无效。")
            if kind=='episode':
                inferred_kind,inferred_certainty=legacy_time(text)
                time_kind=op.get('time_kind') or inferred_kind
                certainty=op.get('certainty') or inferred_certainty
                if time_kind not in KINDS or certainty not in CERTAINTIES:
                    raise ValueError('事件时间类型或确定性无效。')
                item.update(time_kind=time_kind,certainty=certainty)
            style=op.get('style')
            if style and (kind!='semantic' or not isinstance(style,str) or len(style)>240):
                raise ValueError('学习偏好须来自语义记忆，限 240 字。')
            item['style']=style
            item.update(text=text.strip(), quote=quote, kind=kind, state=state, slot=slot)
            for name in ('event_start','event_end'):
                value = op.get(name)
                if value is not None:
                    value = date.fromisoformat(value).isoformat()
                item[name] = value
            if bool(item['event_start']) != bool(item['event_end']):
                raise ValueError("事件时间范围需要同时提供开始和结束日期。")
            if item['event_start'] and item['event_start'] > item['event_end']:
                raise ValueError("事件开始日期晚于结束日期。")
            if state == 'plan' and re_relative(text):
                raise ValueError("计划中的相对日期必须转为绝对日期后再保存。")
            expiry = op.get('expires_at')
            if expiry:
                dt = datetime.fromisoformat(expiry.replace('Z','+00:00'))
                if dt.tzinfo is None:
                    raise ValueError("过期时间必须包含时区。")
                expiry = dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
                if expiry <= now():
                    raise ValueError("过期时间已经过去。")
            item['expires_at'] = expiry or None
            item.update(facts=op.get('facts'),search_terms=op.get('search_terms',[]))
            if 'style_sources' in op:
                spans=op['style_sources']
                if (action!='UPDATE' or not style or not slot.startswith('style.') or not isinstance(spans,list)
                        or not spans or not all(isinstance(q,str) and q.strip() and q in quote for q in spans)
                        or not isinstance(item['facts'],list) or not item['facts']
                        or not all(isinstance(f,dict) and isinstance(f.get('quote'),str) and f['quote']
                                   and any(f['quote'] in q for q in spans) for f in item['facts'])):
                    raise ValueError('合并修正须保留每项事实对应的原句。')
                source_ranges=[(q,provenance.occurrences(user_text,q)) for q in spans]
                for fact in item['facts']:
                    offset=fact.get('offset')
                    if offset is not None and (type(offset) is not int or
                            offset not in provenance.bound_starts(fact['quote'],source_ranges)):
                        raise ValueError('合并修正的事实位置须落在已核对的来源中。')
                item['style_sources']=list(dict.fromkeys(spans))
            if 'resident' in op:
                marker=resident.nomination(op['resident'])
                if marker and marker['quote'] in quote:
                    item['resident']=marker
            if bind_relations and isinstance(item['facts'],list):
                previous = {r[0] for r in self.db.execute(
                    'SELECT DISTINCT relation FROM fact_entries WHERE revision_id=?',(item.get('target_id'),))}
                canonical = []
                for fact in item['facts']:
                    if (isinstance(fact,dict) and all(isinstance(fact.get(k),str) and fact[k].strip()
                            for k in ('subject','relation','object','quote')) and fact['quote'] in user_text
                            and confirmed_interpretation(fact,user_text)):
                        _,name = relation_catalog.resolve(self.db,fact['relation'],fact,write=True,previous=previous)
                        fact=dict(fact,relation=name,original_relation=fact['relation'])
                    canonical.append(fact)
                item['facts']=canonical
            if action == 'ADD' and slot:
                _, conflict = self._match_add(item, self._fingerprint(item), user_text)
                if conflict is not None:
                    if not allow_replace:
                        raise ValueError('新增内容与已有属性冲突，需要确认后修改')
                    if conflict in touched:
                        raise ValueError('本轮对同一属性给出了多种修改。')
                    touched.add(conflict)
                    item.update(action='UPDATE', target_id=conflict)
            clean.append(item)
        return clean

    def pending_changes(self,session,request_id=None):
        if request_id:
            row=self.db.execute('''SELECT p.*,m.text FROM pending_changes p JOIN messages m ON m.id=p.source_id
                JOIN turn_requests r ON r.confirmation_answer_id=p.answer_id AND r.session=p.session
                WHERE p.session=? AND r.request_id=? AND r.status='running' AND m.session=p.session AND m.usable''',
                (session,request_id)).fetchone()
        else:
            row=self.db.execute('''SELECT p.*,m.text FROM pending_changes p JOIN messages m ON m.id=p.source_id
            LEFT JOIN turn_requests r ON r.answer_message_id=p.answer_id
            WHERE p.session=? AND m.session=p.session AND m.usable AND
              NOT EXISTS(SELECT 1 FROM messages u WHERE u.session=p.session AND u.role='user'
                  AND u.id>coalesce(r.user_message_id,p.answer_id))''',(session,)).fetchone()
        if row is not None:
            return dict(row,choices=json.loads(row['choices']))

    def commit(self, session, text, operations, *, independent_tasks=False, confirmation=None, source_message=None,
               expected_revision=None, request_id=None, planning_revision=None,write_job=None):
        with self.lock:
            if not isinstance(operations,list) or len(operations)>1000:
                raise ValueError('操作列表无效。')
            task_ops = [op for op in operations if isinstance(op,dict) and str(op.get('action')).startswith('TASK_')]
            if not independent_tasks and any(op['action']=='TASK_ASK' for op in task_ops):
                task_ops = [op for op in task_ops if op['action']=='TASK_ASK']
            memory_ops = [op for op in operations if not (isinstance(op,dict) and str(op.get('action')).startswith('TASK_'))]
            receipts = []
            with self.db:
                self.db.execute('BEGIN IMMEDIATE')
                recovered_add=False
                if write_job:
                    job=self.db.execute('SELECT * FROM memory_write_jobs WHERE job_key=?',(write_job,)).fetchone()
                    if not job or self.session_deleted(session) or job['source_id']!=source_message or job['session']!=session:
                        raise ValueError('写入任务已失效')
                    if job['state']=='done':
                        receipt=json.loads(job['receipt'])
                        return receipt['actions'],receipt['mutated']
                    if job['state']!='pending' or self.epoch()!=job['epoch']:
                        raise ValueError('操作需要重新核对')
                    payload=json.loads(job['payload'])
                    if 'guard_revision' in payload and self.revision()!=payload['guard_revision']:
                        raise ValueError('前置查询依据已变化，需要重新核验')
                    recovered_add=(payload.get('recovered_add') is True and len(operations)==1
                                   and operations[0].get('action')=='ADD' and not task_ops)
                    if payload['operations']!=operations or (not recovered_add and payload['checks']!=write_jobs.stamps(self.db,operations)):
                        raise ValueError('操作目标已变更，请重新确认')
                self.guard_request(request_id,inside_transaction=True)
                if expected_revision is not None and self.revision()!=expected_revision:
                    raise ValueError('条件核验后记忆已更新')
                operations = self.validate(memory_ops, confirmation['text'] if confirmation else text,bind_relations=True,
                                           allow_replace=not write_job or recovered_add)
                if write_job and any(write_jobs.conflicts(left,right)
                                     for i,left in enumerate(operations) for right in operations[i+1:]):
                    raise ValueError('规范化后出现互不兼容的写入，需要确认')
                mutating = any(o['action'] in ('UPDATE','DELETE','FORGET_SOURCE','CLEAR_CONTEXT') for o in operations)
                keep_display=mutating and all(o['action'] not in ('DELETE','FORGET_SOURCE','CLEAR_CONTEXT') for o in operations)
                if keep_display and not recovered_add:
                    chat_archive.preserve(self.db)
                if (planning_revision is not None and planning_revision!=self.revision()
                        and (mutating or any(o['action'] in ('PLAN_STATUS','LINK') for o in operations))):
                    raise ValueError('核对后维护目标已变更，请重新确认。')
                if source_message is not None:
                    row=self.db.execute("SELECT text FROM messages WHERE id=? AND session=? AND role='user'",
                                        (source_message,session)).fetchone()
                    if (not row or (request_id is None and row[0]!=text) or (request_id is not None and
                            (text not in row[0] or self.request_info(request_id)['user_message_id']!=source_message))):
                        raise ValueError('依赖操作未绑定本轮原句')
                if recovered_add and operations[0]['action']=='UPDATE':
                    # Re-evaluate the slot in this transaction, then compare after the reply.
                    target=operations[0]['target_id']
                    proposal=dict(memory_ops[0],action='UPDATE',target_id=target,matches=[target])
                    comparison=dict(operations=[proposal],checks=write_jobs.stamps(self.db,[proposal]))
                    if payload.get('idle_memory'):comparison['idle_memory']=True
                    self.db.execute("UPDATE memory_write_jobs SET state='compare',payload=?,due=0 WHERE job_key=?",
                                    (write_jobs.wire(comparison),write_job))
                    return [dict(action='REVIEW_QUEUED',intent_id=proposal.get('intent_id'))],False
                if confirmation:
                    current=self.pending_changes(session,request_id)
                    if current!=confirmation or len(operations)!=1:
                        raise ValueError('待确认事项已发生变化，请重新核对。')
                    target=operations[0]['target_id']
                    choice=next(c for c in current['choices'] if c['op']['target_id']==target)
                    status=self.db.execute('SELECT message_id FROM current_plan_status WHERE memory_id=?',(choice['logical'],)).fetchone()
                    if (not self.db.execute('SELECT 1 FROM memories m JOIN readable_revisions a ON a.id=m.id WHERE m.active AND m.id=?',(target,)).fetchone()
                            or (status[0] if status else None)!=choice['status_stamp']):
                        raise ValueError('这项记录已经变更，请重新核对。')
                if request_id:
                    self.db.execute('''DELETE FROM pending_changes WHERE session=? AND answer_id=(
                        SELECT confirmation_answer_id FROM turn_requests WHERE request_id=?)''',(session,request_id))
                elif not write_job:
                    self.db.execute('DELETE FROM pending_changes WHERE session=?',(session,))
                for task in task_ops:
                    try:
                        task_receipt=apply_task(self.db,session,task)
                        if task.get('intent_id'):task_receipt['intent_id']=task['intent_id']
                        receipts.append(task_receipt)
                    except ValueError as exc:
                        if not independent_tasks:
                            raise
                        receipts.append(dict(action='TASK_FAILED',message=f'提醒未完成：{exc}'))
                for op in operations:
                    if op['action'] in ('UPDATE','DELETE'):
                        ids = self._revoke([op['target_id']], reason='superseded' if op['action']=='UPDATE' else 'forgotten')
                        receipts.append({'action':op['action'], 'target_id':op['target_id'], 'revoked_ids':ids})
                    elif op['action'] == 'FORGET_SOURCE':
                        ids = self._revoke(message_ids=[op['message_id']],source_quote=op['quote'])
                        receipts.append({'action':'FORGET_SOURCE','message_id':op['message_id'],'revoked_ids':ids})
                    elif op['action'] == 'CLEAR_CONTEXT':
                        # 没有独立来源目标也可以清除近期历史；这不是删除全部记忆。
                        self.db.execute("UPDATE messages SET usable=0")
                        receipts.append({'action':'CLEAR_CONTEXT','status':'done'})
                source=source_message
                if source is None:
                    source=self.db.execute("INSERT INTO messages(session,role,text,created_at,usable) VALUES(?,?,?,?,?)",
                        (session,'user',text,now(),int(not mutating))).lastrowid
                elif mutating:
                    self.db.execute('UPDATE messages SET usable=0 WHERE id=?',(source,))
                if keep_display:
                    self.db.execute('INSERT OR IGNORE INTO displayed_history VALUES(?)',(source,))
                if confirmation:
                    source=confirmation['source_id']
                writes = False
                for op in operations:
                    if op['action']=='LINK':
                        _, added = provenance.link(self.db, op['target_id'], source, op['quote'])
                        writes |= added
                        resident.register(self.db,op['target_id'],source,op['quote'],raw=text)
                        receipts.append(dict(action='DEDUP',id=op['target_id']) |
                                        ({'intent_id':op['intent_id']} if op.get('intent_id') else {}))
                    if op['action']!='PLAN_STATUS':
                        continue
                    target = op['target_id']
                    logical = reps.version_info(self.db,target)['memory_id']
                    ref, _ = provenance.link(self.db, target, source, op['quote'])
                    existing=self.db.execute('SELECT status FROM plan_status_entries WHERE memory_id=? AND message_id=?',
                                             (logical,source)).fetchone()
                    if existing and existing[0]!=op['status']:
                        raise ValueError('同一来源给出了冲突的计划状态')
                    self.db.execute('INSERT OR IGNORE INTO plan_status_entries VALUES(?,?,?,?)',(logical,source,op['status'],ref))
                    if op['status']=='cancelled':
                        self.db.execute("UPDATE tasks SET status='cancelled' WHERE status='pending' AND id IN (SELECT task_id FROM reminder_plans WHERE memory_id=?)",(logical,))
                    receipts.append(dict(action='PLAN_STATUS',id=target,status=op['status']))
                    writes = True
                for op in operations:
                    if op['action'] not in ('ADD','UPDATE'):
                        continue
                    fingerprint = self._fingerprint(op)
                    duplicate = self._match_add(op, fingerprint, text)[0] if op['action']=='ADD' else None
                    if duplicate is not None:
                        mid = duplicate
                        action = 'DEDUP'
                    else:
                        mid = self.db.execute("""INSERT INTO memories
                            (kind,text,slot,state,event_start,event_end,expires_at,created_at,supersedes,content_hash)
                            VALUES(?,?,?,?,?,?,?,?,?,?)""", (op['kind'],op['text'],op['slot'],op['state'],op['event_start'],op['event_end'],op['expires_at'],now(),op.get('target_id'),fingerprint)).lastrowid
                        writes = True
                        action = 'ADD' if op['action']=='ADD' else 'REPLACEMENT'
                    spans=op.get('style_sources') or op.get('_update_sources')
                    for source_quote in spans or [op['quote']]:
                        _,added=provenance.link(self.db,mid,source,source_quote)
                        writes |= added
                    installed=reps.persist(self.db,mid,source,text,op['quote'],op,source_quotes=spans,
                                           supplement=action=='DEDUP')
                    if write_job and op.get('facts') and action!='DEDUP' and not installed:
                        raise ValueError('写入事实无法与当前原文绑定')
                    if spans and not installed:
                        raise ValueError('合并修正未能完整保存其事实来源。')
                    if installed:
                        writes=True
                    resident.register(self.db,mid,source,op['quote'],proposed=op.get('resident'),raw=text,submitted=op.get('facts'))
                    if op['kind']=='episode':
                        self.db.execute('INSERT OR REPLACE INTO memory_times VALUES(?,?,?)',(mid,op['time_kind'],op['certainty']))
                    if op.get('style'):
                        self.db.execute('INSERT OR REPLACE INTO styles VALUES(?,?)',(mid,op['style']))
                    from . import derive_queue
                    derive_queue.enqueue(self.db, mid)
                    receipt=dict(action=action,id=mid,kind=op['kind'])
                    if op.get('intent_id'):
                        receipt['intent_id']=op['intent_id']
                        # A memory can contain several validated assertion items. Only
                        # acknowledge contributions whose facts exist in this revision.
                        facts=op.get('facts') or []
                        if any(f.get('basis_id')!=op['intent_id'] for f in facts if isinstance(f,dict)):
                            stored={reps.fact_key(f) for f in reps.representation(self.db,mid,quotes=False)['facts']}
                            basis={}
                            for f in facts:
                                if (isinstance(f,dict) and f.get('verified') is True and f.get('basis_id')
                                        and isinstance(f.get('quote'),str) and f['quote'] and any(f['quote'] in span for span in spans or [op['quote']])):
                                    basis.setdefault(f['basis_id'],set()).add(reps.fact_key(f))
                            receipt['covered_intents']=[k for k,values in basis.items() if values<=stored]
                            if spans and set(receipt['covered_intents'])!=set(basis):
                                raise ValueError('合并修正未能完整保存其事实。')
                    receipts.append(receipt)
                if writes or mutating:
                    self.bump(privacy=mutating,keep_display=keep_display,
                              clear_display=any(o['action']=='CLEAR_CONTEXT' for o in operations))
                    if keep_display:
                        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='idle_memory_jobs'").fetchone():
                            self.db.execute("""UPDATE idle_memory_jobs SET epoch=?,state='pending',lease=NULL,due=0
                                WHERE epoch=? AND state IN ('running','pending') AND context_end IN
                                (SELECT id FROM messages WHERE usable)""",(self.epoch(),self.epoch()-1))
                        self.db.execute("""UPDATE memory_write_jobs SET epoch=? WHERE epoch=? AND
                            (source_id IN (SELECT id FROM messages WHERE usable) OR source_id=?)""",
                            (self.epoch(),self.epoch()-1,source_message))
                if any(o['action']=='PLAN_STATUS' for o in operations):
                    self.db.execute("UPDATE meta SET value=value+1 WHERE key='read_generation'")
                if request_id:
                    self.db.execute("""UPDATE turn_requests SET epoch=?,generation=?,publish_user=min(publish_user,?)
                        WHERE request_id=?""",(self.epoch(),self.read_generation(),int(not mutating),request_id))
                    if writes and not mutating:
                        self.db.execute('''UPDATE messages SET usable=1 WHERE id=? AND EXISTS(
                            SELECT 1 FROM turn_requests WHERE request_id=? AND publish_user=1)''',(source_message,request_id))
                if write_job:
                    self.db.execute("""UPDATE memory_write_jobs SET state='done',payload=NULL,receipt=?,error=''
                        WHERE job_key=?""",(write_jobs.wire(dict(actions=receipts,mutated=mutating)),write_job))
                if getattr(self,'_context_events',False):
                    from .context_cache import append_tools
                    append_tools(self.db,request_id or (job['request_id'] if write_job else None),self.epoch(),receipts)
                return receipts, mutating

    def add_answer(self, session, text, written=(), cited=(), user_message=None, recall=None, details=None, asked=None, retrieval=None, choices=(), choice_source=None,
                   *, request_id=None,metrics=None,trace=None,trace_epoch=None,context_tool_receipts=None,defer_memory=False):
        if context_tool_receipts:
            from .context_cache import install
            install(self)
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self.guard_request(request_id,inside_transaction=True)
            if request_id:
                req=self.request_info(request_id)
                if (req['session'],req['user_message_id'])!=(session,user_message):
                    raise ValueError('回复与提交的消息不匹配。')
                # Immediate program receipts may finish before the preview transport returns.
                self.db.execute("""UPDATE turn_experience SET sealed=1,preview=coalesce(preview,?),
                    question=coalesce(question,?) WHERE request_id=? AND sealed=0""",
                    (PREVIEW_FALLBACK,QUESTION_FALLBACK,request_id))
                if req['publish_user']:
                    self.db.execute('UPDATE messages SET usable=1 WHERE id=?',(user_message,))
            if context_tool_receipts:
                from .context_cache import append_tools
                append_tools(self.db,request_id,self.epoch(),context_tool_receipts,deduplicate=True)
            answer_id=self.db.execute("INSERT INTO messages(session,role,text,created_at) VALUES(?,?,?,?)", (session,'assistant',text,now())).lastrowid
            if request_id:
                self.db.execute("UPDATE turn_requests SET answer_message_id=?,status='completed',phase='ready' WHERE request_id=?",(answer_id,request_id))
                if retrieval and retrieval.get('confirmed'):
                    transcript.confirmed(self.db,request_id,answer_id)
                if retrieval:
                    refs={key:retrieval[key] for key in ('sent','confirmed','citation_map') if key in retrieval}
                    refs['dependencies']=list(dict.fromkeys([*written,*cited]))
                    self.db.execute('INSERT OR REPLACE INTO archived_references VALUES(?,?)',(answer_id,json.dumps(refs)))
            if choices and not self.db.execute("""SELECT 1 FROM messages WHERE session=? AND role='user' AND id>? LIMIT 1""",(session,user_message)).fetchone():
                self.db.execute('INSERT OR REPLACE INTO pending_changes VALUES(?,?,?,?)',
                    (session,answer_id,choice_source or user_message,json.dumps(choices,ensure_ascii=False)))
            if asked:
                self.db.execute("INSERT OR REPLACE INTO meta VALUES('last_review_question',?)",(int(datetime.now(timezone.utc).timestamp()),))
                self.db.execute('INSERT OR REPLACE INTO review_questions VALUES(?,?)',(asked,now()))
            for mid in (answer_id,user_message):
                if mid:
                    if retrieval is not None:
                        self.db.execute('INSERT OR REPLACE INTO logs.bubble_retrieval VALUES(?,?)',(mid,json.dumps(retrieval,ensure_ascii=False)))
                    if details:
                        self.db.execute('INSERT OR REPLACE INTO logs.intent_details VALUES(?,?)',(mid,json.dumps(details,ensure_ascii=False)))
                    if recall:
                        self.db.execute('INSERT OR REPLACE INTO logs.recall_summaries VALUES(?,?)',(mid,recall))
                    self.db.execute('INSERT OR REPLACE INTO bubble_details VALUES(?,?,?)',(mid,json.dumps(written),json.dumps(cited)))
            if defer_memory:
                from .async_memory import enqueue
                enqueue(self,request_id)
            if metrics is not None:
                self._write_metrics(session,metrics,trace if trace_epoch is None or trace_epoch==self.epoch() else None)
        self._notify()
        return answer_id

    def forget(self, memory_id):
        return self.commit('界面操作', '通过界面要求遗忘该记忆。', [{'action':'DELETE','target_id':memory_id}])

    def _write_metrics(self, session, metrics, trace):
        logged=self.db.execute("INSERT INTO logs.turns(session,created_at,metrics) VALUES(?,?,?)", (session,now(),json.dumps(metrics)))
        if trace is not None:
            self.db.execute('INSERT INTO logs.turn_context VALUES(?,?)',(logged.lastrowid,json.dumps(trace,ensure_ascii=False)))

    def log_metrics(self, session, metrics, trace=None, *, trace_epoch=None):
        with self.lock,self.db:
            self.db.execute('BEGIN IMMEDIATE')
            self._write_metrics(session,metrics,trace if trace_epoch is None or trace_epoch==self.epoch() else None)


def re_relative(text):
    return any(word in text for word in ('下个月','下下个月','明天','后天','下周','明年'))

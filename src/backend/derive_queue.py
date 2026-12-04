"""Durable, version-scoped enrichment for the idle time between conversations."""
import hashlib
import json
import logging
import threading
import time
import uuid

from . import representations
from .validation import strings, validate_facts


# One row per physical revision. Neither raw text nor derived content is copied into jobs.
def install(db):
    db.execute("""CREATE TABLE IF NOT EXISTS derivation_jobs(
        revision_id INTEGER PRIMARY KEY REFERENCES memories(id), state TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0, available_at REAL NOT NULL DEFAULT 0,
        owner TEXT, input_hash TEXT, error_type TEXT)""")
    db.execute('CREATE INDEX IF NOT EXISTS derivation_due ON derivation_jobs(state,available_at)')


def enqueue(db, revision):
    """Called inside the same transaction that writes this revision and its sources."""
    return db.execute("""INSERT OR IGNORE INTO derivation_jobs(revision_id,state)
        SELECT m.id,'pending' FROM memories m LEFT JOIN representations r ON r.revision_id=m.id
        WHERE m.id=? AND m.active AND (r.status IS NULL OR r.status!='ready'
            OR json_array_length(r.terms)=0)""", (revision,)).rowcount


def retry(db, revision):
    """Explicitly reopen one failed revision without touching another job's lease."""
    return db.execute("""UPDATE derivation_jobs SET state='pending', attempts=0,
        available_at=0,error_type=NULL WHERE revision_id=? AND state='failed'
        AND EXISTS(SELECT 1 FROM memories WHERE id=? AND active)""", (revision,revision)).rowcount


def _snapshot(db, revision):
    row=db.execute("""SELECT text,content_hash FROM memories WHERE id=? AND active
        AND (expires_at IS NULL OR julianday(expires_at)>julianday('now'))""",(revision,)).fetchone()
    if row is None:
        return None
    # The earliest canonical source grounds this version. Rephrased repetitions can be
    # attributed to it but cannot silently replace its extraction input.
    source=db.execute("""SELECT message_id,quote FROM sources WHERE memory_id=?
        ORDER BY message_id,length(quote) DESC,quote LIMIT 1""",(revision,)).fetchone()
    if source is None:
        return None
    rep=representations.representation(db,revision,quotes=False)
    if rep['status']=='ready' and rep['search_terms']:
        return None
    core=[{k:v for k,v in fact.items() if k not in ('offset','message_id','quote','relation_id','original_relation')}
          for fact in rep['facts']]
    payload=dict(id=revision,summary=row['text'],quote=source['quote'],known_facts=core)
    signature=json.dumps([row['content_hash'],source['message_id'],payload],sort_keys=True,
                         ensure_ascii=False,separators=(',',':'))
    digest=hashlib.sha256(signature.encode('utf-8')).hexdigest()
    return payload, source['message_id'], digest


class DerivationWorker:
    """Drain small batches off the foreground path, with persisted ownership and backoff."""

    BATCH=6
    IDLE_SECONDS=15
    LEASE_SECONDS=900
    MAX_ATTEMPTS=3

    def __init__(self, store, client, *, owns_store=False):
        self.store=store
        self.client=client
        self._owns_store=owns_store
        self._timer=None
        self._working=False
        self._closed=False
        self._idle_until=0.
        self._foreground_priority=str(getattr(client,'settings',{}).get('WOT_ASYNC_MEMORY','0'))=='1'

    def close(self):
        with self.store.lock:
            if self._closed:return
            self._closed=True
            if self._timer is not None:
                self._timer.cancel()
                self._timer=None
            if self._owns_store:self.store.db.close()

    def wake(self):
        """Debounce after a foreground turn; startup also resumes unfinished jobs."""
        with self.store.lock:
            if self._closed:
                return
            self._idle_until=time.time()+self.IDLE_SECONDS
            self._schedule()

    def _schedule(self):
        if self._working or self._closed:
            return
        if self._timer is not None:
            self._timer.cancel()
            self._timer=None
        due=self.store.db.execute("""SELECT min(available_at) FROM derivation_jobs
            WHERE state IN ('pending','running')""").fetchone()[0]
        if due is None:
            return
        delay=max(0,max(self._idle_until,due)-time.time())
        def fire():
            with self.store.lock:
                if self._closed or self._timer is not timer:
                    return
                self._timer=None
                self._working=True
            try:
                self.run_once()
            except Exception:
                logging.getLogger(__name__).exception('后台记忆提取遇到数据库或调度错误')
                with self.store.lock:
                    self._idle_until=max(self._idle_until,time.time()+60)
            finally:
                with self.store.lock:
                    self._working=False
                    self._schedule()
        timer=threading.Timer(delay,fire)
        timer.daemon=True
        self._timer=timer
        timer.start()

    def _claim(self, now, owner):
        db=self.store.db
        with self.store.lock:
            if self._closed:
                return []
            if self._foreground_priority:
                from .async_memory import busy
                if busy(db,0):
                    self._idle_until=now+self.IDLE_SECONDS
                    return []
            with db:
                db.execute('BEGIN IMMEDIATE')
                db.execute("""UPDATE derivation_jobs SET state='failed',owner=NULL,error_type='LeaseExpired'
                    WHERE state='running' AND available_at<=? AND attempts>=?""",(now,self.MAX_ATTEMPTS))
                jobs=db.execute("""SELECT revision_id,attempts FROM derivation_jobs
                    WHERE state IN ('pending','running') AND available_at<=?
                    ORDER BY available_at,revision_id LIMIT ?""",(now,self.BATCH)).fetchall()
                batch=[]
                for mid,attempts in jobs:
                    # Retry a failed/abandoned item separately so one malformed model
                    # result cannot repeatedly block its otherwise healthy siblings.
                    if attempts and batch:
                        break
                    item=_snapshot(db,mid)
                    if item is None:
                        db.execute('DELETE FROM derivation_jobs WHERE revision_id=?',(mid,))
                        continue
                    db.execute("""UPDATE derivation_jobs SET state='running',attempts=attempts+1,
                        owner=?,input_hash=?,available_at=?,error_type=NULL WHERE revision_id=?""",
                        (owner,item[2],now+self.LEASE_SECONDS,mid))
                    batch.append(item)
                    if attempts:
                        break
                return batch

    def run_once(self):
        """Fetch remotely without holding either the store lock or a database transaction."""
        owner=uuid.uuid4().hex
        claimed=self._claim(time.time(),owner)
        if not claimed:
            return 0
        try:
            derived=self.client.derive([item[0] for item in claimed])
            by_id={r['id']:r for r in derived}
            if len(by_id)!=len(derived) or set(by_id)!={p['id'] for p,_,_ in claimed}:
                raise ValueError('后台提取结果与领取的版本不匹配')
        except Exception as exc:
            with self.store.lock:
                if not self._closed:
                    with self.store.db:
                        self.store.db.execute("""UPDATE derivation_jobs SET owner=NULL,
                            state=CASE WHEN attempts>=? THEN 'failed' ELSE 'pending' END,
                            available_at=?+60*attempts*attempts,error_type=? WHERE owner=?""",
                            (self.MAX_ATTEMPTS,time.time(),type(exc).__name__,owner))
            return 0

        db=self.store.db
        changed=0
        for payload,message,digest in claimed:
            with self.store.lock:
                if self._closed:return changed
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    if self._foreground_priority:
                        from .async_memory import busy
                        if busy(db,0):
                            db.execute("""UPDATE derivation_jobs SET owner=NULL,state='pending',attempts=max(0,attempts-1),
                                available_at=? WHERE owner=?""",(time.time()+self.IDLE_SECONDS,owner))
                            return changed
                    mid=payload['id']
                    owned=db.execute('SELECT 1 FROM derivation_jobs WHERE revision_id=? AND owner=?',
                                     (mid,owner)).fetchone()
                    if not owned:
                        continue
                    current=_snapshot(db,mid)
                    if current is None:
                        db.execute('DELETE FROM derivation_jobs WHERE revision_id=?',(mid,))
                        continue
                    if current[2]!=digest:
                        db.execute("""UPDATE derivation_jobs SET state='pending',attempts=0,owner=NULL,
                            available_at=0,input_hash=NULL WHERE revision_id=?""",(mid,))
                        continue
                    row=by_id[mid]
                    try:
                        if not strings(row.get('search_terms')):
                            raise ValueError('后台检索词格式无效')
                        validate_facts(row.get('facts'),payload['quote'])
                    except (ValueError,TypeError,KeyError) as exc:
                        db.execute("""UPDATE derivation_jobs SET owner=NULL,
                            state=CASE WHEN attempts>=? THEN 'failed' ELSE 'pending' END,
                            available_at=?+60*attempts*attempts,error_type=? WHERE revision_id=? AND owner=?""",
                            (self.MAX_ATTEMPTS,time.time(),type(exc).__name__,mid,owner))
                        continue
                    if representations.persist(db,mid,message,payload['quote'],payload['quote'],row,supplement=True):
                        changed+=1
                        self.store.bump()
                    db.execute("""UPDATE derivation_jobs SET state='done',owner=NULL,available_at=0
                        WHERE revision_id=?""",(mid,))
        return changed

"""Application service used by the Streamlit frontend."""
import hashlib
import json
import os
from pathlib import Path

from . import models, representations, store as storage
from .engine import Engine
from .scheduler import start_worker
from .secretary import describe, profile, tasks

RUNTIME = Path(__file__).resolve().parents[2] / 'runtime'


def configuration():
    settings = models.config()
    relevant = {k: v for k, v in settings.items() if k.startswith(('MANAGER_', 'ANSWER_')) or k == 'BGE_MODEL'}
    fingerprint = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()
    required = ('MANAGER_BASE_URL', 'MANAGER_MODEL', 'ANSWER_BASE_URL', 'ANSWER_MODEL')
    missing = [key for key in required if not settings.get(key, '').strip()]
    return fingerprint, os.getenv('MEMORY_V3_RUNTIME', str(RUNTIME)), missing


class SecretaryService:
    def __init__(self, runtime):
        root = Path(runtime)
        self._store = storage.Store(root / 'data' / 'live.sqlite3', root / 'logs' / 'turns.sqlite3')
        settings = models.config()
        self._engine = Engine(self._store, models.Client(settings), settings.get('BGE_MODEL', 'BAAI/bge-small-zh-v1.5'))
        self._worker = None
        self._store.schedule_review()

    def epoch(self):
        with self._store.lock:
            self._store.expire()
            return self._store.epoch()

    def sessions(self):
        with self._store.lock:
            return self._store.sessions()

    def turn(self, *args, **kwargs):
        try:
            return self._engine.turn(*args, **kwargs)
        finally:
            self._store.schedule_review()
            self.pending_tasks()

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
            return representations.source(db, revision), representations.version_info(db, revision)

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
            return [dict(row, agenda_status=statuses.get(representations.version_info(self._store.db,row['id'])['memory_id']),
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

    def history(self, session):
        with self._store.lock:
            self._store.expire()
            history = self._store.history(session, 40)
            for message in history:
                message['session'] = session
                summary = self._store.db.execute('SELECT summary FROM logs.recall_summaries WHERE message_id=?', (message['id'],)).fetchone()
                if summary:
                    message['recall'] = summary[0]
                details = self._store.db.execute('SELECT details FROM logs.intent_details WHERE message_id=?',(message['id'],)).fetchone()
                if details:
                    message['intents'] = json.loads(details[0])
                record = representations.bubble_record(self._store.db, message)
                if record is not None:
                    message['details'] = {key: self._summaries(ids) for key, ids in record.items()}
            return history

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

"""只读事实图的规则投影。产物只进入审阅队列，永不写入记忆。"""
import json
from datetime import datetime, timedelta, timezone


SCHEMA = """
CREATE TABLE IF NOT EXISTS graph_review(person TEXT PRIMARY KEY, support TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS review_questions(person TEXT PRIMARY KEY, asked_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS plan_status(memory_id INTEGER REFERENCES memories(id), message_id INTEGER REFERENCES messages(id),
    status TEXT NOT NULL, quote TEXT NOT NULL, PRIMARY KEY(memory_id,message_id));
CREATE VIEW IF NOT EXISTS current_plan_status AS
SELECT s.* FROM plan_status s WHERE s.message_id=(SELECT max(x.message_id) FROM plan_status x
  WHERE x.memory_id=s.memory_id);
CREATE TABLE IF NOT EXISTS reminder_plans(task_id INTEGER PRIMARY KEY REFERENCES tasks(id),memory_id INTEGER REFERENCES memories(id));
CREATE TABLE IF NOT EXISTS logs.intent_details(message_id INTEGER PRIMARY KEY, details TEXT NOT NULL);
"""


def refresh(store):
    """Join participants on the same observed episode, aggregate distinct dated occurrences."""
    with store.lock:
        store.expire()
        with store.db:
            store.db.execute('BEGIN IMMEDIATE')
            revision = store.revision()
            done = store.db.execute("SELECT value FROM meta WHERE key='graph_revision'").fetchone()
            if done and done[0] == revision:
                return
            edges = store.db.execute("""
                WITH explicit AS (
                    SELECT f.*, m.event_start FROM memory_facts f JOIN memories m ON m.id=f.revision_id
                    JOIN readable_revisions a ON a.id=m.id
                    WHERE m.active=1 AND NOT coalesce(json_extract(qualifiers,'$.negated'),0)
                      AND coalesce(json_extract(qualifiers,'$.certainty'),'confirmed')='confirmed'
                      AND NOT coalesce(length(json_extract(qualifiers,'$.condition')),0)
                      AND NOT coalesce(length(json_extract(qualifiers,'$.scope')),0)
                ), participation AS (
                    SELECT f.* FROM explicit f JOIN memories m ON m.id=f.revision_id
                    WHERE m.kind='episode' AND m.state='fact' AND f.relation='participant'
                      AND m.event_start=m.event_end
                )
                SELECT peer.object,peer.event_start,min(peer.revision_id)
                FROM participation me JOIN participation peer ON me.revision_id=peer.revision_id
                    AND me.subject=peer.subject
                WHERE me.object='用户' AND peer.object!='用户'
                  AND NOT EXISTS (SELECT 1 FROM explicit r WHERE r.relation='relationship'
                    AND ((r.subject='用户' AND r.object=peer.object) OR (r.subject=peer.object AND r.object='用户')
                         OR r.subject=peer.object))
                GROUP BY peer.object,peer.event_start ORDER BY peer.object,peer.event_start
            """)
            support = {}
            for person, day, revision_id in edges:
                support.setdefault(person, []).append([day, revision_id])
            store.db.execute('DELETE FROM graph_review')
            store.db.executemany('INSERT INTO graph_review VALUES(?,?)', (
                (person,json.dumps(proofs)) for person,proofs in support.items() if len(proofs)>=3))
            store.db.execute("INSERT OR REPLACE INTO meta VALUES('graph_revision',?)",(revision,))


def next_topic(store, items, text, now=None):
    now = now or datetime.now(timezone.utc)
    db = store.db
    last = db.execute("SELECT value FROM meta WHERE key='last_review_question'").fetchone()
    if last and now.timestamp()-last[0]<86400:
        return None
    if db.execute('SELECT 1 FROM review_questions WHERE asked_at>? LIMIT 1',
                  ((now-timedelta(days=1)).isoformat(),)).fetchone():
        return None
    for item in items:
        person = item.get('relationship_context')
        if item['kind']!='query' or not isinstance(person,str) or not person or person not in text:
            continue
        row = db.execute("""SELECT support FROM graph_review WHERE person=?
            AND NOT EXISTS (SELECT 1 FROM review_questions WHERE person=? AND asked_at>?)""",
            (person,person,(now-timedelta(days=30)).isoformat())).fetchone()
        if row:
            return person
    return None

"""Display-only history. These rows never grant access to model context or evidence."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS displayed_history(id INTEGER PRIMARY KEY REFERENCES messages);
CREATE TABLE IF NOT EXISTS archived_previews(request_id TEXT PRIMARY KEY REFERENCES turn_requests,
    preview TEXT, question TEXT, confirmed INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS archived_references(message_id INTEGER PRIMARY KEY REFERENCES messages, detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS deleted_sessions(session TEXT PRIMARY KEY);
CREATE VIEW IF NOT EXISTS chat_messages AS SELECT m.* FROM messages m
    WHERE (m.usable OR EXISTS(SELECT 1 FROM displayed_history h WHERE h.id=m.id))
    AND NOT EXISTS(SELECT 1 FROM deleted_sessions d WHERE d.session=m.session);
"""


def recover(db):
    """Only cross consecutive privacy epochs explained by a completed update-only receipt."""
    with db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute("SELECT 1 FROM meta WHERE key='chat_archive_migrated'").fetchone():
            return
        epoch=db.execute("SELECT value FROM meta WHERE key='privacy_epoch'").fetchone()[0]
        floor=epoch
        while floor>0:
            proof=db.execute("""SELECT r.user_message_id,r.answer_message_id,old.id FROM turn_requests r
                JOIN messages a ON a.id=r.answer_message_id JOIN bubble_details d ON d.message_id=a.id
                JOIN memories replacement ON replacement.id=json_extract(d.written,'$[0]')
                JOIN memories old ON old.id=replacement.supersedes AND old.reason='superseded'
                JOIN readable_revisions allowed ON allowed.id=replacement.id
                WHERE r.epoch=? AND r.status='completed' AND r.publish_user=0 AND a.text='已更新。'
                AND json_array_length(d.written)=1""",(floor,)).fetchall()
            if len(proof)!=1:
                break
            user,answer,old=proof[0]
            db.executemany('INSERT OR IGNORE INTO displayed_history VALUES(?)',[(user,),(answer,)])
            db.execute("""INSERT OR IGNORE INTO displayed_history SELECT m.id FROM messages m
                JOIN source_ranges s ON s.message_id=m.id WHERE s.memory_id=? AND s.quote=m.text""",(old,))
            floor-=1
        if floor<epoch:
            db.execute("""INSERT OR IGNORE INTO displayed_history SELECT r.answer_message_id
                FROM turn_requests r WHERE r.status='completed' AND r.publish_user AND r.epoch>=?
                AND r.answer_message_id IS NOT NULL""",(floor,))
        db.execute("INSERT INTO meta VALUES('chat_archive_migrated',1)")


def preserve(db):
    db.execute('INSERT OR IGNORE INTO displayed_history SELECT id FROM messages WHERE usable')
    db.execute("""INSERT OR IGNORE INTO archived_references SELECT m.id,
        json_object('sent',json_extract(b.detail,'$.sent'),'confirmed',coalesce(json_extract(b.detail,'$.confirmed'),json('[]')),
                    'citation_map',json_extract(b.detail,'$.citation_map'))
        FROM logs.bubble_retrieval b JOIN messages m ON b.message_id=m.id
        WHERE m.role='assistant' AND m.usable""")

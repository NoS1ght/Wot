"""Character ranges into immutable messages; original wording is reconstructed on read."""
import json


TABLES = (
    """CREATE TABLE IF NOT EXISTS quote_refs(
        id INTEGER PRIMARY KEY, message_id INTEGER NOT NULL REFERENCES messages(id),
        starts TEXT NOT NULL, char_length INTEGER NOT NULL CHECK(char_length>0),
        first_byte INTEGER NOT NULL, byte_length INTEGER NOT NULL CHECK(byte_length>0),
        UNIQUE(message_id,starts,char_length))""",
    """CREATE TABLE IF NOT EXISTS source_links(
        id INTEGER PRIMARY KEY, memory_id INTEGER NOT NULL REFERENCES memories(id),
        ref_id INTEGER NOT NULL REFERENCES quote_refs(id), UNIQUE(memory_id,ref_id))""",
    'CREATE INDEX IF NOT EXISTS source_links_ref ON source_links(ref_id)',
    """CREATE TABLE IF NOT EXISTS fact_entries(
        revision_id INTEGER NOT NULL REFERENCES memories(id), subject TEXT NOT NULL,
        relation TEXT NOT NULL, object TEXT NOT NULL, ref_id INTEGER NOT NULL REFERENCES quote_refs(id),
        qualifiers TEXT NOT NULL, origin TEXT NOT NULL CHECK(origin IN ('core','derived')),
        UNIQUE(revision_id,subject,relation,object,ref_id,qualifiers))""",
    'CREATE INDEX IF NOT EXISTS fact_entries_subject ON fact_entries(subject,relation)',
    'CREATE INDEX IF NOT EXISTS fact_entries_object ON fact_entries(relation,object)',
    'CREATE INDEX IF NOT EXISTS fact_entries_ref ON fact_entries(ref_id)',
    """CREATE TABLE IF NOT EXISTS plan_status_entries(
        memory_id INTEGER NOT NULL REFERENCES memories(id), message_id INTEGER NOT NULL REFERENCES messages(id),
        status TEXT NOT NULL, ref_id INTEGER NOT NULL REFERENCES quote_refs(id), PRIMARY KEY(memory_id,message_id))""",
    'CREATE INDEX IF NOT EXISTS plan_status_ref ON plan_status_entries(ref_id)',
)
VIEWS = (
    """CREATE VIEW IF NOT EXISTS quoted_ranges AS
        SELECT q.id,q.message_id,q.starts,q.char_length,
               CASE WHEN json_array_length(q.starts)=1 THEN json_extract(q.starts,'$[0]') END AS offset,
               CAST(substr(CAST(m.text AS BLOB),q.first_byte+1,q.byte_length) AS TEXT) AS quote
        FROM quote_refs q JOIN messages m ON m.id=q.message_id""",
    """CREATE VIEW IF NOT EXISTS source_ranges AS
        SELECT s.id AS source_id,s.memory_id,q.* FROM source_links s JOIN quoted_ranges q ON q.id=s.ref_id""",
    """CREATE VIEW IF NOT EXISTS sources AS SELECT memory_id,message_id,quote FROM source_ranges""",
    """CREATE VIEW IF NOT EXISTS memory_facts AS
        SELECT f.revision_id,f.subject,f.relation,f.object,q.message_id,q.offset,q.quote,f.qualifiers
        FROM fact_entries f JOIN quoted_ranges q ON q.id=f.ref_id""",
    """CREATE VIEW IF NOT EXISTS plan_status AS
        SELECT s.memory_id,s.message_id,s.status,q.quote FROM plan_status_entries s JOIN quoted_ranges q ON q.id=s.ref_id""",
    """CREATE VIEW IF NOT EXISTS current_plan_status AS
        SELECT s.* FROM plan_status s WHERE s.message_id=(SELECT max(x.message_id) FROM plan_status_entries x
            WHERE x.memory_id=s.memory_id)""",
)
IMMUTABLE_SOURCE = """CREATE TRIGGER IF NOT EXISTS prevent_referenced_message_edit
    BEFORE UPDATE OF text ON messages WHEN NEW.text IS NOT OLD.text
    AND EXISTS(SELECT 1 FROM quote_refs WHERE message_id=OLD.id)
    BEGIN SELECT RAISE(ABORT,'referenced message text is immutable'); END"""


def occurrences(text, quote):
    if not isinstance(quote, str) or not quote:
        raise ValueError('来源引文不能为空')
    starts = []
    pos = text.find(quote)
    while pos >= 0:
        starts.append(pos)
        pos = text.find(quote, pos + 1)
    if not starts:
        raise ValueError('来源引文与原始消息不匹配')
    return starts


def reference(db, message, raw, quote, starts):
    starts = sorted(set(starts))
    if not starts or any(pos<0 or raw[pos:pos+len(quote)]!=quote for pos in starts):
        raise ValueError('引文范围与原始消息不匹配')
    positions = json.dumps(starts, separators=(',',':'))
    identity = (message, positions, len(quote))
    # One matching byte range reproduces the wording, including embedded NULs.
    # All matching character ranges remain recorded; ambiguous offsets are exposed as NULL.
    db.execute('INSERT OR IGNORE INTO quote_refs(message_id,starts,char_length,first_byte,byte_length) VALUES(?,?,?,?,?)',
               (*identity, len(raw[:starts[0]].encode('utf-8')), len(quote.encode('utf-8'))))
    return db.execute('SELECT id FROM quote_refs WHERE message_id=? AND starts=? AND char_length=?',identity).fetchone()[0]


def link(db, memory, message, quote):
    row = db.execute('SELECT text FROM messages WHERE id=?', (message,)).fetchone()
    if not row:
        raise ValueError('来源消息不存在')
    ref = reference(db, message, row[0], quote, occurrences(row[0], quote))
    inserted = db.execute('INSERT OR IGNORE INTO source_links(memory_id,ref_id) VALUES(?,?)',(memory,ref))
    return ref, bool(inserted.rowcount)


def bound_starts(quote, source_spans):
    return sorted({start + pos for source, starts in source_spans if quote in source
                   for pos in occurrences(source, quote) for start in starts})


def migrate(db):
    def previous_tables():
        return {r[0] for r in db.execute("""SELECT name FROM sqlite_master WHERE type='table'
            AND name IN ('sources','memory_facts','plan_status')""")}

    if not previous_tables() and db.execute("SELECT 1 FROM sqlite_master WHERE type='view' AND name='sources'").fetchone():
        db.execute(IMMUTABLE_SOURCE)
        return
    with db:
        db.execute('BEGIN IMMEDIATE')
        legacy = previous_tables()
        for sql in TABLES:
            db.execute(sql)
        if 'sources' in legacy:
            for row in db.execute('SELECT memory_id,message_id,quote FROM sources ORDER BY rowid'):
                link(db, *row)
        if 'memory_facts' in legacy:
            for f in db.execute('SELECT * FROM memory_facts ORDER BY rowid'):
                message, quote = f['message_id'], f['quote']
                row = db.execute('SELECT text FROM messages WHERE id=?',(message,)).fetchone()
                if not row:
                    raise ValueError('旧事实缺少来源消息，迁移已回滚')
                raw = row[0]
                areas = db.execute("""SELECT q.starts,q.char_length FROM source_links s
                    JOIN quote_refs q ON q.id=s.ref_id WHERE s.memory_id=? AND q.message_id=?""",
                    (f['revision_id'],message))
                spans = [(raw[a[0]:a[0]+length],a) for starts,length in areas for a in [json.loads(starts)]]
                starts = bound_starts(quote, spans)
                if not starts:
                    raise ValueError('旧事实引文未包含在关联来源片段内，迁移已回滚')
                # Older writes chose the first match via str.index. A separately recorded
                # non-first offset can disambiguate, once its source and text are verified.
                if f['offset'] in starts and f['offset'] != starts[0]:
                    starts = [f['offset']]
                ref = reference(db,message,raw,quote,starts)
                db.execute('INSERT INTO fact_entries(revision_id,subject,relation,object,ref_id,qualifiers,origin) VALUES(?,?,?,?,?,?,?)',
                           (f['revision_id'],f['subject'],f['relation'],f['object'],ref,f['qualifiers'],'core'))
        if 'plan_status' in legacy:
            for mid,msg,status,quote in db.execute('SELECT memory_id,message_id,status,quote FROM plan_status'):
                row = db.execute('SELECT text FROM messages WHERE id=?',(msg,)).fetchone()
                if not row:
                    raise ValueError('旧日程状态缺少来源消息，迁移已回滚')
                ref = reference(db,msg,row[0],quote,occurrences(row[0],quote))
                db.execute('INSERT INTO plan_status_entries VALUES(?,?,?,?)',(mid,msg,status,ref))
        db.execute('DROP VIEW IF EXISTS current_plan_status')
        for table in sorted(legacy):
            db.execute('DROP TABLE '+table)
        for sql in VIEWS:
            db.execute(sql)
        db.execute(IMMUTABLE_SOURCE)

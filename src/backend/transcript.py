"""Ordered display bubbles. Message bodies are referenced, never used as context grants."""
import json
SCHEMA = """
CREATE TABLE IF NOT EXISTS display_bubbles(
    ref TEXT PRIMARY KEY, session TEXT NOT NULL, turn_id INTEGER NOT NULL, position INTEGER NOT NULL,
    created_at TEXT NOT NULL, request_id TEXT, message_id INTEGER REFERENCES messages,
    kind TEXT NOT NULL, confirmed INTEGER REFERENCES messages, quote_ref TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS display_order ON display_bubbles(session,turn_id,position);
CREATE INDEX IF NOT EXISTS display_request_kind ON display_bubbles(request_id,kind);
CREATE INDEX IF NOT EXISTS display_message_id ON display_bubbles(message_id);
CREATE TABLE IF NOT EXISTS display_preview_sources(request_id TEXT PRIMARY KEY,ids TEXT NOT NULL,styles TEXT);
CREATE VIEW IF NOT EXISTS display_preview_text AS
    SELECT p.request_id,coalesce(p.preview,m.text) AS preview,p.question,p.confirmed
    FROM archived_previews p LEFT JOIN display_bubbles b ON b.ref='p:'||p.request_id
    LEFT JOIN messages m ON m.id=b.confirmed;
CREATE VIEW IF NOT EXISTS live_experience AS
    SELECT e.request_id,e.epoch,e.parent_id,e.options,e.sealed,p.preview,p.question
    FROM turn_experience e LEFT JOIN display_preview_text p USING(request_id);
CREATE VIEW IF NOT EXISTS live_clarifications AS
    SELECT c.submission_id,c.request_id,coalesce(b.detail,c.text) AS text,c.followup_id,c.created_at,c.rowid AS ordinal
    FROM turn_clarifications c LEFT JOIN display_bubbles b ON b.ref='c:'||c.submission_id;
CREATE TRIGGER IF NOT EXISTS display_message AFTER INSERT ON messages WHEN new.usable
AND NOT EXISTS(SELECT 1 FROM deleted_sessions WHERE session=new.session) BEGIN
    INSERT INTO display_bubbles(ref,session,turn_id,position,created_at,message_id,kind)
    VALUES('m:'||new.id,new.session,new.id,0,new.created_at,new.id,new.role);
END;
CREATE TRIGGER IF NOT EXISTS display_request AFTER INSERT ON turn_requests BEGIN
    INSERT OR REPLACE INTO display_bubbles(ref,session,turn_id,position,created_at,request_id,message_id,kind)
    SELECT 'm:'||id,session,id,0,created_at,new.request_id,id,'user' FROM messages WHERE id=new.user_message_id;
END;
CREATE TRIGGER IF NOT EXISTS display_quote AFTER INSERT ON turn_quotes BEGIN
    UPDATE display_bubbles SET quote_ref=new.target_ref WHERE request_id=new.request_id AND kind='user';
END;
CREATE TRIGGER IF NOT EXISTS display_preview AFTER UPDATE OF preview ON turn_experience
WHEN length(new.preview)>0 BEGIN
    INSERT OR REPLACE INTO archived_previews VALUES(new.request_id,new.preview,new.question,0);
    INSERT OR IGNORE INTO display_bubbles(ref,session,turn_id,position,created_at,request_id,kind)
    SELECT 'p:'||request_id,session,turn_id,1,created_at,request_id,'preview'
    FROM display_bubbles WHERE request_id=new.request_id AND kind='user';
    UPDATE turn_experience SET preview='',question='' WHERE request_id=new.request_id;
END;
CREATE TRIGGER IF NOT EXISTS display_answer AFTER UPDATE OF answer_message_id ON turn_requests
WHEN new.answer_message_id IS NOT NULL BEGIN
    UPDATE display_bubbles SET request_id=new.request_id,turn_id=new.user_message_id,position=2
    WHERE message_id=new.answer_message_id AND EXISTS(
        SELECT 1 FROM display_bubbles WHERE message_id=new.user_message_id);
END;
CREATE TRIGGER IF NOT EXISTS display_clarification AFTER INSERT ON turn_clarifications
WHEN new.followup_id IS NULL BEGIN
    INSERT OR IGNORE INTO display_bubbles(ref,session,turn_id,position,created_at,request_id,kind,detail)
    SELECT 'c:'||new.submission_id,session,turn_id,3,new.created_at,request_id,'clarification',new.text
    FROM display_bubbles WHERE request_id=new.request_id AND kind='user';
    UPDATE turn_clarifications SET text=NULL WHERE submission_id=new.submission_id
      AND EXISTS(SELECT 1 FROM display_bubbles WHERE ref='c:'||new.submission_id);
END;
CREATE TRIGGER IF NOT EXISTS display_failed AFTER UPDATE OF status ON turn_requests
WHEN new.status='failed' AND new.publish_user BEGIN
    INSERT OR IGNORE INTO display_bubbles(ref,session,turn_id,position,created_at,request_id,kind)
    SELECT 'e:'||request_id,session,turn_id,2,created_at,request_id,'error'
    FROM display_bubbles WHERE request_id=new.request_id AND kind='user';
END;
"""


def install(db):
    with db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute("SELECT 1 FROM meta WHERE key='display_bubbles_v1'").fetchone():
            return
        db.execute("""INSERT OR IGNORE INTO display_bubbles(ref,session,turn_id,position,created_at,message_id,kind)
            SELECT 'm:'||id,session,id,0,created_at,id,role FROM chat_messages""")
        db.execute("""INSERT OR REPLACE INTO display_bubbles(ref,session,turn_id,position,created_at,request_id,message_id,kind)
            SELECT 'm:'||u.id,u.session,u.id,0,u.created_at,r.request_id,u.id,'user'
            FROM turn_requests r JOIN messages u ON u.id=r.user_message_id
            WHERE EXISTS(SELECT 1 FROM display_bubbles b WHERE b.message_id=u.id)
            OR (r.status!='completed' AND r.publish_user AND r.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')
                AND NOT EXISTS(SELECT 1 FROM deleted_sessions WHERE session=r.session))""")
        db.execute("""UPDATE display_bubbles AS b SET (request_id,turn_id,position)=(
            SELECT request_id,user_message_id,2 FROM turn_requests WHERE answer_message_id=b.message_id)
            WHERE EXISTS(SELECT 1 FROM turn_requests r JOIN display_bubbles u ON u.message_id=r.user_message_id
                         WHERE r.answer_message_id=b.message_id)""")
        db.execute("""UPDATE display_bubbles AS b SET quote_ref=(SELECT target_ref FROM turn_quotes q
            WHERE q.request_id=b.request_id AND q.epoch=(SELECT value FROM meta WHERE key='privacy_epoch'))
            WHERE b.kind='user'""")
        db.execute("""UPDATE turn_experience SET preview=preview WHERE length(preview)>0 AND
            epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""")
        db.execute("""INSERT OR IGNORE INTO display_bubbles(ref,session,turn_id,position,created_at,request_id,kind)
            SELECT 'p:'||u.request_id,u.session,u.turn_id,1,u.created_at,u.request_id,'preview'
            FROM display_bubbles u JOIN archived_previews p USING(request_id) WHERE u.kind='user' AND length(p.preview)>0""")
        db.execute("""INSERT OR IGNORE INTO display_bubbles(ref,session,turn_id,position,created_at,request_id,kind,detail)
            SELECT 'c:'||c.submission_id,u.session,u.turn_id,3,c.created_at,u.request_id,'clarification',c.text
            FROM display_bubbles u JOIN turn_clarifications c USING(request_id) JOIN turn_experience e USING(request_id)
            WHERE u.kind='user' AND c.followup_id IS NULL AND e.epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""")
        db.execute("UPDATE turn_clarifications SET text=NULL WHERE 'c:'||submission_id IN (SELECT ref FROM display_bubbles WHERE kind='clarification')")
        db.execute("""UPDATE turn_requests SET status=status WHERE status='failed' AND
            epoch=(SELECT value FROM meta WHERE key='privacy_epoch')""")
        db.execute("""UPDATE display_bubbles AS b SET confirmed=(SELECT r.answer_message_id FROM turn_requests r
            LEFT JOIN archived_previews p USING(request_id) LEFT JOIN logs.bubble_retrieval d ON d.message_id=r.answer_message_id
            WHERE r.request_id=b.request_id AND (p.confirmed OR json_array_length(d.detail,'$.confirmed')>0)
            AND EXISTS(SELECT 1 FROM display_bubbles a WHERE a.message_id=r.answer_message_id)) WHERE kind='preview'""")
        db.execute('DELETE FROM display_bubbles WHERE message_id IN (SELECT confirmed FROM display_bubbles WHERE confirmed IS NOT NULL)')
        db.execute("""UPDATE archived_previews AS p SET preview=NULL WHERE EXISTS(
            SELECT 1 FROM display_bubbles b JOIN messages m ON m.id=b.confirmed
            WHERE b.ref='p:'||p.request_id AND m.text=p.preview)""")
        db.execute("""INSERT OR IGNORE INTO archived_references SELECT m.id,
            json_object('sent',json_extract(b.detail,'$.sent'),'confirmed',json_extract(b.detail,'$.confirmed'),
                'citation_map',json_extract(b.detail,'$.citation_map'))
            FROM chat_messages m JOIN logs.bubble_retrieval b ON b.message_id=m.id WHERE m.role='assistant'""")
        db.execute("""INSERT OR IGNORE INTO display_preview_sources SELECT p.request_id,
            json_extract(p.audit,'$.version_ids'),json_extract(p.audit,'$.style_ids') FROM turn_preview_inputs p JOIN display_bubbles b
            ON b.ref='p:'||p.request_id WHERE json_type(p.audit,'$.version_ids')='array'""")
        db.execute("INSERT INTO meta VALUES('display_bubbles_v1',1)")


def confirmed(db,rid,aid):
    if db.execute("UPDATE display_bubbles SET confirmed=? WHERE ref=?", (aid,'p:'+rid)).rowcount:
        db.execute("""UPDATE archived_previews SET confirmed=1,preview=CASE WHEN preview=(
            SELECT text FROM messages WHERE id=?) THEN NULL ELSE preview END WHERE request_id=?""",(aid,rid))
        db.execute('DELETE FROM display_bubbles WHERE message_id=?',(aid,))


def purge(db):
    db.execute("""DELETE FROM display_bubbles WHERE message_id IS NULL OR
        NOT EXISTS(SELECT 1 FROM chat_messages WHERE id=display_bubbles.message_id)""")
    db.execute('UPDATE display_bubbles SET quote_ref=NULL WHERE quote_ref IS NOT NULL')


def revoke(db, revisions, messages):
    """Cut dependent reply chains; old replies without evidence provenance fail closed."""
    lineage=list(db.execute("""SELECT DISTINCT v.revision_id,s.message_id FROM memory_versions v
        JOIN memory_versions target USING(memory_id) LEFT JOIN source_ranges s ON s.memory_id=v.revision_id
        WHERE target.revision_id IN (SELECT value FROM json_each(?))""",(json.dumps(sorted(revisions)),)))
    origins=set(messages)|{r[1] for r in lineage if r[1] is not None}
    affected=set(revisions)|{r[0] for r in lineage}|{-i for i in origins}
    db.execute("""WITH suspect AS MATERIALIZED (
        SELECT session,id AS turn_id FROM messages WHERE id IN (SELECT value FROM json_each(:origins))
        UNION ALL
        SELECT b.session,b.turn_id FROM display_bubbles b
        LEFT JOIN archived_references a ON a.message_id=coalesce(b.confirmed,b.message_id)
        LEFT JOIN display_preview_sources p USING(request_id)
        WHERE (b.kind IN ('assistant','error') AND (a.detail IS NULL OR EXISTS(
            SELECT 1 FROM json_each(a.detail,'$.sent') WHERE value IN (SELECT value FROM json_each(:affected)))
            OR EXISTS(SELECT 1 FROM json_each(a.detail,'$.dependencies') WHERE value IN (SELECT value FROM json_each(:affected)))))
        OR (b.kind='preview' AND (p.ids IS NULL OR EXISTS(SELECT 1 FROM json_each(p.ids)
            WHERE value IN (SELECT value FROM json_each(:affected))) OR EXISTS(SELECT 1 FROM json_each(p.styles)
            WHERE value IN (SELECT value FROM json_each(:affected))) OR b.confirmed IS NOT NULL AND
            (a.detail IS NULL OR EXISTS(SELECT 1 FROM json_each(a.detail,'$.sent')
            WHERE value IN (SELECT value FROM json_each(:affected)))))))
        DELETE FROM display_bubbles AS b WHERE b.message_id IN (SELECT value FROM json_each(:origins))
        OR (b.kind!='user' AND EXISTS(SELECT 1 FROM suspect s WHERE b.session=s.session AND b.turn_id>=s.turn_id))""",
        dict(origins=json.dumps(sorted(origins)),affected=json.dumps(sorted(affected))))
    db.execute("UPDATE display_bubbles SET quote_ref=NULL WHERE quote_ref NOT IN (SELECT ref FROM display_bubbles)")


def page(db,session,before=None,limit=30,*,since=None):
    """Keyset pagination by turn, retaining an entire turn on the same page."""
    upper=before or 2**63-1
    if since:
        floor=since
        more=db.execute('SELECT 1 FROM display_bubbles WHERE session=? AND turn_id<? LIMIT 1',(session,floor)).fetchone()
    else:
        keys=[r[0] for r in db.execute("""SELECT DISTINCT turn_id FROM display_bubbles
            WHERE session=? AND turn_id<? ORDER BY turn_id DESC LIMIT ?""",(session,upper,limit+1))]
        if not keys:return [],None
        floor=keys[min(limit,len(keys))-1]
        more=len(keys)>limit
    rows=db.execute("""SELECT b.*,m.text,p.preview,p.question,err.ref IS NOT NULL AS failed FROM display_bubbles b
        LEFT JOIN messages m ON m.id=b.message_id
        LEFT JOIN display_preview_text p ON b.kind='preview' AND p.request_id=b.request_id
        LEFT JOIN display_bubbles err ON b.kind='user' AND err.ref='e:'||b.request_id
        WHERE b.session=? AND b.turn_id>=? AND b.turn_id<? ORDER BY b.turn_id,b.position,b.rowid""",(session,floor,upper))
    result=[]
    for r in rows:
        kind=r['kind']
        body=r['text']
        if kind=='preview':body='\n\n'.join(filter(None,(r['preview'],r['question'])))
        if kind=='clarification':body=r['detail']
        if kind=='error':body=r['detail'] or '这次处理未完成。'
        if body is None:continue
        item=dict(id=r['ref'],s=body,me=kind in ('user','clarification'),stamp=r['created_at'],turn=r['turn_id'])
        if r['request_id']:
            rid=item['request']=r['request_id']
            if kind=='user':item['read']=not r['failed']
            if kind in ('preview','assistant'):item['replyTo']='m:'+str(r['turn_id'])
            if kind=='assistant':item['after']='p:'+rid
        if r['confirmed']:item['confirmed']=r['confirmed']
        if r['quote_ref']:item['quote_ref']=r['quote_ref']
        result.append(item)
    return result,floor if more else None

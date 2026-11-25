"""Versioned representations and provenance. A revision id always identifies one original row."""
import json
import re

FACT_FIELDS = ('subject', 'relation', 'object', 'time', 'condition', 'scope', 'certainty', 'negated')


def fact_key(fact, *, include_object=True):
    fields = (k for k in FACT_FIELDS if include_object or k != 'object')
    values = {k: fact.get(k) for k in fields}
    if values['negated'] is None:
        values['negated'] = False
    return json.dumps(values, ensure_ascii=False, sort_keys=True)


SCHEMA = """
CREATE VIEW IF NOT EXISTS memory_versions AS
WITH RECURSIVE chain(revision_id,memory_id,version) AS (
 SELECT id,id,1 FROM memories WHERE supersedes IS NULL
 UNION ALL SELECT m.id,c.memory_id,c.version+1 FROM memories m JOIN chain c ON m.supersedes=c.revision_id
) SELECT * FROM chain;
CREATE VIEW IF NOT EXISTS readable_revisions AS
WITH RECURSIVE allowed(id) AS (
 SELECT id FROM memories WHERE active=1 AND (expires_at IS NULL OR julianday(expires_at)>julianday('now'))
 UNION SELECT p.id FROM allowed a JOIN memories child ON child.id=a.id
 JOIN memories p ON p.id=child.supersedes WHERE p.reason='superseded'
 AND (p.expires_at IS NULL OR julianday(p.expires_at)>julianday('now'))
) SELECT id FROM allowed;
CREATE TABLE IF NOT EXISTS representations(
 revision_id INTEGER PRIMARY KEY REFERENCES memories(id), terms TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS memory_facts(
 revision_id INTEGER REFERENCES memories(id),subject TEXT NOT NULL,relation TEXT NOT NULL,
 object TEXT NOT NULL,message_id INTEGER REFERENCES messages(id),offset INTEGER NOT NULL,
 quote TEXT NOT NULL,qualifiers TEXT NOT NULL,UNIQUE(revision_id,subject,relation,object,message_id,offset,qualifiers));
CREATE INDEX IF NOT EXISTS facts_subject_relation ON memory_facts(subject,relation);
CREATE INDEX IF NOT EXISTS facts_relation_object ON memory_facts(relation,object);
CREATE TABLE IF NOT EXISTS bubble_details(message_id INTEGER PRIMARY KEY REFERENCES messages(id),
 written TEXT NOT NULL,cited TEXT NOT NULL);
"""

def persist(db, revision, message, raw, quote, data):
    """Only publish a complete validated extraction bound to this revision and source span."""
    if not db.execute('SELECT 1 FROM memories WHERE id=? AND active=1',(revision,)).fetchone():
        return False
    linked=db.execute('SELECT m.text FROM sources s JOIN messages m ON m.id=s.message_id WHERE s.memory_id=? AND s.message_id=? AND s.quote=?',
                      (revision,message,quote)).fetchone()
    if not linked:return False
    raw=linked[0]
    entries=data.get('facts')
    terms=data.get('search_terms',[])
    if not entries and not terms:
        return False
    status='ready'
    facts=[]
    try:
        if not isinstance(terms,list) or any(not isinstance(t,str) for t in terms):
            raise ValueError
        if not isinstance(entries,list) or not entries:
            raise ValueError
        for f in entries:
            fields=[f[k] for k in ('subject','relation','object','quote')]
            if not all(isinstance(v,str) and v.strip() for v in fields) or fields[3] not in quote:
                raise ValueError
            qualifiers={k:f[k] for k in FACT_FIELDS[3:] if f.get(k) is not None}
            facts.append((revision,*fields[:3],message,raw.index(quote)+quote.index(fields[3]),fields[3],
                          json.dumps(qualifiers,ensure_ascii=False,sort_keys=True)))
    except (TypeError,KeyError,ValueError):
        status,terms,facts='failed',[],[]
    prior=db.execute('SELECT status FROM representations WHERE revision_id=?',(revision,)).fetchone()
    if prior and prior[0]=='ready':
        return False
    db.execute('INSERT OR REPLACE INTO representations VALUES(?,?,?)',(revision,json.dumps(terms,ensure_ascii=False),status))
    db.executemany('INSERT OR IGNORE INTO memory_facts VALUES(?,?,?,?,?,?,?,?)',facts)
    return status=='ready'

def load_representations(db, revision_ids, *, quotes=True, at=None):
    """Read facts for the caller's eligible revisions at one recorded instant."""
    revisions = list(dict.fromkeys(revision_ids))
    result = {mid: dict(status='pending', search_terms=[], facts=[]) for mid in revisions}
    fields = ('subject', 'relation', 'object', 'message_id', 'offset') + (('quote',) if quotes else ())
    projection = ', '.join('f.' + field for field in fields)
    status_quote = ', s.quote' if quotes else ''
    # Only metadata is needed to enforce the date constraint on original sources.
    source_filter = '' if at is None else """AND EXISTS (
        SELECT 1 FROM sources src JOIN messages msg ON msg.id=src.message_id
        WHERE src.memory_id=f.revision_id AND src.message_id=f.message_id
        AND julianday(msg.created_at)<=julianday(?))"""
    for start in range(0, len(revisions), 500):
        ids = revisions[start:start + 500]
        markers = ','.join('?' for _ in ids)
        params = ids if at is None else [*ids, at]
        for row in db.execute(f'SELECT revision_id, status, terms FROM representations WHERE revision_id IN ({markers})', ids):
            rep = result[row['revision_id']]
            rep.update(status=row['status'], search_terms=json.loads(row['terms']))
        for row in db.execute(f"""SELECT f.revision_id, {projection}, f.qualifiers FROM memory_facts f
            WHERE f.revision_id IN ({markers}) {source_filter}
            ORDER BY f.revision_id, f.subject, f.relation, f.object, f.message_id, f.offset, f.qualifiers""", params):
            fact = {field: row[field] for field in fields} | json.loads(row['qualifiers'])
            result[row['revision_id']]['facts'].append(fact)
        if at is None:
            status_query = f"""SELECT v.revision_id, s.status, s.message_id{status_quote}
                FROM current_plan_status s JOIN memory_versions v ON v.memory_id=s.memory_id
                JOIN memories m ON m.id=v.revision_id WHERE v.revision_id IN ({markers}) AND m.active"""
        else:
            # Apply changes in recorded order, so each revision ends at its last visible status.
            status_query = f"""SELECT v.revision_id, s.status, s.message_id{status_quote}
                FROM plan_status s JOIN memory_versions v ON v.memory_id=s.memory_id
                JOIN messages m ON m.id=s.message_id WHERE v.revision_id IN ({markers})
                AND julianday(m.created_at)<=julianday(?) ORDER BY m.created_at, m.id"""
        current = {row['revision_id']: row for row in db.execute(status_query, params)}
        for mid, row in current.items():
            facts = result[mid]['facts']
            facts[:] = [fact for fact in facts if fact['relation'] != 'status']
            status = dict(subject='日程', relation='status', object=row['status'], message_id=row['message_id'], offset=0)
            if quotes:
                status['quote'] = row['quote']
            facts.append(status)
    return result


def representation(db,revision, *, quotes=True, at=None):
    return load_representations(db, [revision], quotes=quotes, at=at)[revision]

def version_info(db,revision):
    row=db.execute('SELECT memory_id,version FROM memory_versions WHERE revision_id=?',(revision,)).fetchone()
    return dict(row) if row else dict(memory_id=revision,version=1)

def excerpts(db,revision):
    if revision<0:
        return [dict(r) for r in db.execute("""SELECT id AS message_id,text AS quote FROM messages
            WHERE id=? AND usable AND role='user'""",(-revision,))]
    return [dict(r) for r in db.execute("""SELECT s.message_id,s.quote FROM sources s
        JOIN readable_revisions a ON a.id=s.memory_id WHERE s.memory_id=? ORDER BY message_id,s.rowid""",(revision,))]


def source(db,revision):
    if revision<0:
        return [dict(r) for r in db.execute("""SELECT id AS message_id,text AS quote,text,session,created_at
            FROM messages WHERE id=? AND usable=1 AND role='user'""",(-revision,))]
    return [dict(r) for r in db.execute("""SELECT s.message_id,s.quote,m.session,m.created_at,
       CASE WHEN k.active AND m.usable THEN m.text ELSE s.quote END AS text
       FROM sources s JOIN messages m ON m.id=s.message_id JOIN memories k ON k.id=s.memory_id
       JOIN readable_revisions a ON a.id=k.id WHERE s.memory_id=? ORDER BY m.id,s.rowid""",(revision,))]

def bubble_record(db,message):
    saved=db.execute('SELECT written,cited FROM bubble_details WHERE message_id=?',(message['id'],)).fetchone()
    if saved:
        return {k:json.loads(saved[k]) for k in ('written','cited')}
    answer=message
    if message['role']=='user':
        answer=db.execute('SELECT * FROM messages WHERE session=? AND id>? ORDER BY id LIMIT 1',
                          (message['session'],message['id'])).fetchone()
        if not answer or answer['role']!='assistant' or not answer['usable']:
            return None
    # Legacy turns have no message FK. Require an exact response in the interval
    # before the next message; never attribute a later identical response.
    traces=db.execute("""SELECT c.trace FROM logs.turns t JOIN logs.turn_context c ON c.turn_id=t.id
       WHERE t.session=? AND t.created_at>=? AND t.created_at<COALESCE(
       (SELECT created_at FROM messages WHERE session=? AND id>? ORDER BY id LIMIT 1),'9999')
       ORDER BY t.id""",(message['session'],answer['created_at'],message['session'],answer['id']))
    for record in traces:
        x=json.loads(record[0])
        if x.get('answer')==answer['text']:
            seen=set(x.get('evidence_ids',[]))
            cited=[int(i) for i in re.findall(r'\[M(\d+)\]',answer['text']) if int(i) in seen]
            return dict(written=[a['id'] for a in x.get('receipts',[]) if a['action'] in ('ADD','REPLACEMENT')],
                        cited=list(dict.fromkeys(cited)))
    return None


def citation_ids(answer,evidence):
    cited=[]
    for mid,version in re.findall(r'\[M(\d+)(?:@v(\d+))?\]',answer):
        matches=[e for e in evidence if e['memory_id']==int(mid) and
                 (e['version']==int(version) if version else not e.get('historical'))]
        if len(matches)==1 and matches[0]['id'] not in cited:
            cited.append(matches[0]['id'])
    for sid in re.findall(r'\[S(\d+)\]',answer):
        if any(e['id']==-int(sid) for e in evidence) and -int(sid) not in cited:
            cited.append(-int(sid))
    return cited

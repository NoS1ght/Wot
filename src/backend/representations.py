"""Versioned representations and provenance. A revision id always identifies one original row."""
import json
import re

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
            qualifiers={k:f[k] for k in ('time','condition','scope','certainty','negated') if f.get(k) is not None}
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

def representation(db,revision, *, quotes=True, at=None):
    row=db.execute('SELECT * FROM representations WHERE revision_id=?',(revision,)).fetchone()
    facts=[]
    columns=('subject','relation','object','message_id','offset') + (('quote',) if quotes else ())
    for f in db.execute('SELECT '+','.join(columns)+',qualifiers FROM memory_facts WHERE revision_id=?',(revision,)):
        facts.append({k:f[k] for k in columns} | json.loads(f['qualifiers']))
    projection='s.status,s.message_id'+(',s.quote' if quotes else '')
    current=db.execute('SELECT '+projection+''' FROM current_plan_status s
        JOIN memory_versions v ON v.memory_id=s.memory_id JOIN memories m ON m.id=v.revision_id
        WHERE v.revision_id=? AND m.active''',(revision,)).fetchone()
    if at is not None:
        allowed={row[0] for row in db.execute("""SELECT s.message_id FROM sources s JOIN messages m
                ON m.id=s.message_id WHERE s.memory_id=? AND julianday(m.created_at)<=julianday(?)""",(revision,at))}
        facts=[f for f in facts if f['message_id'] in allowed]
        current=db.execute("""SELECT s.* FROM plan_status s JOIN memory_versions v ON v.memory_id=s.memory_id
            JOIN messages m ON m.id=s.message_id WHERE v.revision_id=? AND julianday(m.created_at)<=julianday(?)
            ORDER BY m.created_at DESC,m.id DESC LIMIT 1""",(revision,at)).fetchone()
    if current:
        facts=[f for f in facts if f['relation']!='status']
        facts.append(dict(subject='日程',relation='status',object=current['status'],
                          message_id=current['message_id'],offset=0))
        if quotes:
            facts[-1]['quote']=current['quote']
    return dict(status=row['status'] if row else 'pending',search_terms=json.loads(row['terms']) if row else [],facts=facts)

def version_info(db,revision):
    row=db.execute('SELECT memory_id,version FROM memory_versions WHERE revision_id=?',(revision,)).fetchone()
    return dict(row) if row else dict(memory_id=revision,version=1)

def excerpts(db,revision):
    if revision<0:
        return [dict(r) for r in db.execute("""SELECT id AS message_id,text AS quote FROM messages
            WHERE id=? AND usable AND role='user'""",(-revision,))]
    return [dict(r) for r in db.execute("""SELECT s.message_id,s.quote FROM sources s
        JOIN readable_revisions a ON a.id=s.memory_id WHERE s.memory_id=? ORDER BY message_id""",(revision,))]


def source(db,revision):
    if revision<0:
        return [dict(r) for r in db.execute("""SELECT id AS message_id,text AS quote,text,session,created_at
            FROM messages WHERE id=? AND usable=1 AND role='user'""",(-revision,))]
    return [dict(r) for r in db.execute("""SELECT s.message_id,s.quote,m.session,m.created_at,
       CASE WHEN k.active AND m.usable THEN m.text ELSE s.quote END AS text
       FROM sources s JOIN messages m ON m.id=s.message_id JOIN memories k ON k.id=s.memory_id
       JOIN readable_revisions a ON a.id=k.id WHERE s.memory_id=? ORDER BY m.id""",(revision,))]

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

"""Versioned representations and provenance. A revision id always identifies one original row."""
import json
import re
from datetime import datetime, time, timezone, timedelta

from . import provenance, relation_catalog
from .communication_scope import confirmed_interpretation

FACT_FIELDS = ('subject', 'relation', 'object', 'time', 'condition', 'scope', 'certainty', 'negated')


def fact_key(fact, *, include_object=True):
    fields = (k for k in FACT_FIELDS if include_object or k != 'object')
    values = {k: fact.get(k) for k in fields}
    if values['negated'] is None:
        values['negated'] = False
    return json.dumps(values, ensure_ascii=False, sort_keys=True)


def _time_window(fact):
    timing = fact.get('time')
    if not isinstance(timing, dict) or not timing.get('role') or not timing.get('start'):
        return None
    bounds = []
    for i, value in enumerate((timing['start'], timing.get('end') or timing['start'])):
        try:
            dt = datetime.fromisoformat(value.replace('Z','+00:00'))
        except (ValueError, TypeError, AttributeError):
            return None
        if i == 1 and len(value) == 10:
            dt = datetime.combine(dt.date(),time.max)
        bounds.append(dt if dt.tzinfo else dt.replace(tzinfo=timezone(timedelta(hours=8))))
    return (timing['role'], *bounds) if bounds[0] <= bounds[1] else None


def _listed_values(group, source):
    """Find affirmative literal lists whose members can be traced to their own quotes."""
    values = {f['object'] for f in group if f['quote'] in source and f['object'].casefold() in f['quote'].casefold()}
    if len(values)<2:
        return []
    def word(value):
        left = r'(?<![a-z0-9_])' if value[0].isascii() and value[0].isalnum() else ''
        right = r'(?![a-z0-9_])' if value[-1].isascii() and value[-1].isalnum() else ''
        return left+re.escape(value)+right
    member = '(?:'+'|'.join(word(v) for v in sorted(values,key=len,reverse=True))+')'
    relation = re.escape(group[0]['relation'])
    strong = rf'(?:、|和|与|及|以及|&|\band\b|(?:也|还|同时){relation})'
    sep = rf'\s*(?:[,，]\s*(?:{strong})?|{strong})\s*'
    pattern = rf'{member}(?:{sep}{member})+'
    groups = []
    for clause in re.split(r'[。！？；;.!?\n]',source):
        if re.search(r'[不没未非或]|替代|取代|改[为成]|二选一|\b(?:no|not|never|instead|either|or|replaced?)\b',clause,re.I):
            continue
        for match in re.finditer(pattern,clause,re.I):
            text = match.group()
            # A comma alone can also separate an old value from its correction.
            if re.search(strong,re.sub(member,'',text,flags=re.I),re.I):
                groups.append({x.group().casefold() for x in re.finditer(member,text,re.I)})
    return groups


def _compatible_supplements(left, right, listed):
    # left is the proposed assertion. Its new qualifier cannot compensate for a
    # restriction silently removed from another dimension of the same assertion.
    same_value = (left['object']==right['object']
                  and bool(left.get('negated'))==bool(right.get('negated')))
    a_time,b_time = _time_window(left),_time_window(right)
    if same_value:
        if right.get('certainty') and left.get('certainty')!=right['certainty']:
            return False
        for field in ('condition','scope'):
            old, new = right.get(field), left.get(field)
            if old and old!=new:
                if not (isinstance(old,str) and isinstance(new,str) and old in new and new in left['quote']):
                    return False
                addition = new.replace(old,'',1)
                if re.search(r'[或和与及、非不]|\b(?:or|and|except|not)\b',addition,re.I):
                    return False
        if right.get('time') and left.get('time')!=right['time']:
            if not a_time or not b_time or a_time[0]!=b_time[0]:
                return False
            overlaps = a_time[1]<=b_time[2] and b_time[1]<=a_time[2]
            if overlaps and not (b_time[1]<=a_time[1] and a_time[2]<=b_time[2]):
                return False
    same_assertion = same_value and left.get('certainty')==right.get('certainty')
    for field in ('condition','scope'):
        a,b = left.get(field),right.get(field)
        if (isinstance(a,str) and isinstance(b,str) and a and b and a!=b
                and a in left['quote'] and b in right['quote']):
            return True
        if same_assertion and not b and isinstance(a,str) and a and a in left['quote']:
            return True
    a,b = a_time,b_time
    if a and b and a[0]==b[0] and (a[2]<b[1] or b[2]<a[1]):
        return True
    if same_assertion and a and (not right.get('time') or
            (b and a[0]==b[0] and b[1]<=a[1] and a[2]<=b[2] and a[1:]!=b[1:])):
        return True
    if (left['object']==right['object'] or left.get('negated') or right.get('negated')
            or any(left.get(k)!=right.get(k) for k in ('time','condition','scope','certainty'))):
        return False
    pair = {left['object'].casefold(),right['object'].casefold()}
    return any(pair<=members for members in listed)


def _new_supplements(existing, incoming, source):
    known = {fact_key(f) for f in existing}
    by_relation = {}
    for f in existing:
        by_relation.setdefault((f['subject'],f['relation']),[]).append(f)
    proposals = {}
    for f, starts in incoming:
        key = fact_key(f)
        if key not in known:
            known.add(key)
            proposals.setdefault((f['subject'],f['relation']),[]).append((f,starts))
    accepted = []
    for pair, group in proposals.items():
        prior = by_relation.get(pair,[])
        listed = _listed_values(prior+[f for f,_ in group],source)
        compatible = [(f,s) for f,s in group if all(_compatible_supplements(f,x,listed) for x in prior)]
        # Decide simultaneously so input order cannot pick the winner of a conflict.
        accepted.extend((f,s) for f,s in compatible
                        if all(f is x or _compatible_supplements(f,x,listed) for x,_ in compatible))
    return accepted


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
CREATE TABLE IF NOT EXISTS bubble_details(message_id INTEGER PRIMARY KEY REFERENCES messages(id),
 written TEXT NOT NULL,cited TEXT NOT NULL);
"""

def persist(db, revision, message, raw, quote, data, *, supplement=False, source_quotes=None):
    """Bind extracted facts to the exact source; keep supplemental facts outside write identity."""
    sql="""SELECT m.text,s.quote,s.starts FROM source_ranges s JOIN messages m ON m.id=s.message_id
        JOIN memories k ON k.id=s.memory_id WHERE k.active AND s.memory_id=? AND s.message_id=?
        AND (k.expires_at IS NULL OR julianday(k.expires_at)>julianday('now'))"""
    params=(revision,message)
    if source_quotes is None:
        sql+=' AND s.quote=?'
        params+= (quote,)
    links=db.execute(sql,params).fetchall()
    allowed={quote} if source_quotes is None else set(source_quotes)
    source_spans=[(q,json.loads(starts)) for _,q,starts in links if q in allowed]
    if not source_spans or {q for q,_ in source_spans}!=allowed:
        return False
    raw=links[0][0]
    prior = db.execute('SELECT status,terms FROM representations WHERE revision_id=?',(revision,)).fetchone()
    ready = prior is not None and prior['status']=='ready'
    if ready and not supplement:
        return False
    terms = data.get('search_terms', [])
    entries = data.get('facts', [])
    if not terms and not entries:
        return False
    facts = []
    try:
        if not isinstance(terms,list) or any(not isinstance(t,str) for t in terms):
            raise ValueError
        if not isinstance(entries,list) or (not entries and not ready):
            raise ValueError
        for f in entries:
            fields = [f[k] for k in ('subject','relation','object','quote')]
            if not all(isinstance(v,str) and v.strip() for v in fields):
                raise ValueError
            starts = provenance.bound_starts(fields[3], source_spans)
            if not starts:
                raise ValueError
            if not confirmed_interpretation(f,raw):
                continue
            if f.get('offset') is not None:
                offset = f['offset']
                if type(offset) is not int or offset not in starts:
                    raise ValueError
                starts = [offset]
            facts.append((f, starts))
        if not facts and not ready:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        if not ready:
            db.execute("INSERT OR REPLACE INTO representations VALUES(?, '[]','failed')",(revision,))
        return False
    known_terms = json.loads(prior['terms']) if ready else []
    merged_terms = list(dict.fromkeys([*known_terms,*terms]))
    changed = not ready or known_terms!=merged_terms
    if changed:
        db.execute("INSERT OR REPLACE INTO representations VALUES(?,?,'ready')",
                   (revision,json.dumps(merged_terms,ensure_ascii=False)))
    old_names = {r[0] for r in db.execute("""SELECT relation FROM fact_entries
        WHERE revision_id=(SELECT supersedes FROM memories WHERE id=?)""",(revision,))}
    resolved = []
    for f, starts in facts:
        rid, name = relation_catalog.resolve(db, f['relation'], f, write=True, previous=old_names)
        resolved.append((dict(f, relation=name, relation_id=rid,original_relation=f.get('original_relation',f['relation'])), starts))
    facts = resolved
    if ready:
        facts = _new_supplements(representation(db,revision,quotes=True)['facts'], facts, quote)
    for f, starts in facts:
        key = (f['subject'], f['relation'])
        q = f['quote']
        ref = provenance.reference(db,message,raw,q,starts)
        qualifiers = {k:f[k] for k in FACT_FIELDS[3:] if f.get(k) is not None}
        original=f.get('original_relation',f['relation'])
        if original!=f['relation']:
            qualifiers['original_relation']=original
        if f['relation']=='interpretation':
            anchors=[f.get(k) for k in ('expression_quote','meaning_quote')]
            if all(isinstance(a,str) and a and a in q for a in anchors):
                qualifiers['usage_spans']=[[q.index(a),q.index(a)+len(a)] for a in anchors]
            elif 'usage_spans' in f and f['object'] not in q:
                qualifiers['usage_spans']=f['usage_spans']
        added = db.execute('INSERT OR IGNORE INTO fact_entries VALUES(?,?,?,?,?,?,?,?)',
            (revision,*key,f['object'],ref,json.dumps(qualifiers,ensure_ascii=False,sort_keys=True),
             'derived' if ready else 'core', f['relation_id']))
        changed |= added.rowcount>0
    return changed


def load_representations(db, revision_ids, *, quotes=True, at=None, core_only=False):
    """Read facts for the caller's eligible revisions at one recorded instant."""
    revisions = list(dict.fromkeys(revision_ids))
    result = {mid: dict(status='pending', search_terms=[], facts=[]) for mid in revisions}
    fields = ('subject', 'relation', 'relation_id', 'object', 'message_id', 'offset') + (('quote',) if quotes else ())
    ref_table = 'quoted_ranges' if quotes else 'quote_refs'
    core_filter = "AND f.origin='core'" if core_only else ''
    offset_sql = "CASE WHEN json_array_length(q.starts)=1 THEN json_extract(q.starts,'$[0]') END"
    quote_sql = ',q.quote' if quotes else ''
    status_fields = f's.status,s.message_id,{offset_sql} AS offset{quote_sql}'
    # Only metadata is needed to enforce the date constraint on original sources.
    source_filter = '' if at is None else """AND EXISTS (
        SELECT 1 FROM sources src JOIN messages msg ON msg.id=src.message_id
        WHERE src.memory_id=f.revision_id AND src.message_id=q.message_id
        AND julianday(msg.created_at)<=julianday(?))"""
    for start in range(0, len(revisions), 500):
        ids = revisions[start:start + 500]
        markers = ','.join('?' for _ in ids)
        params = ids if at is None else [*ids, at]
        for row in db.execute(f'SELECT revision_id, status, terms FROM representations WHERE revision_id IN ({markers})', ids):
            rep = result[row['revision_id']]
            rep.update(status=row['status'], search_terms=json.loads(row['terms']))
        for row in db.execute(f"""SELECT f.revision_id,f.subject,f.relation,f.relation_id,f.object,q.message_id,
            {offset_sql} AS offset{quote_sql},f.qualifiers FROM fact_entries f JOIN {ref_table} q ON q.id=f.ref_id
            WHERE f.revision_id IN ({markers}) {source_filter} {core_filter}
            ORDER BY f.revision_id,f.subject,f.relation,f.object,q.message_id,offset,f.qualifiers""", params):
            fact = {field: row[field] for field in fields} | json.loads(row['qualifiers'])
            result[row['revision_id']]['facts'].append(fact)
        if at is None:
            status_query = f"""SELECT v.revision_id,{status_fields}
                FROM plan_status_entries s JOIN {ref_table} q ON q.id=s.ref_id
                JOIN memory_versions v ON v.memory_id=s.memory_id JOIN memories m ON m.id=v.revision_id
                WHERE v.revision_id IN ({markers}) AND m.active AND s.message_id=(
                    SELECT max(x.message_id) FROM plan_status_entries x WHERE x.memory_id=s.memory_id)"""
        else:
            # Apply changes in recorded order, so each revision ends at its last visible status.
            status_query = f"""SELECT v.revision_id,{status_fields}
                FROM plan_status_entries s JOIN {ref_table} q ON q.id=s.ref_id
                JOIN memory_versions v ON v.memory_id=s.memory_id
                JOIN messages m ON m.id=s.message_id WHERE v.revision_id IN ({markers})
                AND julianday(m.created_at)<=julianday(?) ORDER BY m.created_at, m.id"""
        current = {row['revision_id']: row for row in db.execute(status_query, params)}
        for mid, row in current.items():
            facts = result[mid]['facts']
            facts[:] = [fact for fact in facts if fact['relation'] != 'status']
            status = dict(subject='日程', relation='status', object=row['status'], message_id=row['message_id'], offset=row['offset'])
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
    return [dict(r) for r in db.execute("""SELECT s.message_id,s.quote FROM source_ranges s
        JOIN readable_revisions a ON a.id=s.memory_id WHERE s.memory_id=? ORDER BY message_id,s.source_id""",(revision,))]


def source(db,revision):
    if revision<0:
        return [dict(r) for r in db.execute("""SELECT id AS message_id,text AS quote,text,session,created_at
            FROM messages WHERE id=? AND usable=1 AND role='user'""",(-revision,))]
    result = []
    for r in db.execute("""SELECT s.message_id,s.quote,m.session,m.created_at,s.starts,s.char_length,
       CASE WHEN k.active AND m.usable THEN m.text ELSE s.quote END AS text
       FROM source_ranges s JOIN messages m ON m.id=s.message_id JOIN memories k ON k.id=s.memory_id
       JOIN readable_revisions a ON a.id=k.id WHERE s.memory_id=? ORDER BY m.id,s.source_id""",(revision,)):
        row = dict(r)
        starts, length = json.loads(row.pop('starts')), row.pop('char_length')
        row.update(ranges=[[start,start+length] for start in starts], ambiguous=len(starts)>1)
        result.append(row)
    return result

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

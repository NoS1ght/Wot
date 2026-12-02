"""Proof and assembly for corrections of an existing, uniquely owned communication-style slot."""
from collections import defaultdict
import json
import re


def owner(value):
    return {'用户':'user','我':'user','用户本人':'user','本人':'user','user':'user',
            '助手':'assistant','助理':'assistant','你':'assistant','assistant':'assistant'}.get(str(value).strip().casefold())


def unqualified(fact):
    return isinstance(fact,dict) and not any(fact.get(k) for k in ('condition','scope','time')) and fact.get('certainty') in (None,'confirmed')


def scope(db, candidate_ids):
    """One SQLite statement checks the complete live population and the current owners."""
    records = db.execute("""SELECT m.id,m.slot,m.kind,m.state,m.event_start,m.event_end,m.expires_at,
        s.summary AS style,f.subject,f.relation,f.qualifiers FROM memories m
        LEFT JOIN styles s ON s.memory_id=m.id
        LEFT JOIN fact_entries f ON substr(m.slot,1,6)='style.' AND f.revision_id=m.id AND f.origin='core'
        WHERE m.active AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))""").fetchall()
    if {r['id'] for r in records} != set(candidate_ids):
        return {}
    slots = defaultdict(dict)
    for row in records:
        slot = row['slot']
        if not slot or not slot.startswith('style.'):
            continue
        target = slots[slot].setdefault(row['id'],dict(owners=set(),relations=set(),
            eligible=bool(row['style']) and row['kind']=='semantic' and row['state']=='fact'
                     and not any(row[k] for k in ('event_start','event_end','expires_at'))))
        target['owners'].add(owner(row['subject']))
        if row['qualifiers']:
            try:
                target['eligible'] &= unqualified(json.loads(row['qualifiers']))
            except (ValueError,TypeError):
                target['eligible']=False
        if row['relation']:
            target['relations'].add(row['relation'].strip().casefold())
    return slots


def certified(op, items, slots, text):
    if (op.get('action')!='UPDATE' or not isinstance(op.get('slot'),str)
            or not re.fullmatch(r'style\.[\w.-]+',op['slot']) or op.get('kind')!='semantic'
            or op.get('state','fact')!='fact' or not isinstance(op.get('style'),str) or not op['style'].strip()
            or 'when' in op or any(op.get(k) for k in ('confirm_target','resident','event_start','event_end','expires_at'))
            or type(op.get('target_id')) is not int or not isinstance(op.get('quote'),str) or op['quote'] not in text):
        return False
    bucket=slots.get(op['slot'],{})
    target=bucket.get(op['target_id'])
    if not target or not target['eligible'] or len(target['owners'])!=1 or None in target['owners']:
        return False
    if any(mid!=op['target_id'] and (None in other['owners'] or other['owners'] & target['owners'])
           for mid,other in bucket.items()):
        return False
    facts=op.get('facts')
    if not isinstance(facts,list) or not facts:
        return False
    covered=set()
    for f in facts:
        if not isinstance(f,dict) or not isinstance(f.get('basis_id'),str):
            return False
        item=items.get(f['basis_id'])
        triple=item.get('triple') if item else None
        if (not item or item.get('kind')!='memory' or item.get('purpose')!='update' or item.get('depends_on')
                or item.get('context_refs') or not isinstance(triple,list) or len(triple)!=3
                or owner(triple[0]) not in target['owners'] or owner(f.get('subject')) not in target['owners']
                or not unqualified(f) or f.get('verified') is not True or not isinstance(f.get('quote'),str) or not f['quote']
                or f['quote'] not in item.get('quote','') or f['quote'] not in op['quote']):
            return False
        relation=str(f.get('relation','')).strip().casefold()
        if relation.startswith('style.') and relation!=op['slot']:
            return False
        # A predicate already mapped to another live dimension is not evidence of this one.
        if relation not in target['relations'] and any(relation in profile['relations'] for slot,rows in slots.items()
                if slot!=op['slot'] for profile in rows.values() if profile['owners'] & target['owners']):
            return False
        covered.add(f['basis_id'])
    return op.get('intent_id') in covered


def assemble(operations, items, proof, text, validate, blocked):
    """Group only checked UPDATEs. Return effects and their proven contributing intent IDs."""
    by_target=defaultdict(list)
    for op in operations:
        if op.get('action')=='UPDATE' and type(op.get('target_id')) is int:
            by_target[op['target_id']].append(op)
    skipped=set()
    assembled={}
    coverage=[]
    failures=[]
    for mid,parts in by_target.items():
        if not any(isinstance(o.get('slot'),str) and o['slot'].startswith('style.') for o in parts):
            continue
        eligible=all(proof(o) and o.get('matches')==[mid] for o in parts)
        if not eligible and len(parts)==1:
            continue
        ids=list(dict.fromkeys(f['basis_id'] for o in parts for f in (o['facts'] if isinstance(o.get('facts'),list) else [])
                               if isinstance(f,dict) and f.get('verified') is True
                               and isinstance(f.get('basis_id'),str) and f['basis_id'] in items))
        owners={o['intent_id'] for o in parts}
        other_claims={o['intent_id'] for o in operations if o not in parts}
        if (not eligible or len({o.get('slot') for o in parts})!=1 or set(ids)&(blocked|other_claims)):
            skipped.update(id(o) for o in parts)
            failures.extend(dict(stage='style_maintenance',intent_id=k,action='UPDATE',field='target_id',
                                 reason='同一目标的修正无法独立核实') for k in sorted(owners))
            continue
        if len(parts)==1 and len(ids)==1:
            continue
        merged=dict(parts[0])
        if len(parts)>1:
            merged.update(text='；'.join(dict.fromkeys(o['text'] for o in parts)),
                          style='；'.join(dict.fromkeys(o['style'] for o in parts)),quote=text,
                          facts=[f for o in parts for f in o['facts']],
                          search_terms=list(dict.fromkeys(term for o in parts for term in o.get('search_terms',[]))))
        sources=[]
        for f in merged['facts']:
            source=items[f['basis_id']]['quote']
            sources.append(source if source in merged['quote'] else f['quote'])
        merged['style_sources']=list(dict.fromkeys(sources))
        try:
            validate([merged],text)
        except (TypeError,ValueError,KeyError):
            skipped.update(id(o) for o in parts)
            failures.extend(dict(stage='style_maintenance',intent_id=k,action='UPDATE',field='operations',
                                 reason='合并修正未通过完整写入校验') for k in ids)
            continue
        assembled[id(parts[0])]=merged
        skipped.update(id(o) for o in parts[1:])
        coverage.append(dict(intent_id=merged['intent_id'],target_id=mid,basis_ids=ids))
    return [assembled.get(id(o),o) for o in operations if id(o) not in skipped],coverage,failures

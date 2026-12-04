"""Validated read-only plans and bounded evidence retrieval for the single-user store."""
import json
import re
from datetime import date, datetime, timezone, timedelta
from . import representations as reps
from .calendar_query import legacy_time

OPS={'lookup','list','aggregate','relation','history','overview'}
LOCAL=timezone(timedelta(hours=8))

def view_error(view):
    mode = view.get('mode') if isinstance(view,dict) else view
    if mode not in ('current','history','as_of'):
        return 'unsupported_view'
    if mode=='as_of':
        if not isinstance(view,dict) or view.get('meaning')!='recorded' or not isinstance(view.get('at'),str):
            return 'as_of_requires_recorded_instant'
        try:
            datetime.fromisoformat(view['at'])
        except ValueError:
            return 'as_of_requires_recorded_instant'
    return None


def parse_plan(data):
    if not isinstance(data,dict):
        raise ValueError('缺少结构化 query_plan。')
    p=dict(data)
    for key in ('entities','requested_fields','time_constraints','subqueries','ambiguities'):
        p.setdefault(key,[])
        if not isinstance(p[key],list):
            raise ValueError(f'{key} 须为数组。')
    for key in ('filters','budget'):
        p.setdefault(key,{})
        if not isinstance(p[key],dict):
            raise ValueError(f'{key} 须为对象。')
    if p.get('view') is None or isinstance(p['view'],str) and not p['view'].strip():
        p['view'] = 'history' if p.get('operation')=='history' else 'current'
    if isinstance(p['view'],dict) and set(p['view'])=={'mode'} and p['view']['mode'] in ('current','history'):
        p['view']=p['view']['mode']
    p.setdefault('completeness','sufficient')
    p.setdefault('evidence_detail','facts')
    if not all(isinstance(v,str) for v in p['requested_fields']):
        raise ValueError('requested_fields 只能包含属性名。')
    if not all(isinstance(v,(dict,str)) for v in p['entities']):
        raise ValueError('entities 需要实体名称或描述。')
    if p['completeness'] not in ('sufficient','complete') or p['evidence_detail'] not in ('facts','raw','summary'):
        raise ValueError('查询计划的完整性或证据级别无效。')
    p['schema_version']=2
    return p

def entity_terms(plan):
    terms=[]
    for e in plan['entities']:
        if isinstance(e,str):
            terms.append(e)
        elif isinstance(e,dict):
            terms.extend([e.get('name',''),*e.get('aliases',[])])
    return [x.casefold() for x in terms if isinstance(x,str) and x.strip()]

def mentions_entity(text,term):
    if term.isascii():
        return re.search(r'(?<![a-z0-9_])'+re.escape(term)+r'(?![a-z0-9_])',text.casefold()) is not None
    return term in text.casefold()


def limits(rows):
    return {r['id']:r for r in rows}

def overview_scope(plan, rows, terms, ids, outcome):
    """Resolve one entity from evidence; search terms alone are not identity evidence."""
    if len(plan['entities'])!=1 or plan['ambiguities'] or len(ids)>1:
        return None
    names=set(terms)
    # A stored naming fact can link the requested alias to a subject. Shared
    # aliases cannot establish a unique subject without an explicit identifier.
    owners={f['subject'].casefold() for row in rows for f in row['rep']['facts']
            if f['relation'].casefold() in ('name','alias') and f['object'].casefold() in names
            and not f.get('negated')}
    if len(owners)>1 and not ids:
        outcome['answer_status']='ambiguous'
        return None
    names.update(owners)
    direct=set()
    related=[]
    anchored=False
    for row in rows:
        facts=row['rep']['facts']
        subject=any(f['subject'].casefold() in names for f in facts)
        endpoint=subject or any(f['object'].casefold() in names for f in facts)
        by_id=row['id'] in ids or row['memory_id'] in ids
        anchored |= endpoint or by_id
        if row['kind']=='semantic' and facts and (subject or by_id):
            direct.add(row['id'])
        if endpoint or by_id or (row['kind']=='episode' and any(mentions_entity(row['text'],n) for n in names)):
            related.append(row)
    return (related,direct) if anchored else None


def _source_entities(plan, representations):
    """A demonstrated literal endpoint may identify the original target when a plan omitted it."""
    entities = plan['entities']
    if entities:
        return entities
    text = plan.get('_source_question', '')
    endpoints_in_intent = plan.get('_source_endpoints', ())
    if not text or not endpoints_in_intent:
        return []
    endpoints = {fact[key].casefold() for rep in representations.values() for fact in rep['facts']
                 for key in ('subject','object') if fact[key]}
    literal = [term for term in endpoints if mentions_entity(text, term) and
               any(mentions_entity(part, term) for part in endpoints_in_intent)]
    maximal = [term for term in literal if not any(term != other and term in other for other in literal)]
    return maximal if len(maximal) == 1 else []


def _source_target_matches(entities, row, facts, aliases):
    """Evidence-only list scan: every named target (or verified ID) must match this visible row."""
    names = {f[key].casefold() for f in facts for key in ('subject', 'object')} | aliases
    for entity in entities:
        if isinstance(entity, dict):
            if entity.get('candidate_ids'):
                return False
            if 'id' in entity:
                if entity['id'] not in (row['id'], row['memory_id']):
                    return False
                continue
            terms = [entity.get('name', ''), *entity.get('aliases', [])]
        else:
            terms = [entity]
        if not any(t and (t.casefold() in names or mentions_entity(row['text'], t.casefold())) for t in terms):
            return False
    return True


def execute(store,index,plan,query,hybrid,previous,anchor,start=None,end=None,cursor=0,*,review_scope=None,commitment_checks=None):
    op=plan.get('operation')
    outcome=dict(answer_status='unknown',coverage='unknown',missing_facts=[],stop_reason='exhausted',
                 next_cursor=None,coverage_reasons=[],hits=[],operation=op)
    def unsupported(reason):
        outcome.update(answer_status='unsupported',stop_reason=reason)
        return [],outcome
    if op not in OPS:
        return unsupported('unsupported_operation')
    from . import relation_catalog
    filters=dict(plan['filters'])
    if set(filters)-{'kind','state','time_kind','status','relation','direction','depth','function','subject','object'}:
        return unsupported('unsupported_filter')
    conditions=[]
    for t in plan['time_constraints']:
        if not isinstance(t,dict):
            return unsupported('invalid_time_constraint')
        if t.get('role') in ('answer','ignore'):
            continue
        if t.get('role') not in ('recorded','event','deadline','submission','reminder','exam') or t.get('timezone','Asia/Shanghai')!='Asia/Shanghai':
            return unsupported('unsupported_time_constraint')
        lower,upper=t.get('start'),t.get('end')
        if not lower and not upper:
            outcome['missing_facts'].append('时间范围待解析')
            outcome['stop_reason']='ambiguous_time'
            return [],outcome
        for value in (lower,upper):
            if value:date.fromisoformat(value)
        conditions.append((t['role'],lower,upper))
    if start or end:
        conditions.append(('event',str(start) if start else None,str(end) if end else None))
    view=plan['view']
    mode=view.get('mode') if isinstance(view,dict) else view
    error=view_error(view)
    if error:
        return unsupported(error)
    historical=op=='history' or mode in ('history','as_of') or (op=='aggregate' and filters.get('function')=='count_delays')
    rows=store.query_memories(historical)
    if mode=='as_of':
        if not isinstance(view,dict) or view.get('meaning')!='recorded' or not view.get('at'):
            return unsupported('as_of_requires_recorded_instant')
        dt=datetime.fromisoformat(view['at'])
        cutoff=dt if dt.tzinfo else dt.replace(tzinfo=LOCAL)
        latest={}
        for row in rows:
            if datetime.fromisoformat(row['created_at'])<=cutoff:
                latest[row['memory_id']]=row
        rows=list(latest.values())
    instant=cutoff.isoformat() if mode=='as_of' else None
    # Keep predicate matches and records that can verify the business condition separate.
    # Only the read-only source-backed answer path explicitly requests this second set.
    page_basis = plan.get('budget_basis', {}).get('page_size')
    user_page = ('page_size' in plan['budget'] and isinstance(page_basis, str) and bool(page_basis)
                 and page_basis in plan.get('_source_question', '') and re.search(r'页|page', page_basis, re.I))
    may_review = (plan.get('_verify_list_sources') is True and op == 'list' and mode == 'current'
                  and not user_page and not plan['ambiguities'] and not plan['subqueries'])
    filter_basis = plan.get('filter_basis', {})
    context_ids = []
    representations = reps.load_representations(store.db, (r['id'] for r in rows), quotes=False, at=instant)
    source_entities = _source_entities(plan, representations) if may_review else []
    collect_context = bool(source_entities)
    terms=entity_terms(plan)
    ids={i for e in plan['entities'] if isinstance(e,dict) for i in [e.get('id'),*e.get('candidate_ids',[])] if type(i)==int}
    raw_relation=filters.get('relation')
    labels=dict.fromkeys([*plan['requested_fields'], *([raw_relation] if raw_relation else [])])
    normalized={label:relation_catalog.resolve(store.db,label,query) for label in labels}
    fields=[normalized[label][1] if normalized[label] else label for label in plan['requested_fields']]
    field_ids={normalized[label][0] for label in plan['requested_fields'] if normalized[label]}
    relation_id=normalized[raw_relation][0] if normalized.get(raw_relation) else None
    def matches_relation(fact):
        if relation_id and fact.get('relation_id'):
            return fact['relation_id']==relation_id
        return fact['relation'].casefold()==filters.get('relation','').casefold()
    unresolved_relation=False
    if raw_relation:
        if normalized[raw_relation]:
            filters['relation']=normalized[raw_relation][1]
        elif store.db.relation_judge is not None:
            unresolved_relation=True
            filters.pop('relation')
    candidates=[]
    unchecked=[]
    unresolved_commitments=0
    commitment_query=(op in ('list','aggregate') and mode=='current' and filters.get('relation')=='commitment'
                      and bool(filters.get('subject')) and filters.get('object') in ('accepted','pending','declined'))
    scoped=[]
    uncertain=False
    unfinished = set()
    if plan['completeness']=='complete' or op=='aggregate':
        unfinished = {r[0] for r in store.db.execute(
            "SELECT revision_id FROM derivation_jobs WHERE state IN ('pending','running','failed')")}
    matched_fact_ids={}
    for r in rows:
        time_kind=r.pop('time_kind') or legacy_time(r['text'])[0]
        has_source=r.pop('has_source')
        rep=representations[r['id']]
        incomplete = rep['status'] != 'ready' or r['id'] in unfinished
        if not historical and op in ('list','aggregate') and filters.get('status')!='cancelled' and any(
                f['relation']=='status' and f['object']=='cancelled' for f in rep['facts']):
            continue
        timing_ok=True
        for role,lower,upper in conditions:
            intervals=[]
            if role=='recorded':
                recorded=datetime.fromisoformat(r['created_at']).astimezone(LOCAL).date().isoformat()
                intervals.append((recorded,recorded))
            else:
                roles={'deadline','submission'} if role=='deadline' else {role}
                if role=='event' or time_kind in roles:
                    intervals.append((r['event_start'],r['event_end']))
                # For a dated current plan the authoritative event window binds
                # an agenda query. Background facts can mention earlier dates.
                date_bound=(op in ('list','aggregate') and not historical and r['state']=='plan'
                            and r['event_start'] and role=='event')
                for f in ([] if date_bound else rep['facts']):
                    t=f.get('time')
                    if isinstance(t,dict) and (role=='event' or t.get('role') in roles):
                        intervals.append((t.get('start'),t.get('end') or t.get('start')))
            if not any(a and b and (not lower or b>=lower) and (not upper or a<=upper) for a,b in intervals):
                if role!='recorded' and r['kind']=='episode' and incomplete and not r['event_start']:
                    uncertain=True
                timing_ok=False
                break
        if not timing_ok:continue
        type_mismatches = [k for k in ('kind', 'state') if filters.get(k) and filters[k] != r[k]]
        if type_mismatches and (not collect_context or any(k in filter_basis for k in type_mismatches)):
            continue
        focus=filters.get('time_kind')
        type_hint_mismatch = False
        if focus:
            kinds={'deadline','submission'} if focus=='deadline' else {focus}
            if time_kind not in kinds and not any(f['relation'] in kinds for f in rep['facts']):
                uncertain |= incomplete and r['kind'] == 'episode' and not r['event_start']
                if not collect_context or focus != 'event' or 'time_kind' in filter_basis:
                    continue
                type_hint_mismatch = True
        if not has_source:
            continue
        subjects={f['subject'].casefold() for f in rep['facts']}
        objects={f['object'].casefold() for f in rep['facts']}
        aliases={v.strip().casefold() for v in rep['search_terms']}
        direct=bool(subjects.intersection(terms) or r['memory_id'] in ids or r['id'] in ids)
        named=direct or bool((objects | aliases).intersection(terms))
        matched=named or any(mentions_entity(r['text'],term) for term in terms)
        if filters.get('status') and not any(f['relation']=='status' and f['object']==filters['status'] and not f.get('negated') for f in rep['facts']):
            uncertain |= incomplete
            continue
        # Evaluate conjunctive fact predicates on the same fact before ranking.
        bound={k:filters[k].casefold() for k in ('subject','object','relation')
               if filters.get(k) and (k!='relation' or op!='relation')}
        if collect_context and _source_target_matches(source_entities, r, rep['facts'], aliases):
            # Preserve literal actor/object bindings. A paraphrased predicate is
            # still a business requirement; a model-proposed column spelling is not proof.
            literal = {k: v for k, v in bound.items()
                       if k in ('subject', 'object') and v in filter_basis.get(k, '').casefold()}
            if not literal or any(all(f[k].casefold() == v for k, v in literal.items()) for f in rep['facts']):
                context_ids.append(r['id'])
        if type_mismatches or type_hint_mismatch:
            continue
        if commitment_query:
            if (terms or ids) and not matched:
                continue
            actor=bound['subject']
            target=bound['object']
            records=[f for f in rep['facts'] if f['subject'].casefold()==actor and f['relation']=='commitment']
            if records:
                values={f['object'].casefold() for f in records}
                qualified=all(not any(f.get(k) for k in ('negated','condition','scope'))
                              and f.get('certainty') not in ('tentative','unknown') for f in records)
                if not qualified or len(values)!=1 or not values<={'accepted','pending','declined'}:
                    unresolved_commitments+=1
                    continue
                if target not in values:continue
            else:
                verdict=(commitment_checks or {}).get((actor,target,r['id']))
                if verdict!='match':
                    if verdict!='other':
                        unresolved_commitments+=1
                        if verdict is None and len(unchecked)<12:
                            unchecked.append(r['id'])
                    continue
        elif bound and not any(all(matches_relation(f) if k=='relation' else f[k].casefold()==v
                                   for k,v in bound.items()) for f in rep['facts']):
            uncertain |= incomplete
            continue
        row=dict(r,as_of=instant,matched=matched,direct=direct,named=named,rep=rep)
        scoped.append(row)
        if ids and op in ('lookup','overview') and r['memory_id'] not in ids and r['id'] not in ids:
            scoped.pop()
            continue
        if not terms and not ids or matched:
            candidates.append(row)
        elif incomplete and plan['completeness']=='complete':
            uncertain=True
    if review_scope is not None:
        review_scope.update(r['id'] for r in scoped)
    semantic={}
    structured=[]
    if op in ('lookup','overview') and not historical:
        # Restrict the eligible population before scoring, so excluded hits consume no budget.
        located=[r for r in candidates if r['named']]
        alias_subjects={f['subject'].casefold() for r in located if not r['direct'] and
            any(t in {v.casefold() for v in r['rep']['search_terms']} for t in terms)
            for f in r['rep']['facts'] if f['subject'].casefold() not in terms}
        if alias_subjects and not any(r['direct'] for r in located):
            for r in scoped:
                if r not in located and any(f['subject'].casefold() in alias_subjects for f in r['rep']['facts']):
                    located.append(r)
        if not located and plan['evidence_detail']=='raw' and terms:
            # Legacy entries may only carry a quoted span. Search it only after structured lookup misses.
            for r in scoped:
                if not r['matched'] and any(mentions_entity(q['quote'],t) for q in reps.excerpts(store.db,r['id']) for t in terms):
                    r['matched']=True
                    candidates.append(r)
        outcome['entities']=terms
        outcome['entity_rows']=[r['id'] for r in located]
        localized=limits(located or candidates) if terms or ids else {}
        exact={}
        for row in localized.values():
            matches=[f for f in row['rep']['facts'] if (f.get('relation_id') in field_ids or f['relation'] in fields) and
                     (not terms or f['subject'].casefold() in terms or row['memory_id'] in ids
                      or f['subject'].casefold() in alias_subjects)]
            if matches:
                exact[row['id']]=row
                matched_fact_ids[row['id']]=[{'message_id':f['message_id'],'offset':f['offset']} for f in matches]
        # IDs are authoritative. Names and aliases are localization hints; if the
        # field is unresolved score the full eligible set, including linked facts.
        field_names={f['relation'] for row in exact.values() for f in row['rep']['facts']}
        resolved=bool(fields and set(fields)<=field_names and len(terms)==1 and not alias_subjects
                      and not plan['ambiguities'] and plan['completeness']=='sufficient')
        population=list(localized.values()) if ids or resolved else scoped
        overview=overview_scope(plan,scoped,terms,ids,outcome) if op=='overview' else None
        direct_ids=set()
        if overview is not None:
            population,direct_ids=overview
        allowed={r['id'] for r in population}
        if overview is not None:
            if review_scope is not None:
                review_scope.intersection_update(allowed)
            exact={i:r for i,r in exact.items() if i in allowed}
            localized={i:r for i,r in localized.items() if i in allowed}
        if plan.get('_dual_lookup'):
            ranked,semantic=index.search_pair(query,plan.get('_reformulation'),hybrid,allowed,plan.get('_require_dated',False))
        else:
            ranked,semantic=index.search(query,hybrid=hybrid,previous=previous,
                                         allowed_ids=allowed,require_dated=plan.get('_require_dated',False),preselected_ids=direct_ids)
        by_id=limits(population)
        result_map={r['id']:by_id[r['id']] for r in ranked}
        result_map.update(exact)
        if plan['evidence_detail']=='raw' and overview is None:
            result_map.update(localized)
        if overview is not None:
            result_map.update((i,by_id[i]) for i in direct_ids)
        strengths={r['id']:r['score'] for r in ranked}
        strengths.update({d['id']:d['strength'] for d in semantic.get('distribution',[])})
        result=sorted(result_map.values(),key=lambda r:(r['id'] not in exact,r['id'] not in direct_ids,
                                                       -strengths.get(r['id'],0),r['id']))
        if overview is not None:
            outcome['overview_direct_ids']=[r['id'] for r in result if r['id'] in direct_ids]
        structured=list(exact.values()) if plan['evidence_detail']!='raw' else list(localized.values())
        if overview is not None:
            semantic['overview_direct_count']=len(direct_ids)
            if plan['evidence_detail']=='raw':
                structured=result
        outcome['eligible_count']=len(population)
    elif op=='relation':
        rel=filters.get('relation')
        direction=filters.get('direction','out')
        if (not rel and not unresolved_relation) or direction not in ('in','out') or not terms:
            return unsupported('relation_requires_entity_predicate_direction')
        frontier=set(terms)
        selected={}
        for _ in range(1 if unresolved_relation else min(2,max(1,int(filters.get('depth',1))))):
            following=set()
            for r in scoped:
                for f in r['rep']['facts']:
                    a,b=(f['subject'],f['object']) if direction=='out' else (f['object'],f['subject'])
                    if (unresolved_relation or matches_relation(f)) and a.casefold() in frontier and not f.get('negated'):
                        selected[r['id']]=r
                        following.add(b.casefold())
            frontier=following
        result=list(selected.values())
        uncertain |= any(r['rep']['status']!='ready' for r in scoped)
    else:
        result=candidates
        if op=='list' and (conditions or filters.get('time_kind')):
            result=sorted(result,key=lambda r:(r['event_start'] or '9999',r['id']))
        if op=='history' and result:
            lineage={r['memory_id'] for r in result}
            result=[r for r in scoped if r['memory_id'] in lineage]
    # Search unextracted original messages for explicit details. They have no
    # memory number until extraction; S labels identify the original message.
    raw_only=[]
    if not structured and plan['evidence_detail']=='raw' and op in ('lookup','overview') and not filters and not ids and mode=='current':
        needles=set(terms)|{v.casefold() for v in re.findall(r'[A-Za-z]+[-_]?\d+',query)}
        if needles and all(role=='recorded' for role,_,_ in conditions):
            for msg in store.db.execute("""SELECT * FROM messages WHERE role='user' AND usable=1
                AND NOT EXISTS(SELECT 1 FROM sources WHERE message_id=messages.id) ORDER BY id DESC"""):
                if msg['id']==plan.get('_current_message'):continue
                stamp=datetime.fromisoformat(msg['created_at']).astimezone(LOCAL).date().isoformat()
                if any((a and stamp<a) or (b and stamp>b) for _,a,b in conditions):continue
                if any(mentions_entity(msg['text'],n) for n in needles):
                    raw_only.append(dict(id=-msg['id'],memory_id=None,version=1,kind='source',state='fact',
                                         text=msg['text'],active=1,event_start=None,event_end=None))
        result=raw_only+result
    unready=any(r.get('rep', {}).get('status')!='ready' for r in result)
    all_ids=[r['id'] for r in result]
    if op=='aggregate':
        method=filters.get('function','count')
        if method=='count':
            count=len({r['memory_id'] for r in result})
        elif method=='count_delays':
            matched=limits(result)
            count=0
            for r in result:
                prior=matched.get(r['supersedes'])
                if prior:
                    if r['event_end'] and prior['event_end']:
                        count+=int(r['event_end']>prior['event_end'])
                        if r['event_end']==prior['event_end']:uncertain=True
                    else:uncertain=True
                elif r['supersedes']:uncertain=True
        else:return unsupported('unsupported_aggregate')
        outcome['aggregate']={'function':method,'value':count}
    size=min(100,max(1,int(plan['budget'].get('page_size',24))))
    if op in ('lookup','overview'):
        size=max(1,len(result))
    page=result[cursor:cursor+size]
    if cursor+size<len(result):
        outcome.update(next_cursor=cursor+size,stop_reason='page_limit')
    named_subjects={f['subject'].casefold() for r in candidates for f in r['rep']['facts']
                    if f['relation'] in fields and any(t in [v.casefold() for v in r['rep']['search_terms']] for t in terms)}
    alias_collision=(op in ('lookup','overview') and not historical and not ids and
        (len(named_subjects)>1 and not named_subjects.intersection(terms)
         or len(alias_subjects)>1 and not any(r['direct'] for r in located)))
    only_weak=bool(result) and all(r['id'] in semantic.get('fallback_ids',[]) for r in result) and not structured
    if outcome['answer_status']=='ambiguous' or alias_collision or plan['ambiguities'] or any(isinstance(e,dict) and len(e.get('candidate_ids',[]))>1 for e in plan['entities']):
        outcome['answer_status']='ambiguous'
        outcome['missing_facts'].extend(str(v) for v in (plan['ambiguities'] or ['需要确认实体编号']))
    elif only_weak:
        outcome['missing_facts'].append('只有弱候选，交由本轮相关性筛选核对' if plan.get('_dual_lookup') else '只有弱候选，需要原句核验')
    elif result:
        outcome['answer_status']='found'
    if not result and not commitment_query:
        outcome['missing_facts'].extend(fields or terms or ['未找到匹配的原文'])
    if op in ('lookup','overview','relation') and fields:
        relations={f['relation'] for r in result for f in r.get('rep',{'facts':[]})['facts']
                   if not terms or f['subject'].casefold() in terms or r['id'] in ids
                   or op=='relation' or r['id'] in matched_fact_ids}
        outcome['missing_facts'].extend(k for k in fields if k not in relations and k not in outcome['missing_facts'])
    fact_values={}
    for r in result:
        for f in r.get('rep',{'facts':[]})['facts']:
            if f['relation'] in fields and f['relation'] in ('name','deadline','submission','status','residence','owner'):
                key=(f['subject'],f['relation'],str(f.get('condition')),str(f.get('scope')),str(f.get('time')))
                value = (f['object'],bool(f.get('negated')))
                fact_values.setdefault(key,{}).setdefault(value,set()).add(r['id'])
    if op=='lookup' and not historical and any(len(v)>1 for v in fact_values.values()):
        outcome['answer_status']='conflict'
        outcome['conflict_ids'] = sorted({mid for values in fact_values.values() if len(values)>1
                                          for ids_for_value in values.values() for mid in ids_for_value})
    reasons=outcome['coverage_reasons']
    if plan['completeness']=='complete' or op=='aggregate':
        pending=store.db.execute('''SELECT 1 FROM messages WHERE role='user' AND usable AND id!=?
            AND NOT EXISTS(SELECT 1 FROM sources WHERE message_id=messages.id) LIMIT 1''',
            (plan.get('_current_message',-1),)).fetchone()
        if pending:
            reasons.append('存在未抽取的原始对话，无法确认穷尽')
    if op=='overview' and not fields and semantic.get('exhausted') is False:
        reasons.append('尚未核验主题维度是否齐全')
    if unready and op in ('lookup','overview') and not outcome['missing_facts'] and structured and plan['completeness']=='sufficient':
        unready=any(r['rep']['status']!='ready' for r in structured)
    if unresolved_commitments:
        outcome['commitment_candidates']=unchecked
        reasons.append(f'还有 {unresolved_commitments} 项缺少已核验的当事人承诺状态')
    if uncertain or unready:reasons.append('相关原文的结构化抽取尚不完整')
    if op=='relation' and frontier and filters.get('depth',1)>=2 and any(
            f['relation']==rel and not f.get('negated') and f['subject' if direction=='out' else 'object'].casefold() in frontier
            for r in scoped for f in r['rep']['facts']):
        reasons.append('关系扩展达到深度上限')
    if outcome['next_cursor'] is not None:reasons.append('仍有下一页')
    if semantic and plan['completeness']=='complete':reasons.append('语义召回不能证明已枚举全部匹配项')
    if outcome['missing_facts']:reasons.append('仍有字段或前提需要核验')
    if commitment_query and not result and not reasons:
        outcome['answer_status']='found'
    outcome.update(coverage='partial' if reasons else 'complete',hits=[r['id'] for r in page],
                   matched_count=len(all_ids),matched_facts=matched_fact_ids,exact_ids=[r['id'] for r in structured],
                   selection=semantic.get('selection','structured'),scoring=semantic)
    if unresolved_relation:
        outcome.update(answer_status='unknown',coverage='partial',exact_ids=[],matched_facts={})
        outcome.pop('aggregate',None)
        outcome['missing_facts'].append(raw_relation)
        outcome['coverage_reasons'].append('关系含义未确认，候选需按来源核验')
    if collect_context:
        outcome['source_scope_entities'] = source_entities
        outcome['source_scope_ids'] = context_ids
    return page,outcome

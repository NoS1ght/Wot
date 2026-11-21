"""Validated read-only plans and bounded evidence retrieval for the single-user store."""
import json
import re
from datetime import date, datetime, timezone, timedelta
from . import representations as reps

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

def limits(rows):
    return {r['id']:r for r in rows}

def execute(store,index,plan,query,hybrid,previous,anchor,start=None,end=None,cursor=0):
    op=plan.get('operation')
    outcome=dict(answer_status='unknown',coverage='unknown',missing_facts=[],stop_reason='exhausted',
                 next_cursor=None,coverage_reasons=[],hits=[],operation=op)
    def unsupported(reason):
        outcome.update(answer_status='unsupported',stop_reason=reason)
        return [],outcome
    if op not in OPS:
        return unsupported('unsupported_operation')
    filters=plan['filters']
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
    rows=[dict(r) for r in store.db.execute('SELECT m.* FROM memories m JOIN readable_revisions a ON a.id=m.id ORDER BY m.id')] if historical else store.memories()
    if mode=='as_of':
        if not isinstance(view,dict) or view.get('meaning')!='recorded' or not view.get('at'):
            return unsupported('as_of_requires_recorded_instant')
        dt=datetime.fromisoformat(view['at'])
        cutoff=dt if dt.tzinfo else dt.replace(tzinfo=LOCAL)
        latest={}
        for row in rows:
            if datetime.fromisoformat(row['created_at'])<=cutoff:
                latest[reps.version_info(store.db,row['id'])['memory_id']]=row
        rows=list(latest.values())
    terms=entity_terms(plan)
    ids={i for e in plan['entities'] if isinstance(e,dict) for i in [e.get('id'),*e.get('candidate_ids',[])] if type(i)==int}
    fields=plan['requested_fields']
    candidates=[]
    scoped=[]
    uncertain=False
    matched_fact_ids={}
    for r in rows:
        meta=store.time_details(r)
        rep=reps.representation(store.db,r['id'])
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
                if role=='event' or meta['time_kind'] in roles:
                    intervals.append((r['event_start'],r['event_end']))
                for f in rep['facts']:
                    t=f.get('time')
                    if isinstance(t,dict) and (role=='event' or t.get('role') in roles):
                        intervals.append((t.get('start'),t.get('end') or t.get('start')))
            if not any(a and b and (not lower or b>=lower) and (not upper or a<=upper) for a,b in intervals):
                if role!='recorded' and r['kind']=='episode' and rep['status']!='ready' and not r['event_start']:
                    uncertain=True
                timing_ok=False
                break
        if not timing_ok:continue
        if any(filters.get(k) and filters[k]!=r[k] for k in ('kind','state')):continue
        focus=filters.get('time_kind')
        if focus:
            kinds={'deadline','submission'} if focus=='deadline' else {focus}
            if meta['time_kind'] not in kinds and not any(f['relation'] in kinds for f in rep['facts']):
                continue
        sources=reps.source(store.db,r['id'])
        if not sources:continue
        vi=reps.version_info(store.db,r['id'])
        raw=' '.join(s['text'] if plan['evidence_detail']=='raw' else s['quote'] for s in sources)
        keys=' '.join([r['text'],raw,*rep['search_terms'],*[f['subject']+' '+f['object'] for f in rep['facts']]]).casefold()
        matched=(vi['memory_id'] in ids or r['id'] in ids or any(t in keys for t in terms))
        if filters.get('status') and not any(f['relation']=='status' and f['object']==filters['status'] and not f.get('negated') for f in rep['facts']):
            uncertain |= rep['status']!='ready'
            continue
        row=dict(r,**vi,matched=matched,rep=rep)
        scoped.append(row)
        if not terms and not ids or matched:
            candidates.append(row)
        elif rep['status']!='ready':
            uncertain=True
    semantic={}
    structured=[]
    if op in ('lookup','overview') and not historical:
        # Restrict the eligible population before scoring, so excluded hits consume no budget.
        allowed={r['id'] for r in scoped}
        ranked,semantic=index.search(query,hybrid=hybrid,previous=previous,allowed_ids=allowed)
        specific=bool(terms or ids)
        for r in candidates:
            if specific and (r['id'] in ids or plan['evidence_detail']=='raw' or any(
                    f['relation'] in fields for f in r['rep']['facts'])):
                structured.append(r)
                matched_fact_ids[r['id']]=[{'message_id':f['message_id'],'offset':f['offset'],'quote':f['quote']}
                                           for f in r['rep']['facts'] if f['relation'] in fields]
        selected=limits(structured)
        selected.update((r['id'],r) for r in ranked if r['id'] not in selected)
        result=list(selected.values())
    elif op=='relation':
        rel=filters.get('relation')
        direction=filters.get('direction','out')
        if not rel or direction not in ('in','out') or not terms:
            return unsupported('relation_requires_entity_predicate_direction')
        frontier=set(terms)
        selected={}
        for _ in range(min(2,max(1,int(filters.get('depth',1))))):
            following=set()
            for r in scoped:
                for f in r['rep']['facts']:
                    a,b=(f['subject'],f['object']) if direction=='out' else (f['object'],f['subject'])
                    if f['relation']==rel and a.casefold() in frontier and not f.get('negated'):
                        selected[r['id']]=r
                        following.add(b.casefold())
            frontier=following
        result=list(selected.values())
        uncertain |= any(r['rep']['status']!='ready' for r in scoped)
    else:
        result=candidates
        if op=='history' and result:
            lineage={r['memory_id'] for r in result}
            result=[r for r in scoped if r['memory_id'] in lineage]
    if op!='relation' and filters.get('relation'):
        result=[r for r in result if any(f['relation']==filters['relation'] for f in reps.representation(store.db,r['id'])['facts'])]
    if filters.get('subject') or filters.get('object'):
        result=[r for r in result if any(all(f[k]==filters[k] for k in ('subject','object') if filters.get(k)) for f in reps.representation(store.db,r['id'])['facts'])]
    # Search unextracted original messages for explicit details. They have no
    # memory number until extraction; S labels identify the original message.
    raw_only=[]
    if plan['evidence_detail']=='raw' and op in ('lookup','overview') and not filters and not ids and mode=='current':
        needles=set(terms)|{v.casefold() for v in re.findall(r'[A-Za-z]+[-_]?\d+',query)}
        if needles and all(role=='recorded' for role,_,_ in conditions):
            for msg in store.db.execute("""SELECT * FROM messages WHERE role='user' AND usable=1
                AND NOT EXISTS(SELECT 1 FROM sources WHERE message_id=messages.id) ORDER BY id DESC"""):
                if msg['id']==plan.get('_current_message'):continue
                stamp=datetime.fromisoformat(msg['created_at']).astimezone(LOCAL).date().isoformat()
                if any((a and stamp<a) or (b and stamp>b) for _,a,b in conditions):continue
                if any(n in msg['text'].casefold() for n in needles):
                    raw_only.append(dict(id=-msg['id'],memory_id=None,version=1,kind='source',state='fact',
                                         text=msg['text'],active=1,event_start=None,event_end=None))
        result=raw_only+result
    unready=any(reps.representation(store.db,r['id'])['status']!='ready' for r in result)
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
    page=result[cursor:cursor+size]
    if cursor+size<len(result):
        outcome.update(next_cursor=cursor+size,stop_reason='page_limit')
    named_subjects={f['subject'].casefold() for r in candidates for f in r['rep']['facts']
                    if f['relation'] in fields and any(t in [v.casefold() for v in r['rep']['search_terms']] for t in terms)}
    alias_collision=op=='lookup' and len(named_subjects)>1 and not ids and not named_subjects.intersection(terms)
    only_weak=bool(result) and all(r['id'] in semantic.get('fallback_ids',[]) for r in result) and not structured
    if alias_collision or plan['ambiguities'] or any(isinstance(e,dict) and len(e.get('candidate_ids',[]))>1 for e in plan['entities']):
        outcome['answer_status']='ambiguous'
        outcome['missing_facts'].extend(str(v) for v in (plan['ambiguities'] or ['需要确认实体编号']))
    elif only_weak:
        outcome['missing_facts'].append('只有弱候选，需要原句核验')
    elif result:
        outcome['answer_status']='found'
    if not result:
        outcome['missing_facts'].extend(fields or terms or ['未找到匹配的原文'])
    if op in ('lookup','relation') and fields:
        relations={f['relation'] for r in result for f in reps.representation(store.db,r['id'])['facts']}
        outcome['missing_facts'].extend(k for k in fields if k not in relations and k not in outcome['missing_facts'])
    fact_values={}
    for r in result:
        for f in reps.representation(store.db,r['id'])['facts']:
            if f['relation'] in fields and f['relation'] in ('name','deadline','submission','status','residence','owner'):
                key=(f['subject'],f['relation'],str(f.get('condition')),str(f.get('scope')),str(f.get('time')))
                fact_values.setdefault(key,set()).add((f['object'],bool(f.get('negated'))))
    if op=='lookup' and any(len(v)>1 for v in fact_values.values()):
        outcome['answer_status']='conflict'
    reasons=outcome['coverage_reasons']
    if plan['completeness']=='complete':
        for msg in store.db.execute("SELECT id,text FROM messages WHERE role='user' AND usable=1 AND NOT EXISTS(SELECT 1 FROM sources WHERE message_id=messages.id)"):
            if msg['id']==plan.get('_current_message'):continue
            if not terms or any(t in msg['text'].casefold() for t in terms):
                reasons.append('存在未抽取的原始对话，无法确认穷尽')
                break
    if uncertain or unready:reasons.append('相关原文的结构化抽取尚不完整')
    if outcome['next_cursor'] is not None:reasons.append('仍有下一页')
    if semantic and plan['completeness']=='complete':reasons.append('语义召回不能证明已枚举全部匹配项')
    if outcome['missing_facts']:reasons.append('仍有字段或前提需要核验')
    outcome.update(coverage='partial' if reasons else 'complete',hits=[r['id'] for r in page],
                   matched_count=len(all_ids),matched_facts=matched_fact_ids,exact_ids=[r['id'] for r in structured],
                   selection=semantic.get('selection','structured'),scoring=semantic)
    return page,outcome

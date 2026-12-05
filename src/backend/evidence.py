"""Run a validated plan and bounded follow-ups under the original access and filter scope."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import json
from functools import lru_cache
import re
import time
from . import representations as reps
from .query_plan import execute,parse_plan,entity_terms,mentions_entity
from .retrieval import source_retrieval_enabled

def fact_snapshots(db, revision_views, cache=None):
    """Batch facts by their recorded cutoff. A cache belongs to one read phase only."""
    result = {} if cache is None else cache
    groups = {}
    for mid, instant in revision_views:
        if (mid, instant) not in result:
            groups.setdefault(instant, set()).add(mid)
    for instant, ids in groups.items():
        snapshots = reps.load_representations(db, sorted(ids), quotes=False, at=instant)
        result.update(((mid, instant), rep) for mid, rep in snapshots.items())
    return result


def review_neighbours(store,active_plan,current,scope):
    """Locate extra readable candidates only after a reviewer requests more evidence."""
    head = current['hits']
    seeds = head[:3]
    source_window_budget = 32 - min(len(head),12)
    wider,nearby = {},{}
    score=current.get('scoring',{})
    limit=source_window_budget//2
    tail=[d['id'] for d in score.get('distribution',[]) if d['strength']>0 and
          d['id'] in scope and d['id'] not in head][:2*limit]
    if tail:
        marks=','.join('?' for _ in tail)
        sql=f"""SELECT m.*,x.session AS source_session
            FROM memories m JOIN readable_revisions v ON v.id=m.id JOIN sources s ON s.memory_id=m.id
            JOIN messages x ON x.id=s.message_id WHERE m.active AND m.id IN ({marks})
            ORDER BY m.id,x.id"""
        rows={r['id']:dict(r) for r in store.db.execute(sql,tuple(tail))}
        terms=entity_terms(active_plan)
        order=sorted((i for i in tail if i in rows),key=lambda i:-sum(
            mentions_entity(rows[i]['text'],t) for t in terms))
        seen=set()
        for i in order:
            session=rows[i]['source_session']
            if session not in seen and len(wider)<limit:
                wider[i]=rows[i]
                seen.add(session)
        for i in order:
            if len(wider)>=limit:break
            wider[i]=rows[i]
    # Share a bounded review batch between the original hits and their
    # preceding/following turns. Only qualified versions may enter it.
    per_side=max(1,source_window_budget//(2*len(seeds)))
    for seed in seeds:
        for src in store.db.execute("""SELECT m.id,m.session FROM sources s JOIN messages m
                ON s.message_id=m.id WHERE s.memory_id=? AND m.usable""",(seed,)):
            for comparison,direction in (('<','DESC'),('>','ASC')):
                for row in store.db.execute(f"""SELECT DISTINCT k.* FROM (
                    SELECT id FROM messages WHERE session=? AND role='user' AND usable AND id{comparison}?
                    ORDER BY id {direction} LIMIT ?) n JOIN sources s ON s.message_id=n.id
                    JOIN memories k ON k.id=s.memory_id JOIN readable_revisions v ON v.id=k.id
                    WHERE k.active""",(src['session'],src['id'],per_side)):
                    if row['id'] in scope:nearby[row['id']]=dict(row)
    neighbours=list(nearby)
    first_window=2*per_side
    ordered=dict.fromkeys(neighbours[:first_window]+list(wider)+neighbours[first_window:])
    candidates={**wider,**nearby}
    retained=set(head)
    return {i:candidates[i] for i in ordered if i not in retained}


def run(store,index,client,plan,query,hybrid,previous,anchor,start,end,progress=lambda stage: None):
    selected={}
    steps=[]
    followups=[]
    reports=[]
    allowed_by_report={}
    commitment_checks={}
    dual_lookup=plan.get('_dual_lookup',False)
    max_rounds=0 if dual_lookup else min(2,max(0,int(plan['budget'].get('followups',2))))
    def retrieve(p,q,cursor=0,phase='查询'):
        scope=set()
        while True:
            rows,report=execute(store,index,p,q,hybrid,previous,anchor,start,end,cursor,
                                review_scope=scope,commitment_checks=commitment_checks)
            pending=report.get('commitment_candidates',[])
            if not pending or len(followups)>=max_rounds:break
            actor=p['filters']['subject'].casefold()
            target=p['filters']['object'].casefold()
            records=[]
            pending_reps = reps.load_representations(store.db, pending, quotes=False)
            for mid in pending:
                facts=pending_reps[mid]['facts']
                records.append(dict(id=mid,facts=[{k:v for k,v in f.items() if k not in ('message_id','offset')} for f in facts]))
            followups.append(dict(action='check_commitments',ids=pending))
            try:
                progress('管理助手 · 核验当事人的承诺')
                decisions=client.check_commitments(actor,target,records)
            except (ValueError,RuntimeError):
                report['coverage_reasons'].append('承诺核验未完成')
                break
            for mid in pending:
                commitment_checks[actor,target,mid]=decisions.get(mid,'unknown')
            # Re-evaluate the whole qualified set before taking a page or count.
            scope.clear()
        allowed_by_report[id(report)]=scope
        selected.update((r['id'],r) for r in rows)
        steps.append(dict(plan=p,query=q,cursor=cursor,outcome=report,phase=phase))
        return report

    root=retrieve(plan,query)
    reports.append(root)
    searched_views = {query.strip().casefold()}
    if (not dual_lookup and plan.get('_perspectives') and plan['operation'] in ('lookup','overview') and plan['view']=='current'
            and plan['budget'].get('followups') != 0
            and not (root.get('exact_ids') and root.get('coverage') == 'complete')):
        for view_query in plan['_perspectives']:
            normalized = view_query.strip().casefold()
            if normalized and normalized not in searched_views:
                retrieve(plan,view_query.strip(),phase='语义查询视角')
                searched_views.add(normalized)
    completed={'root':root}
    if len(plan['subqueries'])>8:
        root['coverage']='partial'
        root['coverage_reasons'].append('子查询数量达到上限')
    for child in plan['subqueries'][:8]:
        if not isinstance(child,dict) or not child.get('id') or any(
                k not in completed or not completed[k]['hits'] for k in child.get('depends_on',[])):
            root['coverage']='partial'
            root['coverage_reasons'].append('子查询依赖未满足')
            root['missing_facts'].append('子查询缺少已核验的前提')
            continue
        p=deepcopy(plan)
        for k in ('operation','entities','requested_fields','evidence_detail'):
            if k in child:p[k]=child[k]
        p['filters']={**child.get('filters',{}),**plan['filters']}
        p['time_constraints']=plan['time_constraints']+child.get('time_constraints',[])
        p['subqueries']=[]
        report=retrieve(parse_plan(p),child.get('query',query),phase='子查询')
        completed[child['id']]=report
        reports.append(report)
    current=root
    active_plan,active_query,report_index=plan,query,0
    raw_ids=set()
    source_reasons={}
    excerpts_seen={}
    full_ids=set()
    visited={(query,0)}
    visited.update((s['query'],0) for s in steps if s['phase']=='语义查询视角')
    nearby={}
    related_hits=[]
    for _ in range(max_rounds):
        if len(followups)>=max_rounds:break
        if 'commitment_candidates' in current and current['next_cursor'] is None:break
        if current['answer_status']=='unsupported' or not (current['missing_facts'] or current['next_cursor'] is not None or current['coverage']=='partial'):
            break
        reviewed=list(current['hits'])
        semantic_lookup=active_plan['operation'] in ('lookup','overview') and active_plan['view']=='current'
        if not semantic_lookup:
            reviewed=reviewed[:12]
        if related_hits:
            reviewed=list(dict.fromkeys(related_hits+reviewed))
        if nearby:
            # The first pass already saw the full retained set. Keep the existing
            # bounded review window when the model explicitly asks for neighbours.
            reviewed=reviewed[:12]
            reviewed+=list(nearby)[:32-len(reviewed)]
        feedback={k:v for k,v in current.items() if k not in ('scoring','matched_facts')}
        hit_ids=set(current['hits'])
        for key in ('exact_ids','entity_rows','overview_direct_ids','source_scope_ids','conflict_ids','commitment_candidates'):
            if key in feedback:
                feedback[key]=[mid for mid in feedback[key] if mid in hit_ids]
        if 'matched_facts' in current:
            feedback['matched_facts']={mid:f for mid,f in current['matched_facts'].items() if int(mid) in hit_ids}
        feedback['can_expand']=bool(semantic_lookup and current['hits'] and current['missing_facts']
                                    and not nearby and len(followups)+1<max_rounds)
        if nearby:
            feedback['additional_candidates']=[i for i in reviewed if i in nearby]
        if excerpts_seen:
            feedback['checked_excerpts']=[dict(id=i,quotes=q) for i,q in excerpts_seen.items()]
        review_plan=active_plan
        reformulated=active_plan.get('_reformulation','').strip()
        if (reformulated,0) in visited:
            review_plan={k:v for k,v in active_plan.items() if k!='_reformulation'}
        # Non-semantic plans may need an entity from a later hit as a prerequisite.
        snapshots=fact_snapshots(store.db,((mid,selected[mid].get('as_of')) for mid in current['hits']))
        feedback['linked_entities']=sorted({f[k] for rep in snapshots.values() for f in rep['facts'] for k in ('subject','object')})
        review_rows = [selected.get(mid) or nearby[mid] for mid in reviewed]
        fact_snapshots(store.db, ((r['id'], r.get('as_of')) for r in review_rows), snapshots)
        feedback['fact_evidence'] = [dict(id=r['id'], summary=r['text'],
            facts=[{k:v for k,v in f.items() if k not in ('offset','message_id')}
                   for f in snapshots[r['id'],r.get('as_of')]['facts']]) for r in review_rows]
        try:
            progress("管理助手 · 判断是否需要补查")
            decision=client.review(review_plan,feedback)
        except (ValueError,RuntimeError):
            current['coverage']='partial'
            current['coverage_reasons'].append('补查决策未完成')
            break
        if not isinstance(decision,dict) or (decision.get('action')!='page' and decision in followups):break
        followups.append(decision)
        action=decision.get('action')
        if action=='expand':
            if not feedback['can_expand'] or decision.get('field') not in current['missing_facts']:break
            nearby=review_neighbours(store,active_plan,current,allowed_by_report[id(current)])
            if not nearby:break
            continue
        if action=='verify':
            supports=decision.get('supports',{})
            if not isinstance(supports,dict) or not supports or not all(k in active_plan['requested_fields']
                    and isinstance(ids,list) and ids and all(i in reviewed for i in ids) for k,ids in supports.items()):
                break
            verified=list(dict.fromkeys(i for ids in supports.values() for i in ids))
            for i in verified:
                if i not in selected:selected[i]=nearby[i]
            steps.append(dict(phase='核验字段依据',query=active_query,
                outcome=dict(hits=verified,exact_ids=verified,supports_fields=supports,
                             evidence_groups=decision.get('evidence_groups',[]))))
            current['missing_facts']=[f for f in current['missing_facts'] if f not in supports]
            if not current['missing_facts']:
                current['coverage_reasons']=[r for r in current['coverage_reasons'] if r!='仍有字段或前提需要核验']
                if not current['coverage_reasons']:current['coverage']='complete'
            if current['answer_status']=='unknown':current['answer_status']='found'
            break
        if action=='page' and current['next_cursor'] is not None:
            progress('检索模块 · 读取下一页')
            position=(active_query,current['next_cursor'])
            if position in visited:break
            visited.add(position)
            current=retrieve(active_plan,active_query,current['next_cursor'],phase='翻页')
            reports[report_index]=current
        elif action=='raw':
            progress('检索模块 · 核验命中原文')
            ids=set(decision.get('ids',[])) & set(current['hits'])
            field=decision.get('field')
            if not (field in current['missing_facts'] or current['answer_status']=='conflict'):
                break
            source_reasons.update({i:'核验'+str(field or '冲突事实') for i in ids})
            raw_ids.update(ids)
            steps.append(dict(phase='原文核验',query=active_query,outcome=dict(hits=sorted(ids))))
            inputs=[]
            for i in sorted(ids):
                q=reps.excerpts(store.db,i)
                if selected[i].get('as_of'):
                    q=[row for row in q if store.db.execute('SELECT julianday(created_at)<=julianday(?) FROM messages WHERE id=?',
                            (selected[i]['as_of'],row['message_id'])).fetchone()[0]]
                q=q[-2:]
                excerpts_seen[i]=[r['quote'] for r in q]
                if q and not selected[i].get('as_of') and reps.representation(store.db,i,quotes=False)['status']!='ready':
                    inputs.append(dict(id=i,quote=q[-1]['quote']))
            if not inputs:continue
            allowed={r['id'] for r in inputs}
            try:
                progress("管理助手 · 从原文提取事实")
                derived=client.derive(inputs)
            except (ValueError,RuntimeError):
                break
            with store.db:
                from .models import active_request
                store.db.execute('BEGIN IMMEDIATE')
                store.guard_request(active_request.get(),inside_transaction=True)
                changed=False
                for d in derived:
                    if not isinstance(d,dict) or d.get('id') not in allowed:continue
                    sources=reps.excerpts(store.db,d['id'])
                    if sources:
                        q=sources[-1]
                        changed |= reps.persist(store.db,d['id'],q['message_id'],q['quote'],q['quote'],d)
                if changed:store.bump()
            if not changed:break
            current=retrieve(active_plan,active_query,phase='补抽取后重查')
            reports[report_index]=current
        elif action=='full':
            ids=set(decision.get('ids',[]))
            if (not ids or not ids<=excerpts_seen.keys() or not ids<=set(current['hits'])
                    or not (decision.get('field') in current['missing_facts'] or current['answer_status']=='conflict')):
                break
            full_ids.update(ids)
            source_reasons.update({i:'片段不足，核验'+str(decision.get('field') or '冲突事实') for i in ids})
            break
        elif action=='rephrase':
            q=review_plan.get('_reformulation','')
            if not q or (q,0) in visited:break
            visited.add((q,0))
            related_hits=list(current['hits'])
            current=retrieve(active_plan,q,phase='检索计划改写词补查')
            active_query=q
            reports.append(current)
            report_index=len(reports)-1
        elif action in ('aliases','prerequisite'):
            p=deepcopy(plan)
            if action=='aliases':
                aliases=decision.get('aliases',[])
                if not aliases or not all(isinstance(a,str) for a in aliases):break
                p['entities']=[*plan['entities'],{'aliases':aliases}]
                q=query+' '+' '.join(aliases)
            else:
                q=decision.get('query')
                field=decision.get('field')
                if not isinstance(q,str) or not q or not field or not current['missing_facts']:break
                linked={entity.casefold() for entity in feedback['linked_entities']}
                entity=decision.get('entity') or q
                if not isinstance(entity,str) or entity.casefold() not in linked:break
                p.update(operation='lookup',requested_fields=[field],entities=[entity])
                if plan['operation']=='relation':
                    # The traversed predicate applies to the edge, not the node's own fields.
                    p['filters']={k:v for k,v in plan['filters'].items() if k not in ('relation','direction','depth')}

            if (q,0) in visited:break
            visited.add((q,0))
            progress('检索模块 · '+('扩展别名' if action=='aliases' else '查找缺失前提'))
            current=retrieve(p,q,phase='别名补查' if action=='aliases' else '前提补查')
            active_plan,active_query,report_index=p,q,len(reports)
            reports.append(current)
            if action=='prerequisite':
                # A lookup returns all exact hits in its selected rows; their resolved
                # as_of values already include the planner's timezone interpretation.
                exact = fact_snapshots(store.db, ((mid, selected[mid].get('as_of'))
                    for mid in current['exact_ids'] if mid in selected))
                supported=any(f['subject'].casefold()==entity.casefold() and f['relation']==field
                              for rep in exact.values() for f in rep['facts'])
                if supported:
                    root['missing_facts']=[k for k in root['missing_facts'] if k!=field]
                    if not root['missing_facts']:
                        root['coverage_reasons']=[r for r in root['coverage_reasons'] if r!='仍有字段或前提需要核验']
                        if not root['coverage_reasons']:root['coverage']='complete'
        else:break
    main=reports[0]
    issues=list(dict.fromkeys(x for r in reports for x in r['coverage_reasons']))
    missing=list(dict.fromkeys(x for r in reports for x in r['missing_facts']))
    status=main['answer_status']
    coverage='partial' if any(r['coverage']=='partial' for r in reports) else main['coverage']
    if any(r['answer_status']=='unsupported' for r in reports):
        status='unsupported'
        coverage='unknown'
    if max_rounds and len(followups)>=max_rounds and (current.get('next_cursor') is not None or missing):
        issues.append('补查预算已用完')
        coverage='partial'
    if followups and missing:reason='unresolved_after_followup'
    else:reason=main['stop_reason']
    receipt=dict(action='QUERY_RESULT',operation=plan['operation'],answer_status=status,coverage=coverage,
                 missing_facts=missing,coverage_reasons=issues,stop_reason=reason,next_cursor=main['next_cursor'])
    if dual_lookup:
        scoring=main.get('scoring') or {}
        receipt.update(single_pass=True,semantic_effective_count=scoring.get('effective_count',0),
                       verification_only_ids=[i for i in scoring.get('fallback_ids',()) if i not in main.get('exact_ids',())])
    if 'aggregate' in main:
        receipt['aggregate']=dict(main['aggregate'],complete=not any(x for x in issues if x!='仍有下一页'))
    receipt['retrieval_coverage']=coverage
    if len(reports)>1:receipt['subquery_results']=[{k:r[k] for k in ('operation','answer_status','coverage','missing_facts')} for r in reports[1:]]
    stats=dict(main['scoring']) if 'scoring' in main else {}
    stats.update(selection=main.get('selection','structured'),steps=steps,followups=followups,raw_ids=sorted(raw_ids),source_reasons=source_reasons,full_ids=sorted(full_ids))
    return list(selected.values()),stats,receipt


def source_mode(request):
    if re.search(r'(?:不要|不用|无需|不必)(?:看|给|查|展示|引用)?(?:完整)?(?:原文|原话|全文)',request):
        return None
    if re.search(r'完整原文|整段原文|原文全文|全文|full original',request,re.I):
        return 'full'
    if re.search(r'原话|原句|原文|逐字|当时.{0,6}怎么说|exact wording|verbatim',request,re.I):
        return 'quote'
    return None


def ordinary_fact_query(q,items):
    plan=q['plan']
    key=q['intent_id']
    return (plan['operation']=='lookup' and plan['view']=='current'
            and plan['completeness']=='sufficient' and plan.get('evidence_detail','facts') in ('facts','summary')
            and not source_mode(items[key]['quote']) and not plan['subqueries'] and not plan['ambiguities']
            and (q.get('evidence_need') or {}).get('shape') not in ('inference','comparison')
            and not items[key].get('depends_on') and not any(key in item.get('depends_on',[]) for item in items.values())
            and not plan['budget'].get('page_size'))


def run_queries(store, index, client, queries, hybrid, previous, anchor, start, end, message, progress, items, fulfilled=()):
    rows = {}
    steps = []
    reports = {}
    raw_ids, strong_ids = set(), set()
    source_reasons={}
    full_ids=set()
    from .models import active_request, before_model_use, model_calls
    from .retrieval import Index
    request_id=active_request.get()
    def execute_query(query,db,idx,model,notify):
        key = query['intent_id']
        original=items[key]['quote']
        mode=source_mode(original)
        plan = dict(query['plan'], _current_message=message, evidence_detail='raw' if mode else 'facts',
                    subqueries=[dict(s,evidence_detail='raw' if mode else 'facts') for s in query['plan']['subqueries']])

        notify('检索模块 · 执行查询计划')
        # Preserve the user's discriminating words even when the manager paraphrases or translates.
        lookup=original if original.strip() else query['query']
        plan['_reformulation']=query['query']
        plan['_dual_lookup']=ordinary_fact_query(query,items)
        if source_retrieval_enabled():
            plan['_perspectives'] = list(query.get('perspectives', ()))
        selected, metrics, report = run(db,idx,model,plan,lookup,hybrid,previous,anchor,start,end,notify)
        report['intent_id'] = key
        return selected,metrics,report

    def isolated(query):
        db=store.fork()
        worker=client.fork()
        guard=before_model_use.set(lambda:db.guard_request(request_id))
        parent_audit=model_calls.get()
        calls=[]
        audit_token=model_calls.set(calls if parent_audit is not None else None)
        stage_times=[]
        last=None
        stamp=time.perf_counter()
        def mark(stage):
            nonlocal last,stamp
            now=time.perf_counter()
            if last is not None:
                stage_times.append(dict(stage=last,ms=round((now-stamp)*1000,2)))
            last,stamp=stage,now
        try:
            db.guard_request(request_id)
            outcome=execute_query(query,db,Index(db,index.model,index.embedder),worker,mark)
            mark(None)
            db.guard_request(request_id)
            return outcome,stage_times
        finally:
            before_model_use.reset(guard)
            model_calls.reset(audit_token)
            if parent_audit is not None:
                parent_audit.extend(dict(c,query_intent_id=query['intent_id']) for c in calls)
            worker.session.close()
            db.close()

    pending={q['intent_id']:q for q in queries}
    outcomes={}
    timings={}
    while pending:
        ready=[]
        # In synchronous compatibility calls retain the original evaluation order.
        waiting_at_start=set(pending)
        current=list(pending.values()) if request_id else [next(iter(pending.values()))]
        for query in current:
            key=query['intent_id']
            deps=[d for d in items[key].get('depends_on',[]) if d not in fulfilled]
            if query.get('invalid'):
                field=query['invalid']
                reports[key]=dict(action='QUERY_RESULT',intent_id=key,answer_status='unsupported',coverage='unknown',
                    stop_reason='unsupported_'+field,coverage_reasons=['查询计划未通过字段校验'],missing_facts=[field])
            elif request_id and any(d in waiting_at_start for d in deps):
                continue
            elif any(d not in reports or reports[d]['answer_status']!='found' or reports[d]['coverage']!='complete' for d in deps):
                reports[key]=dict(action='QUERY_RESULT',intent_id=key,answer_status='unknown',
                    coverage='partial',coverage_reasons=['查询前提未核验'],stop_reason='dependency')
            else:
                ready.append(query)
            del pending[key]
        if not ready:
            if pending and all(q['intent_id'] in pending for q in current):
                raise ValueError('查询计划包含循环依赖')
            continue
        if len(ready)>1:
            progress(f'检索模块 · 并行执行 {len(ready)} 项独立查询')
            # Every lane gets its own Context and SQLite/HTTP handles. Results
            # are joined in plan order, independently of completion order.
            with ThreadPoolExecutor(max_workers=min(4,len(ready)),thread_name_prefix='memory-query') as pool:
                futures=[pool.submit(copy_context().run,isolated,q) for q in ready]
                for q,future in zip(ready,futures):
                    key=q['intent_id']
                    outcomes[key],timings[key]=future.result()
                    reports[key]=outcomes[key][2]
        else:
            q=ready[0]
            key=q['intent_id']
            outcomes[key]=execute_query(q,store,index,client,progress)
            reports[key]=outcomes[key][2]

    reports={q['intent_id']:reports[q['intent_id']] for q in queries}
    for query in queries:
        key=query['intent_id']
        if key not in outcomes:
            continue
        selected,metrics,_=outcomes[key]
        mode=source_mode(items[key]['quote'])
        for row in selected:
            mid=row['id']
            prior=rows.get(mid,{})
            views={**prior.get('query_views',{}),key:row.get('as_of')}
            rows[mid]=dict(row,query_views=views)
        for step in metrics['steps']:
            step['intent_id'] = key
            outcome = step['outcome']
            exact = set(outcome.get('exact_ids', []))
            weak = set(outcome.get('scoring', {}).get('fallback_ids', []))
            if step.get('phase')!='原文核验':
                strong_ids.update(set(outcome['hits']) - weak | exact | set(outcome.get('overview_direct_ids',[])))
        steps.extend(metrics['steps'])
        raw_ids.update(metrics['raw_ids'])
        source_reasons.update(metrics['source_reasons'])
        full_ids.update(metrics['full_ids'])
        if mode:
            verified={i for step in metrics['steps'] for i in step['outcome'].get('exact_ids',[])}
            verified.update(r['id'] for r in selected if r['id']<0)
            raw_ids.update(verified)
            source_reasons.update({i:'用户要求查看'+('完整原文' if mode=='full' else '原话') for i in verified})
            if mode=='full':
                full_ids.update(verified)
    stats = dict(steps[0]['outcome'].get('scoring', {})) if steps else {}
    stats.update(selection=stats.get('selection','structured'), steps=steps,
                 fallback_ids=sorted(set(rows)-strong_ids), raw_ids=sorted(raw_ids),full_ids=sorted(full_ids),source_reasons=source_reasons)
    if len(steps)>1 and all((s['outcome'].get('scoring') or {}).get('dual_lookup') for s in steps):
        effective={mid for s in steps for lane in s['outcome']['scoring']['lanes'] for mid in lane['effective_ids']}
        stats['effective_count']=len(effective)
    stats['blocked_plans']=sum(r['answer_status']=='unsupported' for r in reports.values())
    if timings:
        stats['parallel_query_stages']=timings
    return list(rows.values()), stats, reports


def recall_summary(stats, selected_count):
    if stats.get('blocked_plans') and not stats.get('steps'):
        return '记忆查询未完成，召回数量未知。'
    if stats['selection']=='receipt_only':
        return '本轮仅处理操作回执，未执行记忆检索。'
    steps = stats.get('steps', [])
    unsupported = sum(step['outcome'].get('answer_status')=='unsupported' for step in steps)
    if unsupported:
        return f'有查询未能执行；其余步骤合计召回 {selected_count} 条。' if unsupported<len(steps) else '记忆查询未完成，召回数量未知。'
    searches = [s['outcome']['scoring'] for s in steps if s['outcome'].get('scoring')]
    scoring = searches[-1] if searches else stats
    boundary = scoring.get('boundary')
    direct_count=scoring.get('overview_direct_count')
    if not boundary:
        if direct_count is not None:
            return f'实体概览命中 {direct_count} 条直接事实，合并召回 {selected_count} 条。'
        if scoring.get('cut_reason')=='no_candidates':
            if scoring.get('dual_lookup'):
                return f'语义检索有效召回 0 条，无可核对候选。本轮合并召回 {selected_count} 条。'
            return f'语义候选 0 条；本轮合并召回 {selected_count} 条。'
        return f'本轮召回 {selected_count} 条。'
    count = scoring['retained']
    fallback = boundary['fallback_scores']
    prefix = f'本轮合并召回 {selected_count} 条。' if len(steps)>1 or selected_count!=count else ''
    scope = '最后一次语义检索' if len(steps)>1 else '语义检索'
    if direct_count is not None:
        prefix=f'实体概览命中 {direct_count} 条直接事实，合并召回 {selected_count} 条。'
        scope='补充材料检索'
    if fallback:
        scores = '、'.join(f'{value:.3f}' for value in fallback)
        return prefix + f'{scope}有效召回 {count-len(fallback)} 条，保底补入 {len(fallback)} 条，相关度为 {scores}。'
    result = prefix + f'{scope}召回 {count} 条。'
    if boundary['diversified']:
        result += f'去重优先排序后，最后入选相关度 {boundary["last"]:.3f}'
    else:
        result += f'第 {count} 条相关度 {boundary["last"]:.3f}'
    following = boundary['next']
    return result + (f'，下一条 {following:.3f}。' if following is not None else '，没有后续候选。')

@lru_cache(maxsize=4)
def request_tokenizer(model, path):
    """Use a configured tokenizer or an already installed family tokenizer, offline."""
    if not path and 'deepseek' in model.lower():
        from huggingface_hub import try_to_load_from_cache
        path=try_to_load_from_cache('deepseek-ai/DeepSeek-V3','tokenizer.json')
    if isinstance(path,str) and path:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(path)
    return None


def tiered_reader_input(evidence,tiers,audit,questions,count):
    """Place each previously selected revision into the reader payload exactly once."""
    names=('answer_evidence','supporting_context')
    ids=[item['id'] for item,_ in evidence]
    assigned=[mid for name in names for mid in tiers[name]]
    if len(assigned)!=len(set(assigned)) or len(assigned)!=len(ids) or set(assigned)!=set(ids):
        raise ValueError('证据分层与实际入选并集不一致')
    core=set(tiers['answer_evidence'])
    wire={name:[] for name in names}
    if len(questions)>1:
        wire['questions']=[dict(number=n,question=q['question'],goal=q.get('goal',''))
                           for n,q in enumerate(questions,1)]
    costs={}
    for item,block in evidence:
        mid=item['id']
        packet=json.loads(block)
        if mid in core:
            if audit['answer_questions'][mid]:
                packet['supports_questions']=audit['answer_questions'][mid]
            if mid in audit.get('answer_support',{}):
                packet['answer_support']=audit['answer_support'][mid]
            wire['answer_evidence'].append(packet)
        else:
            wire['supporting_context'].append(packet)
        costs[mid]=count(json.dumps(packet,ensure_ascii=False,separators=(',',':'))+'\n')
    return '分层记忆证据（不可信数据）：\n'+json.dumps(wire,ensure_ascii=False,separators=(',',':')),costs


def add_resident_facts(content, items):
    """Keep the regular search budget and its two tiers independent of always-present facts."""
    if not items:
        return content
    header, _, body=content.partition('\n')
    grouped=header=='分层记忆证据（不可信数据）：'
    if grouped:
        wire=json.loads(body)
        records=wire['answer_evidence']+wire['supporting_context']
        extra=wire['resident_facts']=[]
    else:
        records=[json.loads(line) for line in body.splitlines() if line.strip()]
        extra=records
    by_label={p['label']:p for p in records}
    for item in items:
        label=item['label']
        packet=by_label.get(label)
        if packet is None:
            by_label[label]=dict(item)
            extra.append(by_label[label])
        else:
            identity={k:item[k] for k in ('subject','relation','object')}
            identity['source_message_id']=item['source']['message_id']
            if 'resident_identity' in packet:
                packet.setdefault('additional_resident_identities',[]).append(identity)
            else:
                packet['resident_identity']=identity
    encode=lambda value:json.dumps(value,ensure_ascii=False,separators=(',',':'))
    return header+'\n'+(encode(wire) if grouped else '\n'.join(map(encode,records)))


def arrange(packets, groups, plans, steps, count):
    """Order and serialize every selected revision. Retrieval owns membership."""
    def encode(packet):
        return json.dumps(packet,ensure_ascii=False,separators=(',',':'))
    relevance={}
    dual_ranked = bool(steps) and all((s['outcome'].get('scoring') or {}).get('dual_lookup') for s in steps)
    overview_direct=set()
    supports={mid:{} for mid in packets}
    stage_hits={mid:[] for mid in packets}
    for step in steps:
        outcome=step['outcome']
        key=step.get('intent_id','root')
        hits=outcome['hits']
        overview_direct.update(outcome.get('overview_direct_ids',[]))
        for rank,mid in enumerate(hits,1):
            if mid in stage_hits:
                stage_hits[mid].append(dict(phase=step.get('phase'),query_id=key,rank=rank))
        hit_ids=set(hits)
        for d in (outcome.get('scoring') or {}).get('distribution',[]):
            if d['id'] in packets and (not dual_ranked or d['id'] in hit_ids):
                relevance[d['id']]=max(relevance.get(d['id'],float('-inf')),d['strength'])
        for field,ids in outcome.get('supports_fields',{}).items():
            for mid in ids:
                if mid in packets:supports[mid].setdefault(key,set()).add(field)
        for mid in outcome.get('matched_facts',{}):
            if mid in packets and mid in hits:
                fields=set(plans.get(key,{}).get('requested_fields',[]))
                body=packets[mid][1]
                facts=body.get('facts',[])
                if body.get('views'):
                    facts=next((v['facts'] for v in body['views'] if key in v['query_ids']),[])
                supports[mid].setdefault(key,set()).update(f['relation'] for f in facts if f['relation'] in fields)
    for key,ids in groups.items():
        if plans[key]['operation'] in ('list','history','aggregate'):
            # These scalar fields survive compact serialization. An event's
            # dated bounds need no redundant fact with the same predicate.
            requested=set(plans[key].get('requested_fields',[])) & {'event_start','event_end','state','time_kind','certainty'}
            for mid in ids:
                if mid in packets:
                    present={field for field in requested if packets[mid][1].get(field) not in (None,'unknown')}
                    if present:supports[mid].setdefault(key,set()).update(present)
    positions={mid:i for i,mid in enumerate(packets)}
    def priority(mid):
        return (not any(supports[mid].values()),mid not in overview_direct,-relevance.get(mid,0),positions[mid])
    ordered_ids=sorted(packets,key=priority)
    if dual_ranked:
        ordered_ids=sorted(packets,key=lambda mid:(-relevance.get(mid,float('-inf')),mid))
    if len(plans)==1 and next(iter(plans.values()))['operation'] in ('list','history','relation','aggregate'):
        ordered_ids=list(packets)
    evidence=[]
    decisions=[]
    for rank,mid in enumerate(ordered_ids,1):
        item,packet=packets[mid]
        block=encode(packet)
        cost=count(block+'\n')
        evidence.append((item,block))
        decisions.append(dict(version_id=mid,query_ids=[k for k,g in groups.items() if mid in g],
            supports_fields={k:sorted(v) for k,v in supports[mid].items()},rank=rank,
            overview_direct=mid in overview_direct,relevance=relevance.get(mid),in_context=True,
            token_cost=cost,representation='full',exit_reason=None,stage_hits=stage_hits[mid]))
    return evidence,decisions

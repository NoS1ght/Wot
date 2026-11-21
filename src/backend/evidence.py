"""Run a validated plan and bounded follow-ups under the original access and filter scope."""
from copy import deepcopy
from . import representations as reps
from .query_plan import execute,parse_plan

def run(store,index,client,plan,query,hybrid,previous,anchor,start,end,progress=lambda stage: None):
    selected={}
    steps=[]
    followups=[]
    reports=[]
    def retrieve(p,q,cursor=0,phase='查询'):
        rows,report=execute(store,index,p,q,hybrid,previous,anchor,start,end,cursor)
        selected.update((r['id'],r) for r in rows)
        steps.append(dict(plan=p,query=q,cursor=cursor,outcome=report,phase=phase))
        return report

    root=retrieve(plan,query)
    reports.append(root)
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
    max_rounds=min(2,max(0,int(plan['budget'].get('followups',2))))
    current=root
    active_plan,active_query,report_index=plan,query,0
    raw_ids=set()
    for _ in range(max_rounds):
        if current['answer_status']=='unsupported' or not (current['missing_facts'] or current['next_cursor'] is not None or current['coverage']=='partial'):
            break
        feedback={k:v for k,v in current.items() if k!='scoring'}
        feedback['linked_entities']=sorted({f[k] for i in current['hits'] for f in reps.representation(store.db,i)['facts']
                                           for k in ('subject','object')})
        feedback['source_quotes']=[{'id':i,'quotes':[q['quote'] for q in reps.source(store.db,i)[:1]]}
                                   for i in current['hits'][:12]]
        try:
            progress("管理助手 · 判断是否需要补查")
            decision=client.review(active_plan,feedback)
        except (ValueError,RuntimeError):
            current['coverage']='partial'
            current['coverage_reasons'].append('补查决策未完成')
            break
        if not isinstance(decision,dict) or decision in followups:break
        followups.append(decision)
        action=decision.get('action')
        if action=='page' and current['next_cursor'] is not None:
            progress('检索模块 · 读取下一页')
            current=retrieve(active_plan,active_query,current['next_cursor'],phase='翻页')
            reports[report_index]=current
        elif action=='raw':
            progress('检索模块 · 核验命中原文')
            ids=set(decision.get('ids',[])) & set(current['hits'])
            raw_ids.update(ids)
            steps.append(dict(phase='原文核验',query=active_query,outcome=dict(hits=sorted(ids))))
            inputs=[]
            for i in sorted(ids):
                if reps.representation(store.db,i)['status']=='ready':continue
                q=reps.source(store.db,i)
                if q:inputs.append(dict(id=i,quote=q[-1]['quote']))
            if not inputs:break
            allowed={r['id'] for r in inputs}
            try:
                progress("管理助手 · 从原文提取事实")
                derived=client.derive(inputs)
            except (ValueError,RuntimeError):
                break
            with store.db:
                changed=False
                for d in derived:
                    if not isinstance(d,dict) or d.get('id') not in allowed:continue
                    sources=reps.source(store.db,d['id'])
                    if sources:
                        q=sources[-1]
                        changed |= reps.persist(store.db,d['id'],q['message_id'],q['text'],q['quote'],d)
                if changed:store.bump()
            if not changed:break
            current=retrieve(active_plan,active_query,phase='补抽取后重查')
            reports[report_index]=current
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
                linked={f[k].casefold() for i in current['hits'] for f in reps.representation(store.db,i)['facts'] for k in ('subject','object')}
                entity=decision.get('entity') or q
                if not isinstance(entity,str) or entity.casefold() not in linked:break
                p.update(operation='lookup',requested_fields=[field],entities=[entity])
                if plan['operation']=='relation':
                    # The traversed predicate applies to the edge, not the node's own fields.
                    p['filters']={k:v for k,v in plan['filters'].items() if k not in ('relation','direction','depth')}

            progress('检索模块 · '+('扩展别名' if action=='aliases' else '查找缺失前提'))
            current=retrieve(p,q,phase='别名补查' if action=='aliases' else '前提补查')
            active_plan,active_query,report_index=p,q,len(reports)
            reports.append(current)
            if action=='prerequisite' and any(f['subject'].casefold()==entity.casefold() and f['relation']==field
                    for i in current['exact_ids'] for f in reps.representation(store.db,i)['facts']):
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
    if followups and missing:reason='unresolved_after_followup'
    else:reason=main['stop_reason']
    receipt=dict(action='QUERY_RESULT',operation=plan['operation'],answer_status=status,coverage=coverage,
                 missing_facts=missing,coverage_reasons=issues,stop_reason=reason,next_cursor=main['next_cursor'])
    if 'aggregate' in main:receipt['aggregate']=main['aggregate']
    if len(reports)>1:receipt['subquery_results']=[{k:r[k] for k in ('operation','answer_status','coverage','missing_facts')} for r in reports[1:]]
    stats=dict(main['scoring']) if 'scoring' in main else {}
    stats.update(selection=main.get('selection','structured'),steps=steps,followups=followups,raw_ids=sorted(raw_ids))
    return list(selected.values()),stats,receipt


def run_queries(store, index, client, queries, hybrid, previous, anchor, start, end, message, progress, items, fulfilled=()):
    rows = {}
    steps = []
    reports = {}
    raw_ids, strong_ids = set(), set()
    for query in queries:
        key = query['intent_id']
        if query.get('invalid'):
            field=query['invalid']
            reports[key]=dict(action='QUERY_RESULT',intent_id=key,answer_status='unsupported',coverage='unknown',
                stop_reason='unsupported_'+field,coverage_reasons=['查询计划未通过字段校验'],missing_facts=[field])
            continue
        plan = dict(query['plan'], _current_message=message)
        depends = items[key].get('depends_on', [])
        if any(d not in fulfilled and (d not in reports or reports[d]['answer_status'] != 'found') for d in depends):
            reports[key] = dict(action='QUERY_RESULT', intent_id=key, answer_status='unknown',
                                coverage='partial', coverage_reasons=['查询前提未核验'], stop_reason='dependency')
            continue
        progress('检索模块 · 执行查询计划')
        selected, metrics, report = run(store,index,client,plan,query['query'],hybrid,previous,anchor,start,end,progress)
        report['intent_id'] = key
        reports[key] = report
        rows.update((r['id'],r) for r in selected)
        for step in metrics['steps']:
            step['intent_id'] = key
            outcome = step['outcome']
            exact = set(outcome.get('exact_ids', []))
            weak = set(outcome.get('scoring', {}).get('fallback_ids', []))
            if step.get('phase')!='原文核验':
                strong_ids.update(set(outcome['hits']) - weak | exact)
        steps.extend(metrics['steps'])
        raw_ids.update(metrics['raw_ids'])
        if plan['evidence_detail']=='raw':
            raw_ids.update(r['id'] for r in selected)
    stats = dict(steps[0]['outcome'].get('scoring', {})) if steps else {}
    stats.update(selection=stats.get('selection','structured'), steps=steps,
                 fallback_ids=sorted(set(rows)-strong_ids), raw_ids=sorted(raw_ids))
    stats['blocked_plans']=sum(r['answer_status']=='unsupported' for r in reports.values())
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
    if not boundary:
        if scoring.get('cut_reason')=='no_candidates':
            return f'语义候选 0 条；本轮合并召回 {selected_count} 条。'
        return f'本轮召回 {selected_count} 条。'
    count = scoring['retained']
    fallback = boundary['fallback_scores']
    prefix = f'本轮合并召回 {selected_count} 条。' if len(steps)>1 or selected_count!=count else ''
    scope = '最后一次语义检索' if len(steps)>1 else '语义检索'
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

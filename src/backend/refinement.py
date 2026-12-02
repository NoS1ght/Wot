"""Narrow a completed retrieval using a sealed, explicitly bound user clarification."""
from .evidence import run


def without_scope(selected,metrics,scope):
    """Remove only this query's matches, retaining versions shared by sibling queries."""
    steps=[s for s in metrics.get('steps',[]) if s.get('intent_id','root')!=scope]
    keep={mid for s in steps for mid in s['outcome']['hits']}
    rows={}
    for row in selected:
        views={k:v for k,v in row.get('query_views',{}).items() if k!=scope}
        if views or row['id'] in keep:
            rows[row['id']]=dict(row,query_views=views,as_of=next(iter(views.values()),row.get('as_of')))
    retained=set(rows)
    flags={k:set(metrics.get(k,())) & retained for k in ('raw_ids','full_ids','fallback_ids')}
    reasons={k:v for k,v in metrics.get('source_reasons',{}).items() if k in retained}
    return list(rows.values()),dict(metrics,steps=steps,source_reasons=reasons,**{k:sorted(v) for k,v in flags.items()})


def replace_read(store, index, client, read, selected, metrics, hybrid, previous, anchor,
                 windows, user_message, progress):
    scope=read['scope']
    kept,updated=without_scope(selected,metrics,scope)
    rows={r['id']:r for r in kept}
    steps=updated['steps']
    flags={k:set(updated[k]) for k in ('raw_ids','full_ids','fallback_ids')}
    reasons=updated['source_reasons']
    plan=dict(read['plan'],_current_message=user_message,_source_question=read['query'])
    reports=[]
    hits=[]
    for start,end in windows:
        found,stats,report=run(store,index,client,plan,read['query'],hybrid,previous,anchor,start,end,progress)
        reports.append(report)
        for row in found:
            mid=row['id']
            hits.append(mid)
            views={**rows.get(mid,{}).get('query_views',{}),scope:row.get('as_of')}
            rows[mid]=dict(row,query_views=views)
        steps.extend(dict(s,intent_id=scope,phase='补充条件 · '+s['phase']) for s in stats['steps'])
        reasons.update(stats.get('source_reasons',{}))
        for key,values in flags.items():
            values.update(stats.get(key,()))
    report=dict(reports[0],intent_id=scope)
    if len(reports)>1:
        report.update(subquery_results=reports,coverage='complete' if all(r['coverage']=='complete' for r in reports)
                      else 'partial',answer_status='found' if hits else 'unknown')
        report.pop('aggregate',None)
    if plan['operation'] in ('list','aggregate') and (not read.get('structured_only') or
            (plan['operation']=='aggregate' and len(reports)>1)):
        report.pop('aggregate',None)
        report.update(coverage='partial',coverage_reasons=[*report.get('coverage_reasons',[]),
            '结构化结果不足以确定补充条件下的完整集合或总数，须逐条核对事实中的限定。'])
    updated.update({k:sorted(v) for k,v in flags.items()})
    return list(rows.values()),updated,report,list(dict.fromkeys(hits))

"""Validation at the model boundary. Storage and retrieval keep their own final checks."""
from datetime import date, datetime

from .query_plan import OPS, view_error

PLAN_FIELDS={'operation','entities','requested_fields','filters','time_constraints','view','completeness',
             'evidence_detail','subqueries','budget','ambiguities','schema_version','filter_basis','budget_basis'}

def strings(value):
    return isinstance(value,list) and all(isinstance(s,str) and s.strip() for s in value)


def normalize_plan_lists(raw):
    """Normalize singleton containers without inventing values or splitting literal names."""
    if not isinstance(raw,dict):
        return raw,[]
    plan=dict(raw)
    fields=[]
    for key,types in (('entities',(str,dict)),('requested_fields',(str,)),('ambiguities',(str,)),
                      ('time_constraints',(dict,)),('subqueries',(dict,))):
        value=plan.get(key)
        if isinstance(value,types) and value:
            plan[key]=[value]
            fields.append(key)
    if isinstance(plan.get('subqueries'),list):
        children=[]
        for idx,child in enumerate(plan['subqueries']):
            if isinstance(child,dict) and not child.get('subqueries'):
                child,changed=normalize_plan_lists(child)
                if isinstance(child.get('depends_on'),str) and child['depends_on'].strip():
                    child['depends_on']=[child['depends_on']]
                    changed.append('depends_on')
                fields.extend(f'subqueries[{idx}].{k}' for k in changed)
            children.append(child)
        plan['subqueries']=children
    return plan,fields


def plan_errors(raw,text=None):
    if not isinstance(raw,dict):
        return {'plan':'需要查询计划对象'}
    if set(raw)-PLAN_FIELDS:
        return {'plan':'计划包含未知字段 '+str(sorted(set(raw)-PLAN_FIELDS))}
    errors={}
    filters=raw.get('filters',{})
    if raw.get('operation') not in tuple(OPS):
        errors['operation']='可选 '+', '.join(sorted(OPS))
    if raw.get('view') not in (None,'') and view_error(raw['view']):
        errors['view']='选择 current、history 或带 meaning=recorded 和 at 的 as_of 对象'
    if not isinstance(filters,dict) or set(filters)-{'kind','state','time_kind','status','relation','direction','depth','function','subject','object'}:
        errors['filters']='筛选字段无效'
    else:
        for k,v in filters.items():
            if k=='depth':
                valid=type(v) is int and 1<=v<=2
            else:
                valid=isinstance(v,str) and bool(v.strip())
            if not valid:
                errors['filters']=f'{k} 的值无效'
        for key,choices in {'kind':('semantic','episode'),'state':('fact','plan'),'direction':('in','out'),
                'function':('count','count_delays'),'time_kind':('deadline','submission','exam','reminder','event','unknown')}.items():
            if key in filters and filters[key] not in choices:
                errors['filters']=f'{key} 可选 {choices}'
        if raw.get('operation')=='relation' and not filters.get('relation'):
            errors['filters']='关系查询需要 relation'
    for key in ('requested_fields','ambiguities'):
        if not strings(raw.get(key,[])):
            errors[key]='需要非空字符串组成的数组'
    entities=raw.get('entities',[])
    if not isinstance(entities,list) or any(not (isinstance(e,str) and e.strip() or
            isinstance(e,dict) and set(e)<= {'name','id','aliases','candidate_ids'} and
            isinstance(e.get('name',''),str) and strings(e.get('aliases',[])) and
            ('id' not in e or type(e['id']) is int) and isinstance(e.get('candidate_ids',[]),list) and
            all(type(i) is int for i in e.get('candidate_ids',[]))) for e in entities):
        errors['entities']='需要实体名称或含名称、别名、整数编号的实体对象'
    for k,choices in {'completeness':('sufficient','complete'),'evidence_detail':('facts','raw','summary')}.items():
        if k in raw and raw[k] not in choices:
            errors[k]=f'可选 {choices}'
    budget=raw.get('budget',{})
    if not isinstance(budget,dict) or any(k not in ('page_size','tokens','followups') or type(v) is not int
            or v < (0 if k=='followups' else 1) for k,v in budget.items()):
        errors['budget']='page_size、tokens 为正整数，followups 为非负整数'
    basis=raw.get('filter_basis',{})
    if not isinstance(basis,dict) or any(k not in ('subject','object','relation','kind','state','time_kind') or not isinstance(v,str)
            or not v.strip() or text is not None and v not in text for k,v in basis.items()):
        errors['filter_basis']='精确匹配的依据须为本轮原句'
    basis=raw.get('budget_basis',{})
    if not isinstance(basis,dict) or any(k not in ('tokens','page_size') or not isinstance(v,str)
            or not v.strip() or text is not None and v not in text for k,v in basis.items()):
        errors['budget_basis']='预算限制依据须为本轮原句'
    ts=raw.get('time_constraints',[])
    if not isinstance(ts,list):
        errors['time_constraints']='需要时间条件数组'
    else:
        for t in ts:
            if not isinstance(t,dict) or t.get('role') not in ('ignore','answer','recorded','event','deadline','submission','exam','reminder'):
                errors['time_constraints']='每项需要合法的 role'
                break
            if t.get('role') in ('ignore','answer'):
                continue
            try:
                if t.get('timezone','Asia/Shanghai')!='Asia/Shanghai' or not isinstance(t.get('basis'),str) or not t['basis'].strip():
                    raise ValueError()
                if text is not None and t['basis'] not in text:
                    raise ValueError()
                dates=[date.fromisoformat(t[k]) for k in ('start','end') if t.get(k)]
                if not dates or dates!=sorted(dates):
                    raise ValueError()
            except (TypeError,ValueError):
                errors['time_constraints']='过滤条件需要原文依据、有效日期范围及北京时间'
    children=raw.get('subqueries',[])
    if not isinstance(children,list):
        errors['subqueries']='需要子查询数组'
    else:
        seen={'root'}
        for child in children:
            if (not isinstance(child,dict) or not isinstance(child.get('id'),str) or not child['id']
                    or child['id'] in seen or not strings(child.get('depends_on',[]))
                    or not set(child.get('depends_on',[]))<=seen or not isinstance(child.get('query'),str)
                    or not child['query'].strip() or child.get('subqueries')):
                errors['subqueries']='子查询需有唯一编号、查询词和已定义的依赖'
                break
            overrides={k:v for k,v in child.items() if k not in ('id','depends_on','query')}
            issues=plan_errors(raw | overrides | {'subqueries':[]},text)
            if issues:
                # Validate child overrides independently of a repairable parent field.
                issues={k:v for k,v in issues.items() if k in child or k=='plan'}
            if issues:
                errors['subqueries']=str(issues)
                break
            seen.add(child['id'])
    return errors


def validate_facts(facts,quote):
    if not isinstance(facts,list) or not facts:
        raise ValueError('facts 需要至少一条事实')
    for f in facts:
        if not isinstance(f,dict) or not all(isinstance(f.get(k),str) and f[k].strip()
                for k in ('subject','relation','object','quote')) or f['quote'] not in quote:
            raise ValueError('facts 的主体、关系、对象及连续原文引用无效')
        if 'negated' in f and type(f['negated']) is not bool:
            raise ValueError('negated 需要布尔值')
        if 'time' in f and f['time'] is not None:
            timing=f['time']
            if not isinstance(timing,dict) or not isinstance(timing.get('role'),str):
                raise ValueError('time 需要带 role 的对象')
            for k in ('start','end'):
                if timing.get(k):
                    datetime.fromisoformat(timing[k])

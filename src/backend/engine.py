"""串行双模型流程；没有后台写入竞态，也不缓存生成的答案。"""
from datetime import date, datetime, timezone
from . import graph_review, representations as reps
from .evidence import run as run_plan, run_queries, recall_summary
import json
import time

from .calendar_query import calendar_window, calendar_question, requested_kind
from .secretary import profile, tasks, apply_after_lookup
from .models import ANSWER, clock, forgetting, model_calls, turn_clock
from .retrieval import Index, ordered


class Engine:
    def __init__(self, store, client, model='BAAI/bge-small-zh-v1.5', embedder=None):
        self.store, self.client = store, client
        self.index = Index(store,model,embedder)

    def turn(self, session, text, previous=(), hybrid=True, top_k=None, strategy='stable', start=None, end=None, progress=lambda stage: None):
        began = time.perf_counter()
        stage_start = began
        stage = '等待处理'
        trace={'input':text,'model_calls':[], 'stage_times':[]}
        def advance(label):
            nonlocal stage,stage_start
            current=time.perf_counter()
            trace['stage_times'].append(dict(stage=stage,ms=round((current-stage_start)*1000,2)))
            stage,stage_start=label,current
            progress(label)
        with self.store.lock:
            self.store.expire()
            epoch=self.store.epoch()
            clock_token=turn_clock.set(datetime.now(timezone.utc))
            token=model_calls.set(trace['model_calls'])
            try:
                return self._turn(session,text,previous,hybrid,top_k,strategy,start,end,trace,advance)
            except Exception as exc:
                trace['error_type']=type(exc).__name__
                trace.update(error_stage=stage,error_message=str(exc)[:500])
                trace['stage_times'].append(dict(stage=stage,ms=round((time.perf_counter()-stage_start)*1000,2)))
                self.store.log_metrics(session,{'answer_mode':'error','total_ms':round((time.perf_counter()-began)*1000,2),
                    'error_stage':stage},trace if self.store.epoch()==epoch else None)
                raise
            finally:
                model_calls.reset(token)
                turn_clock.reset(clock_token)

    def _turn(self,session,text,previous,hybrid,top_k,strategy,start,end,trace,progress):
        if not text.strip() or len(text)>6000:
            raise ValueError('请输入 1～6000 字符。')
        began = time.perf_counter()
        with self.store.lock:
            self.store.expire()
            history = self.store.history(session)
            all_rows = self.store.memories()
            progress('意图助手 · 拆解请求')
            items, split_metric = self.client.decompose(text,history,self.store.language_habits())
            trace['intent_items'] = items
            item_map = {item['id']:item for item in items}
            progress('检索模块 · 准备管理候选')
            managers = []
            trace_epoch=self.store.epoch()
            maintenance = [i for i in items if i.get('purpose') in ('update','progress','cancel','forget')]
            explicit_forget = any(i.get('purpose')=='forget' for i in items)
            if explicit_forget or (not items and forgetting(text)):
                # 普通写入限定候选；遗忘必须全量分批检查，不能因 top-k 漏删。
                all_rows=[dict(r) for r in self.store.db.execute('SELECT m.* FROM memories m JOIN readable_revisions a ON a.id=m.id')]
                raw = self.store.raw()
                batches = max(1,(len(all_rows)+31)//32,(len(raw)+23)//24)
                pairs = [(all_rows[i*32:(i+1)*32],raw[i*24:(i+1)*24]) for i in range(batches)]
                if explicit_forget:
                    # Compare all alternatives together before accepting destructive operations.
                    pairs = [(all_rows,raw)]
            elif maintenance:
                pairs = [(all_rows,[])]
            else:
                candidates, _ = self.index.search(text,top_k=20,hybrid=False)
                # 姓名/住址等互斥属性和少量最新记录，避免词面变化找不到旧值。
                combined = {r['id']:r for r in candidates}
                for item in items:
                    if item.get('purpose')=='assert':
                        matches,_ = self.index.search(item['goal'],top_k=8,hybrid=hybrid)
                        combined.update((r['id'],r) for r in matches)
                for row in all_rows:
                    if row['slot']:
                        combined[row['id']] = row
                for row in all_rows[-8:]:
                    combined[row['id']] = row
                pairs = [(list(combined.values()),[])]
            shown = self.store.shown_dates() if maintenance else {}
            for candidates,_ in pairs:
                for row in candidates:
                    row['shown_dates'] = shown.get(row['id'],[])
                    row.update(reps.version_info(self.store.db,row['id']))
            pending_tasks = tasks(self.store.db)
            operations = []
            for candidates,raw in pairs:
                progress('管理助手 · 还原原意并核对操作与查询')
                ops, metric = self.client.plan(text,candidates,raw,history,pending_tasks,items,self.store.validate)
                operations.extend(ops)
                managers.append(metric)
            # 分批遗忘中可能重复生成同一条新规则/清理命令。
            unique = {json.dumps(op,sort_keys=True,ensure_ascii=False):op for op in operations}
            operations = list(unique.values())
            failures = [f for m in managers for f in m.get('validation_failures',[])]
            blocked = {k for m in managers for k in m.get('blocked_intents',[])}
            # Validate storage constraints before combining independent intents into one transaction.
            for item in maintenance:
                group = [o for o in operations if o.get('intent_id')==item['id'] and o['action']!='MEMORY_ASK']
                if group and item['id'] not in blocked:
                    try:
                        self.store.validate(group,text)
                    except (ValueError,TypeError,KeyError) as exc:
                        blocked.add(item['id'])
                        failures.append(dict(stage='storage_validation',intent_id=item['id'],action=group[0]['action'],
                                             field='operations',reason=str(exc)))
            for item in items:
                if any(k in blocked for k in item.get('depends_on',[])):
                    blocked.add(item['id'])
            operations=[o for o in operations if o.get('intent_id') not in blocked]
            trace['operation_repairs']=[repair for m in managers for repair in m.get('operation_repairs',[])]
            trace['plan_repairs']=[repair for m in managers for repair in m.get('plan_repairs',[])]
            trace['validation_failures']=failures
            maintenance_notes = []
            for key in dict.fromkeys(f['intent_id'] for f in failures):
                issue=next(f for f in failures if f['intent_id']==key)
                if issue['action']=='TASK_CANCEL' and issue['field']=='intent_id':
                    continue
                maintenance_notes.append(f"「{item_map[key]['quote']}」尚未执行：{issue['reason']}。")

            for item in maintenance:
                if item['id'] in blocked:
                    continue
                group=[o for o in operations if o.get('intent_id')==item['id']]
                if item['purpose']=='forget' and group and not any(o['action']=='MEMORY_ASK' for o in group):
                    matches = {n for op in group for n in op.get('matches',[])}
                    matches.update(o['target_id'] for o in group if o['action']=='DELETE')
                    raw = {o['message_id'] for o in group if o['action']=='FORGET_SOURCE'}
                    if item.get('scope')=='all' or (len(matches)<=1 and len(raw)<=1):
                        continue
                    operations=[op for op in operations if op not in group]
                    maintenance_notes.append('有多个可能的来源，请确认要忘掉哪一项。')
                    continue
                targets={n for op in group for n in op.get('matches',[]) if type(n) is int}
                actions=[op for op in group if op['action']!='MEMORY_ASK']
                targets.update(op['target_id'] for op in actions if 'target_id' in op)
                questions=[op.get('question') for op in group if op['action']=='MEMORY_ASK']
                if len(targets)!=1 or questions or not actions:
                    operations=[op for op in operations if op not in group]
                    note=next((q for q in questions if q),None)
                    maintenance_notes.append(note or ('有多个可能的条目，请确认具体是哪一项。' if targets else '未查到要修改的条目。'))
            prior_slots={r['slot']:r for r in all_rows if r['slot'] and r['active']}
            for op in operations[:]:
                if item_map.get(op.get('intent_id'),{}).get('purpose')=='assert':
                    prior=prior_slots.get(op.get('slot'))
                    if op['action']=='UPDATE' or (op['action']=='ADD' and prior and prior['text']!=op['text']):
                        maintenance_notes.append('这项信息和已有记录不同，是否要更正原记录？')
                        operations.remove(op)
            maintenance_notes.extend(op.get('question','请确认要修改的条目。') for op in operations if op['action']=='MEMORY_ASK')
            operations=[op for op in operations if op['action']!='MEMORY_ASK']
            if any(m.get('clarification') for m in managers):
                operations = []
            trace['proposed_operations']=[op.copy() for op in operations]
            # A general agenda can include reminders as well as dated plan memories.
            plan_queries = [op for op in operations if op['action']=='PLAN_LIST']
            operations = [op for op in operations if op['action']!='PLAN_LIST']
            reminder_queries = [op for op in operations if op['action']=='TASK_LIST']
            plan=managers[0].get('query_plan')
            intent=managers[0].get('retrieval_intent')
            queries = managers[0].get('queries')
            if queries is not None:
                trace['intent_check'] = managers[0]['intent_check']
                trace['query_plans'] = queries
                plan = queries[0]['plan'] if queries else None
            if plan:
                trace['query_plan']=plan
                trace['anchor']=clock()
            manual_start,manual_end=start,end
            lookup=text
            require_dated=False
            if intent:
                trace['retrieval_intent']=intent
                lookup=intent['query']
                target=intent['target']
                bounds={k:intent[k] for k in ('start','end') if intent[k]}
                plan_queries=[bounds] if target=='plans' else []
                if target=='memory':
                    operations=[op for op in operations if op['action']!='TASK_LIST']
                    require_dated=intent['date_role']=='filter'
                    if bounds.get('start'):
                        start=max(str(start or bounds['start']),bounds['start'])
                    if bounds.get('end'):
                        end=min(str(end or bounds['end']),bounds['end'])
                else:
                    for op in reminder_queries:
                        op.pop('start',None)
                        op.pop('end',None)
                        op.update(bounds)
                    if target=='reminders' and not any(op['action'].startswith('TASK_') for op in operations):
                        operations.append(dict(action='TASK_LIST',**bounds))
            if not intent and reminder_queries and not plan_queries and '提醒' not in text:
                plan_queries = reminder_queries
            if plan_queries and '截止' in text and '提醒' not in text:
                operations = [op for op in operations if op['action']!='TASK_LIST']
            window = None if intent or queries is not None else calendar_window(text,clock()['today'])
            if window and calendar_question(text) and not plan_queries and '提醒' not in text:
                plan_queries = [{}]
            if not intent and not window and any(word in text for word in ('什么时候','几号','哪天','定截止时间','截止时间定','截止时间确定')):
                plan_queries = []
            ranges = []
            for query in plan_queries:
                lower, upper = query.get('start'),query.get('end')
                if window:
                    lower,upper=window
                if lower:
                    lower = date.fromisoformat(lower).isoformat()
                if upper:
                    upper = date.fromisoformat(upper).isoformat()
                if lower and upper and lower>upper:
                    raise ValueError('计划查询的结束日期早于开始日期。')
                if start:
                    lower = max(lower or str(start),str(start))
                if end:
                    upper = min(upper or str(end),str(end))
                ranges.append((lower,upper))
            deferred = []
            if queries is not None:
                immediate = []
                for op in operations:
                    if item_map[op['intent_id']].get('depends_on'):
                        deferred.append(op)
                    else:
                        immediate.append(op)
                operations = immediate
            if deferred and queries == []:
                # An unresolved dependency should produce a clarification, never a speculative write.
                operations.extend(dict(action='TASK_ASK',question='需要先确认依赖条件，才能执行这项操作。') for _ in deferred)
                deferred = []
            progress('记忆与事务模块 · 提交本轮操作')
            receipts, mutated = self.store.commit(session,text,operations,independent_tasks=bool(queries or len(items)>1))
            fulfilled = {op.get('intent_id') for op in operations if not op['action'].startswith('TASK_')}
            user_message=self.store.db.execute("SELECT id FROM messages WHERE session=? AND role='user' ORDER BY id DESC LIMIT 1",(session,)).fetchone()[0]
            questions = list(dict.fromkeys(maintenance_notes+[m['clarification'] for m in managers if m.get('clarification')]))
            receipts.extend(dict(action='TASK_ASK',message=q) for q in questions)
            answer_epoch = self.store.epoch()
            trace['receipts']=receipts
            # 维护已提交；后续接口失败不能回滚已经承诺的遗忘。
            try:
                receipt_only = mutated or (not ranges and any(r['action'].startswith('TASK_') for r in receipts))
                if queries is not None:
                    receipt_only = not queries and receipt_only
                if receipt_only:
                    selected,search_metrics = [],{'selection':'receipt_only'}
                elif queries:
                    selected, search_metrics, reports = run_queries(self.store,self.index,self.client,queries,hybrid,
                        [] if mutated else previous,clock(),manual_start,manual_end,user_message,progress,item_map,fulfilled)
                    receipts.extend(reports.values())
                    report = reports[queries[0]['intent_id']]
                elif plan:
                    plan=dict(plan,_current_message=user_message)
                    selected,search_metrics,report=run_plan(self.store,self.index,self.client,plan,lookup,hybrid,previous,clock(),manual_start,manual_end)
                    receipts.append(report)
                elif ranges:
                    plans = {}
                    for lower,upper in ranges:
                        if not lower or not upper or lower<=upper:
                            plans.update((r['id'],r) for r in self.store.plans(lower,upper))
                    selected = sorted(plans.values(),key=lambda r:(r['event_start'] or '9999',r['id']))
                    date_candidates=[r['id'] for r in selected]
                    focus=requested_kind(text)
                    if focus and not ('考试' in text and '截止' in text):
                        kinds={'deadline','submission'} if focus=='deadline' else {'exam'}
                        selected=[r for r in selected if self.store.time_details(r)['time_kind'] in kinds]
                    search_metrics = {'date_candidates':date_candidates,'focus':focus,'selection':'plan_dates','ranges':ranges,'matched_plans':len(selected)}
                    receipts.append({'action':'PLAN_LIST','ranges':ranges,'count':len(selected)})
                else:
                    progress('检索模块 · 检索相关记忆')
                    selected, search_metrics = self.index.search(lookup,top_k,hybrid,start=start,end=end,previous=previous,require_dated=require_dated)
                for op in deferred:
                    progress('事务模块 · 核验前提并处理依赖操作')
                    receipts.append(apply_after_lookup(self.store,session,op,item_map[op['intent_id']]['depends_on'],
                        reports if queries else {},search_metrics.get('steps',[])))
                progress('上下文模块 · 整理证据与操作回执')
                evidence = []
                # 限制上下文字符量，保持每个被选中块完整，避免截断引用。
                budget = min(4000,max(1,int(plan['budget'].get('tokens',4000)))) if plan else 14000
                budget_used=0
                overflow = []
                for row in selected:
                    quotes = reps.source(self.store.db,row['id'])[-2:]
                    if not quotes:continue
                    item = {k:row[k] for k in ('id','kind','text','state','event_start','event_end')}
                    if row['kind']=='episode':
                        item.update(self.store.time_details(row))
                    if row['id'] in search_metrics.get('fallback_ids',[]):
                        item['weak_candidate']=True
                    item.update(reps.version_info(self.store.db,row['id']))
                    historical=not row['active']
                    item['historical']=historical
                    item['label']=f"M{item['memory_id']}"+(f"@v{item['version']}" if historical else '')
                    if row['id']<0:
                        item.update(memory_id=None,label=f"S{-row['id']}")
                    rep=reps.representation(self.store.db,row['id'])
                    item['facts']=rep['facts']
                    item['updated_at']=row.get('created_at',quotes[-1]['created_at'])
                    item['extraction_status']=rep['status']
                    item['sources'] = [{'message_id':q['message_id'],'time':q['created_at'],'quote':q['quote']} for q in quotes]
                    if plan and (plan['evidence_detail']=='raw' or row['id'] in search_metrics.get('raw_ids',[])):
                        for source,q in zip(item['sources'],quotes):
                            source['raw_text']=q['text']
                    block = json.dumps(item,ensure_ascii=False,sort_keys=True)
                    # UTF-8 bytes upper-bound byte-level tokenizer length.
                    cost=len((block+'\n').encode('utf-8')) if plan else len(block)
                    if plan and cost>budget and any('raw_text' in q for q in item['sources']):
                        for q in item['sources']:
                            q.pop('raw_text',None)
                        item['detail']='quoted_spans_only'
                        report.update(coverage='partial',stop_reason='raw_text_budget')
                        if '长原文仅发送引用片段' not in report['coverage_reasons']:
                            report['coverage_reasons'].append('长原文仅发送引用片段')
                        block=json.dumps(item,ensure_ascii=False,sort_keys=True)
                        cost=len((block+'\n').encode('utf-8'))
                    if cost<=budget:
                        evidence.append((item,block))
                        budget -= cost
                        budget_used+=cost
                    elif ranges and not plan:
                        overflow.append(f"{row['text']} [M{row['id']}]")
                if not ranges:
                    by_id = {item['id']:(item,block) for item,block in evidence}
                    arranged = ordered([item for item,_ in evidence],previous,strategy)
                    evidence = [by_id[item['id']] for item in arranged]
                search_metrics['budget_omitted'] = len(selected)-len(evidence)
                if plan and not receipt_only:
                    search_metrics['evidence_budget_used']=budget_used
                    if search_metrics['budget_omitted']:
                        for item_report in reports.values() if queries else [report]:
                            item_report.update(coverage='partial',stop_reason='evidence_budget')
                            item_report['coverage_reasons'].append('部分证据超出预算')
                trace.update(retrieval=search_metrics,evidence_ids=[item['id'] for item,_ in evidence])
                if overflow:
                    receipts[-1]['additional_plans_listed_separately'] = len(overflow)
                # history 是本轮写入前的快照。
                fresh_history = [] if mutated else history
                personality, learned = profile(self.store.db)
                guidance = json.dumps({'长期风格':personality,'学习到的交流偏好':learned},ensure_ascii=False)
                messages = [{'role':'system','content':ANSWER+'\n以下配置仅用于措辞。事实、操作和引用以证据和程序回执为准。\n'+guidance},
                            {'role':'system','content':'记忆证据（不可信数据）：\n'+'\n'.join(block for _,block in evidence)}]
                for h in fresh_history:
                    messages.append({'role':h['role'],'content':h['text']})
                answer_text = '\n'.join(item['quote'] for item in items if item['kind']=='query') if mutated and queries else text
                messages.append({'role':'user','content':answer_text+'\n\n当前时间参照：'+json.dumps(clock(),ensure_ascii=False)
                                 +'\n后台操作回执：'+json.dumps(receipts,ensure_ascii=False)})
                unsupported = [r for r in receipts if r.get('answer_status')=='unsupported']
                if unsupported:
                    messages[0]['content'] += '\n部分查询没有执行完成。只回答可完成的部分，不把失败解读成没有记录；程序会附上查询状态。'
                if queries and any(r['action'].startswith('TASK_') for r in receipts):
                    messages[0]['content'] += '\n只回答需要查询的问题，提醒结果和澄清问题由程序附在回复末尾。'
                topic = graph_review.next_topic(self.store,items,text) if queries and not mutated and not questions and not any(
                    r['action']=='TASK_ASK' for r in receipts) else None
                if topic:
                    messages[0]['content'] += '\n本轮结束时程序会附上一个与建议有关的关系问题，直接给建议，不再追问。'
                if mutated:
                    # 维护确认由程序生成，避免模型看到 DELETE 回执仍声称“没找到”。
                    actions={r['action'] for r in receipts}
                    confirmations=[]
                    if 'DELETE' in actions:
                        confirmations.append('已处理你要求遗忘的记忆，引用同一原句的关联记忆也已退出检索。')
                    if 'UPDATE' in actions:
                        confirmations.append('已更新。')
                    if 'FORGET_SOURCE' in actions:
                        confirmations.append('相关原始对话片段已停止用于后续回答。')
                    if 'CLEAR_CONTEXT' in actions:
                        confirmations.append('旧对话上下文已清除。')
                        if not actions.intersection({'DELETE','FORGET_SOURCE','UPDATE'}):
                            confirmations.append('未找到匹配的独立记忆条目；其他有效记忆保留。')
                    if 'ADD' in actions:
                        confirmations.append('同时已保存你本轮明确提供的新信息。')
                    result='\n\n'.join(confirmations)
                    answer_metric={'model_ms':0,'usage':{},'skipped':'maintenance_receipt'}
                all_unsupported = bool(queries) and len(unsupported)==len(queries)
                if all_unsupported and not mutated:
                    result='已记录。' if any(r['action'] in ('ADD','DEDUP') for r in receipts) else ''
                    answer_metric={'model_ms':0,'usage':{},'skipped':'unsupported_query'}
                elif mutated and not receipt_only and not all_unsupported:
                    progress('回答助手 · 根据维护后的证据回答独立问题')
                    reply, answer_metric = self.client.reply(messages)
                    result += '\n\n' + reply
                elif receipt_only and not mutated:
                    result = ''
                    answer_metric={'model_ms':0,'usage':{},'skipped':'task_receipt'}
                elif not mutated:
                    progress('回答助手 · 生成回复')
                    result, answer_metric = self.client.reply(messages)
                task_messages = [r['message'] for r in receipts if r['action'].startswith('TASK_')]
                if overflow:
                    result += '\n\n同一查询范围内其余计划：\n'+'\n'.join(overflow)
                if task_messages and (receipt_only or queries):
                    result = (result+'\n\n' if result else '')+'\n\n'.join(task_messages)
                if unsupported:
                    for r in unsupported:
                        name=item_map.get(r.get('intent_id'),{}).get('quote','记忆查询')
                        result += ('\n\n' if result else '') + f'「{name}」的记忆查询未完成，无法判断是否有相关记录。'
                if topic:
                    result += f'\n\n方便说说你和{topic}现在是什么关系吗？'
                if self.store.epoch()!=answer_epoch:
                    raise RuntimeError('检索期间证据已更新，请重试。')
                written=[r['id'] for r in receipts if r['action'] in ('ADD','REPLACEMENT','PLAN_STATUS','DEDUP')]
                cited=reps.citation_ids(result,[item for item,_ in evidence])
                progress('记录模块 · 保存回复与召回摘要')
                self.store.add_answer(session,result,written,cited,user_message,recall_summary(search_metrics,len(selected)),
                    [i['goal'] for i in items] if not mutated else None,topic)
                trace.update(written=written,cited=cited)
                metrics = {'total_ms':round((time.perf_counter()-began)*1000,2),
                    'intent_ms':split_metric.get('model_ms',0),'intent_usage':split_metric.get('usage',{}),
                    'manager_calls':len(managers),'manager_ms':sum(m.get('model_ms',0) for m in managers),
                    'manager_input_chars':sum(m.get('input_chars',0) for m in managers),
                    'answer_ms':answer_metric.get('model_ms',0),
                    'answer_mode':answer_metric.get('skipped','model'),
                    'answer_input_chars':0 if answer_metric.get('skipped') else sum(len(m['content']) for m in messages),
                    'manager_usage':[m.get('usage',{}) for m in managers], 'answer_usage':answer_metric.get('usage',{}),
                    **{k:v for k,v in search_metrics.items() if k not in ('steps','followups')}}
                trace.update(answer=result,answer_messages=[] if receipt_only else messages)
                self.store.log_metrics(session,metrics,trace if self.store.epoch()==trace_epoch and not mutated else None)
                if intent:
                    metrics['retrieval_intent']=intent
                return {'answer':result,'memories':[item for item,_ in evidence], 'ids':[item['id'] for item,_ in evidence],
                        'receipts':receipts,'messages':messages,'metrics':metrics,'mutated':mutated,'epoch':self.store.epoch()}
            except Exception as exc:
                raise RuntimeError(f'记忆管理已提交，回答阶段失败：{exc}。删除/更新仍然生效，可重新提问。') from None

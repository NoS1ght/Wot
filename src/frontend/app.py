"""简序 v3 的 Streamlit 页面。"""
import json
import math
import sys
import uuid
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from v3.src.backend.service import SecretaryService, configuration

MEMORY_CHECK_NOTICE = '我正在查询实际记忆，看看有没有更新'

st.set_page_config(page_title='简序 · 私人秘书',page_icon='✦',layout='centered')


@st.cache_resource(max_entries=1)
def get_service(fingerprint, runtime):
    return SecretaryService(runtime)


def reset_context():
    st.session_state.pop('last',None)
    st.session_state.pop('result_of',None)
    st.session_state['previous'] = []


def switch_session():
    st.session_state['session'] = st.session_state['picker']
    reset_context()


def refresh_epoch(service):
    epoch = service.epoch()
    if st.session_state.get('epoch') == epoch:
        return False
    reset_context()
    st.session_state.pop('submission_failures', None)
    for key in list(st.session_state):
        if key.startswith('clarification_'):
            st.session_state.pop(key, None)
    st.session_state['epoch'] = epoch
    return True


def sync_result(service, session, jobs):
    # A slower earlier turn cannot replace the context of a later completed turn.
    latest = next((j for j in reversed(jobs) if j['status'] == 'done'), None)
    marker = (session, latest['request_id'] if latest else None, st.session_state['epoch'])
    if st.session_state.get('result_of') == marker:
        return
    reset_context()
    if latest:
        result = service.turn_result(session, latest['request_id'])
        if result is None:
            return
        if result['epoch'] == marker[2] and not result['mutated']:
            st.session_state['last'] = result
            st.session_state['previous'] = result['ids']
    st.session_state['result_of'] = marker


def submit_input(service, session, key, hybrid, strategy, start, end, original_retrieval, evidence_filter_mode):
    text = st.session_state.get(key)
    if not text or not text.strip():
        return
    refresh_epoch(service)
    _, jobs = service.chat_view(session)
    sync_result(service, session, jobs)
    request_id = uuid.uuid4().hex
    try:
        service.submit_turn(session, text, list(st.session_state['previous']), hybrid,
                            request_id=request_id, strategy=strategy, start=start, end=end,
                            original_retrieval=original_retrieval, evidence_filter_mode=evidence_filter_mode)
    except Exception as exc:
        failures = st.session_state.setdefault('submission_failures', {})
        failures.setdefault(session, []).append(dict(request_id=request_id, text=text, status='error',
                                                      error=str(exc), submitted_at=datetime.now(timezone.utc).isoformat()))


@st.dialog('记忆原文')
def show_source(service,revision):
    sources, version = service.source(revision)
    if not sources:
        st.info('这条来源已失效。')
        return
    if revision<0:
        st.caption(f'原始片段 S{-revision}')
    else:
        st.caption(f"M{version['memory_id']} · 版本 {version['version']}")
    for item in sources:
        st.caption(f"会话 {item['session']} · 原始消息 #{item['message_id']} · {item['created_at']}")
        st.text(item['quote'])
        if item['text']!=item['quote']:
            st.caption('完整原文')
            st.text(item['text'])


def bubble_details(service,message):
    row=message.get('details')
    with st.expander('本轮记忆',expanded=False):
        if message.get('intents'):
            st.caption('本轮理解')
            for goal in message['intents']:
                st.text('· '+goal)
        if message.get('recall'):
            st.caption(message['recall'])
        trail=message.get('retrieval')
        if trail:
            st.caption('本轮检索过程')
            for n,step in enumerate(trail['steps'],1):
                st.text(f"{n}. {step['stage']} · {step['count']} 条")
                if step.get('labels'):
                    st.caption('、'.join(step['labels']))
                if step.get('summary'):
                    st.caption(step['summary'])
            st.caption('实际送入回答模型的证据')
            grouped='answer_evidence' in trail and 'supporting_context' in trail
            sections=[(None,trail['evidence'])]
            if grouped:
                core=set(trail['answer_evidence'])
                sections=[('回答依据',[e for e in trail['evidence'] if e[0] in core]),
                          ('辅助背景',[e for e in trail['evidence'] if e[0] not in core])]
            for title,entries in sections:
                if title:
                    st.caption(f'{title} · {len(entries)} 条')
                for revision,label,summary in entries:
                    if st.button(label,key=f"sent_{message['id']}_{revision}"):
                        show_source(service,revision)
                    st.write(summary)
            if not grouped and not trail['evidence']:
                st.caption('无')
        if not row:
            st.caption('这条消息没有可用的逐轮记录。')
            return
        for field,label in [('written','本轮记住'),('cited','回复引用')]:
            st.caption(label)
            for revision, ref, summary in row[field]:
                cols=st.columns([1,4])
                with cols[0]:
                    if st.button(ref,key=f"source_{message['id']}_{field}_{revision}"):
                        show_source(service,revision)
                cols[1].write(summary)
            if not row[field]:
                st.caption('无可显示条目')


def chat_groups(history, jobs):
    """Order turns by submission, binding message rows by identity even for repeated text."""
    job_by_request = {j['request_id']: j for j in jobs}
    owner = {j[field]: j['request_id'] for j in jobs for field in ('user_id','answer_id') if j.get(field) is not None}
    groups = {}
    for message in history:
        request_id = message.get('request_id') or owner.get(message['id'])
        key = ('request', request_id) if request_id else ('message', message['id'])
        group = groups.setdefault(key, {'messages': [], 'job': job_by_request.get(request_id)})
        group['messages'].append(message)
    for rid, job in job_by_request.items():
        if job['status'] != 'done':
            groups.setdefault(('request', rid), {'messages': [], 'job': job})

    def stamp(group):
        job = group['job'] or {}
        raw = job.get('submitted_at') or group['messages'][0]['created_at']
        when = datetime.fromisoformat(raw.replace('Z', '+00:00'))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        first_id = job.get('user_id') or min((m['id'] for m in group['messages']), default=float('inf'))
        return when, first_id

    return sorted(groups.values(), key=stamp)


def render_message(service, message, show_details=True, reply_to=None):
    with st.chat_message(message['role']):
        if reply_to:
            st.caption(reply_to)
        st.write(message['text'])
        if show_details:
            bubble_details(service, message)


def render_progress(job):
    state = job['status']
    eta = job.get('eta_seconds')
    fraction = float(job.get('time_fraction') or 0)
    if state == 'done':
        fraction, time_label = 1.0, '用时进度 · 已完成'
    elif state == 'error':
        time_label = '用时进度 · 处理已停止'
    elif eta is None:
        time_label = '预计剩余时间 · 暂无估算'
    else:
        time_label = f'预计剩余约 {math.ceil(eta)} 秒'
    if state in ('queued', 'running') and job.get('eta_basis'):
        time_label += f"（{job['eta_basis']}）"
    stage = job.get('stage') or {'queued':'等待处理', 'running':'正在处理', 'done':'已完成',
                                 'error':'处理已停止'}.get(state, '')
    total = job.get('stage_total') or 0
    index = job.get('stage_index') or 0
    stage_label = f'执行节点 {index}/{total} · {stage}' if total else f'执行节点 · {stage}'
    with st.container(key=f"turn_progress_{job['request_id']}"):
        st.progress(fraction, text=time_label)
        st.progress(index / total if total else 0.0, text=stage_label)


def submit_clarification(service, session, request_id, epoch, input_key, error_key):
    if session != st.session_state.get('session') or service.epoch() != epoch:
        refresh_epoch(service)
        return
    text = st.session_state.get(input_key, '').strip()
    if not text:
        st.session_state[error_key] = '请先填写补充内容。'
        return
    # Retrying the same reply after a lost acknowledgement carries the original ID.
    identity = json.dumps([session, request_id, epoch, text], ensure_ascii=False)
    try:
        service.submit_clarification(session, request_id, text,
                                     submission_id=uuid.uuid5(uuid.NAMESPACE_URL, identity).hex)
    except ValueError as exc:
        st.session_state[error_key] = str(exc)
    except Exception:
        st.session_state[error_key] = '未能确认补充是否送达，可以重试。'
    else:
        st.session_state.pop(error_key, None)
        st.session_state[input_key] = ''


def render_preview(service, session, job, visible_requests):
    preview = job.get('preview')
    question = job.get('clarifying_question')
    clarifications = job.get('clarifications') or []
    if not (preview or question or clarifications):
        return
    if preview or question:
        with st.chat_message('assistant'):
            if preview:
                st.caption('初步回答')
                st.write(preview)
            if job['status'] in ('queued', 'running'):
                st.caption(MEMORY_CHECK_NOTICE)
            elif job['status'] == 'done':
                st.caption(f'初答时提示「{MEMORY_CHECK_NOTICE}」 · 核查已完成')
            if question:
                st.write(question)
    for item in clarifications:
        if item.get('followup_id') in visible_requests:
            st.caption('已收到补充，后续答复会显示在补充消息下方。')
            continue
        with st.chat_message('user'):
            st.caption('对本轮问题的补充')
            st.write(item['text'])
    if question and not clarifications and job['status'] in ('queued', 'running', 'done'):
        rid = job['request_id']
        epoch = st.session_state['epoch']
        suffix = f'{epoch}_{session}_{rid}'
        input_key = f'clarification_input_{suffix}'
        error_key = f'clarification_error_{suffix}'
        with st.form(f'clarification_form_{suffix}'):
            st.text_input('回复这个问题', key=input_key, max_chars=6000)
            st.form_submit_button('提交本轮补充', on_click=submit_clarification,
                                  args=(service, session, rid, epoch, input_key, error_key))
            if st.session_state.get(error_key):
                st.error(st.session_state[error_key])


@st.fragment(run_every='1s')
def chat_history(service, current):
    if current != st.session_state.get('session') or st.session_state.get('page') != '聊天':
        return
    if refresh_epoch(service):
        # Full rerun clears any open source dialog and results belonging to a revoked epoch.
        st.rerun()
    history, jobs = service.chat_view(current)
    sync_result(service, current, jobs)
    if refresh_epoch(service):
        st.rerun()
    failures = st.session_state.get('submission_failures', {}).get(current, [])
    questions = {job['request_id']: job.get('clarifying_question') for job in jobs}
    groups = chat_groups(history, [*jobs, *(j for j in failures if j['request_id'] not in questions)])
    if not groups:
        st.subheader('今天有什么事要安排？')
    for group in groups:
        job = group['job'] or {}
        state = job.get('status')
        reply_to = None
        if job.get('parent_id'):
            question = questions.get(job['parent_id'])
            reply_to = f'补充回复 · {question}' if question else '对之前问题的补充'
        users = [m for m in group['messages'] if m['role'] == 'user']
        replies = [m for m in group['messages'] if m['role'] != 'user']
        for message in users:
            render_message(service, message, show_details=state in (None, 'done'), reply_to=reply_to)
        if not users and state in ('queued', 'running', 'error') and job.get('text'):
            render_message(service, {'role':'user','text':job['text']}, show_details=False, reply_to=reply_to)
        experience = job.get('experience_enabled', 'stage_total' in job)
        if experience:
            render_progress(job)
            render_preview(service, current, job, questions)
        if state == 'error':
            error = escape(job.get('error') or '这条消息处理失败。')
            st.markdown(f'<div class="request-state request-error" role="alert">{error}</div>',
                        unsafe_allow_html=True)
        elif not experience and state in ('queued', 'running') and not replies:
            stage = job.get('stage') or ('已收到，等待处理' if state == 'queued' else '正在处理消息')
            st.markdown('<div class="request-state" role="status">'
                        f'<span class="thinking-wheel" aria-hidden="true"></span>{escape(stage)}</div>',
                        unsafe_allow_html=True)
        for message in replies:
            render_message(service, message)


@st.fragment(run_every='2s')
def watch_privacy(service):
    if refresh_epoch(service):
        st.rerun()


def main():
    fingerprint, runtime, missing = configuration()
    st.html('''<style>
    .stApp {background:var(--background-color)}
    [data-testid="stSidebar"] h2 {letter-spacing:.16em}
    [data-testid="stChatInput"] {border:1px solid #79988888;border-radius:1.1rem}
    [data-testid="stChatMessage"] {width:fit-content;max-width:88%;min-width:2.8rem;
        padding:.62rem 1rem!important;margin:0 auto .45rem 0;border-radius:1.3rem 1.3rem 1.3rem .32rem!important;
        background:#e8ebef!important;color:#20252b;overflow-wrap:anywhere}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        margin-left:auto!important;margin-right:0!important;background:#176bd5!important;color:white;
        border-radius:1.3rem 1.3rem .32rem 1.3rem!important}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) * {color:inherit}
    [data-testid^="stChatMessageAvatar"] {display:none}
    [data-testid="stChatMessage"] p {line-height:1.55;color:inherit}
    [data-stale="true"] {opacity:1!important;transition:none!important}
    .request-state {display:flex;justify-content:flex-end;gap:.4rem;align-items:center;
        margin:-.45rem .3rem .35rem auto;max-width:88%;font-size:.85rem;text-align:right;
        color:var(--text-color);opacity:.8;overflow-wrap:anywhere}
    .request-error {color:#b2412c;opacity:1}
    div[class*="st-key-turn_progress_"] {width:min(88%,30rem);margin-left:auto;gap:.15rem}
    .thinking-wheel {display:inline-block;flex-shrink:0;width:.8rem;height:.8rem;vertical-align:middle;
        border:2px solid #8996a466;border-top-color:#47749f;border-radius:50%;animation:thinking .8s linear infinite}
    @keyframes thinking {to {transform:rotate(360deg)}}
    button[kind="primary"] {background:#35624e}
    .block-container {max-width:49rem;padding-top:3.5rem}
    h1 {font-family:Georgia,"Songti SC",serif;font-weight:500;letter-spacing:.04em}

    [data-testid="stSidebar"] {border-right:1px solid #87998e44}
    </style>''')
    with st.sidebar:
        st.header('简序')
        page=st.session_state.setdefault('page','聊天')
        def nav(label):
            st.button(label,use_container_width=True,type='primary' if label==page else 'secondary',
                      on_click=st.session_state.update,args=({'page':label},))
        nav('聊天')
        nav('已安排事务')
        with st.expander('设置与详情',expanded=page in ('性格配置','记忆与来源','性能与上下文')):
            for label in ('性格配置','记忆与来源','性能与上下文'):
                nav(label)
    with st.sidebar.expander('模型与检索设置'):
        hybrid = st.checkbox('使用向量检索', value=True, key='hybrid')
        retrieval_mode = st.selectbox('向量检索方案', ['Qwen3-Embedding-0.6B · 单向量', '原版 · BM25 + BGE'],
                                      key='retrieval_mode', disabled=not hybrid)
        filter_labels = {None:'按服务配置', 'llm':'分批筛选', 'joint':'分批筛选＋跨批复核',
                         'source':'按原文核验证据（实验）', 'fast':'快速筛选（同批候选）', 'all':'全部候选（对照）'}
        evidence_filter_mode = st.selectbox('送入回答的证据', list(filter_labels),
                                            format_func=filter_labels.get, key='evidence_filter_mode')
        st.caption('分批筛选会调用管理模型核验证据；候选多时耗时会增加。')
        strategy = 'relevance'
        start = end = None
        if st.checkbox('按事件日期筛选'):
            start = st.date_input('开始日期')
            end = st.date_input('结束日期')
            if start>end:
                st.error('开始日期不能晚于结束日期。')
                st.stop()
        st.caption('日期筛选检查事件范围，长期事实仍可入选。计划的月份范围不表示整月都在目的地。')
    service = get_service(fingerprint, runtime)
    if 'session' not in st.session_state:
        st.session_state['session'] = next(iter(service.sessions()),uuid.uuid4().hex[:10])
        st.session_state['picker'] = st.session_state['session']
        reset_context()
    refresh_epoch(service)
    current = st.session_state['session']
    with st.sidebar:
        if st.button('新建会话',use_container_width=True):
            current = uuid.uuid4().hex[:10]
            st.session_state['session'] = current
            st.session_state['picker'] = current
            reset_context()
            st.rerun()
        st.selectbox('会话',list(dict.fromkeys([current]+service.sessions())),key='picker',on_change=switch_session)
    if page != '聊天':
        watch_privacy(service)
    pending = service.pending_tasks()
    if page=='已安排事务':
        st.title('已安排事务')
        st.caption('按北京时间排列 · 到期后投递到创建提醒的会话')
        for task in pending:
            with st.container(border=True):
                st.write(task['description'])
                if st.button('取消提醒',key=f"cancel_{task['id']}"):
                    service.cancel_task(current,task['id'])
                    st.rerun()
        if not pending:
            st.write('还没有待办提醒。可以在聊天中说“明天 09:00 提醒我交周报”。')
    elif page=='性格配置':
        st.title('性格配置')
        persona, learned = service.personality()
        with st.form('personality'):
            value=st.text_area('长期系统提示词',value=persona,max_chars=2400,height=150,key='persona_live')
            if st.form_submit_button('保存提示词'):
                if value.strip():
                    service.save_personality(value)
                    st.success('已保存，将从下一轮对话生效。')
                else:
                    st.error('请填写长期系统提示词。')
        st.subheader('从交流中学到的偏好')
        st.caption('从你明确表达的沟通习惯中总结。在「记忆与来源」中可查看或撤销对应记忆。')
        for item in learned:
            st.write(f"· {item['summary']}　[M{item['id']}]")
        if not learned:
            st.write('尚无交流偏好。试着告诉我“以后回答简短一些”。')
    elif page=='记忆与来源':
        st.title(page)
        st.caption('遗忘会移除原句重叠的记忆并隐藏原始整段；独立原句支持的事实保留。失效版本不再检索。')
        with st.expander('空闲整理报告'):
            report = service.review_report()
            if not report:
                st.caption('暂无待确认的关系线索。')
            for person,proofs in report:
                st.text(f'与{person}有 {len(proofs)} 天的共同活动记录；关系待确认。')
                st.caption(' · '.join(f'{day} [M{mid}]' for day,mid in proofs))
        kind = st.radio('显示类别',['全部','语义记忆','情景记忆'],horizontal=True)
        rows = service.memories()
        for row in rows:
            if kind!='全部' and row['kind'] != ('semantic' if kind=='语义记忆' else 'episode'):
                continue
            label = '语义' if row['kind']=='semantic' else ('计划' if row['state']=='plan' else '事件')
            version=row['version']
            with st.expander(f"[M{version['memory_id']}] {label} · {row['text'][:80]}"):
                st.write(row['text'])
                if row.get('derivation_state'):
                    state = row['derivation_state']
                    st.caption({'pending':'等待后台补提取', 'running':'正在补提取关键词与事实',
                                'failed':'后台补提取失败，原文和已保存事实仍可查询'}[state])
                    if state == 'failed' and row['derivation_available'] and st.button(
                            '重试后台提取', key=f"derive_retry_{row['id']}"):
                        service.retry_derivation(row['id'])
                        st.rerun()
                if row['agenda_status']:
                    st.caption('日程状态：'+{'cancelled':'已取消','written':'已写完','completed':'已完成','submitted':'已提交'}[row['agenda_status']])
                if row['related']:
                    st.caption('同一主体及属性的其他记录：'+'、'.join(f'M{i}' for i in row['related']))
                st.caption(f"事件范围：{row['event_start'] or '未指定'} ～ {row['event_end'] or '未指定'}；过期：{row['expires_at'] or '不自动过期'}")
                for source in row['sources']:
                    st.caption(f"原始消息 #{source['message_id']} · {source['created_at']} · 会话 {source['session']}")
                    st.text(source['quote'])
                    if source['text'] != source['quote']:
                        st.text('原始片段：'+source['text'])
                with st.form(f"edit_{row['id']}"):
                    value = st.text_area('修正记忆内容',value=row['text'])
                    save = st.form_submit_button('保存修正')
                    delete = st.form_submit_button('忘掉（含原句重叠记忆）')
                if save or delete:
                    try:
                        if delete:
                            service.forget(row['id'])
                        else:
                            service.correct(current,row,value)
                        reset_context()
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        if not rows:
            st.write('暂无有效记忆。')
    elif page=='性能与上下文':
        st.title(page)
        _, jobs = service.chat_view(current)
        sync_result(service, current, jobs)
        last = st.session_state.get('last')
        if last:
            metrics = last['metrics']
            st.json(metrics)
            st.caption('model_ms 为完整非流式调用耗时，不是首 token 延迟。input_chars 是字符数；真实 token 仅以 usage 为准。')
            usage = metrics['answer_usage']
            cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            st.write('服务商报告的缓存 token：',cached if cached is not None else '未报告')
            used = metrics['answer_mode']=='model'
            if used:
                st.write('发送给回答模型的记忆 ID：',last['ids'])
            else:
                st.caption('本轮由程序生成回执，未向回答模型发送上下文。')
            st.json(last['receipts'])
            if used:
                st.code(json.dumps(last['messages'],ensure_ascii=False,indent=2),language='json')
        else:
            st.write('完成一轮对话后显示。更新/遗忘后，含旧信息的调试内容会清除。')
        logs=service.logs(current)
        if logs:
            with st.expander('本会话逐轮日志'):
                dates=logs
                turn_id=st.selectbox('选择轮次',list(dates),format_func=lambda n:f"#{n} · {dates[n][:19]} UTC")
                record=service.trace(current,turn_id)
                if record:
                    st.json(record,expanded=False)
    else:
        st.title('简序')
        if missing:
            st.warning('请在 .env 或环境变量中配置 '+ '、'.join(missing)+' 后发送消息。')
        chat_history(service, current)
        input_key = 'chat_input_' + current
        st.chat_input('说件想记住的事，或安排一个提醒…', max_chars=6000, key=input_key,
                      disabled=bool(missing), on_submit=submit_input,
                      args=(service, current, input_key, hybrid, strategy, start, end,
                            retrieval_mode=='原版 · BM25 + BGE', evidence_filter_mode))


if __name__=='__main__':
    main()

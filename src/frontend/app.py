"""Wot v3 的 Streamlit 页面。"""
import base64
import math
import sys
import uuid
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from v3.src.backend.service import SecretaryService, configuration
from v3.src.frontend.settings import detail_page, retrieval_controls

MEMORY_CHECK_NOTICE = '我正在查询实际记忆，看看有没有更新'
BEIJING = timezone(timedelta(hours=8))

st.set_page_config(page_title='Wot · 私人秘书',
                   page_icon=str(Path(__file__).with_name('wot.ico')), layout='wide')


@st.cache_resource(max_entries=1)
def get_service(fingerprint, runtime):
    return SecretaryService(runtime)


def reset_context():
    st.session_state.pop('last',None)
    st.session_state.pop('result_of',None)
    st.session_state['previous'] = []


def switch_session():
    st.session_state['session'] = st.session_state['picker']
    close_settings()
    st.session_state.pop('source_revision', None)
    st.session_state.pop('reply_target', None)
    reset_context()


def new_session():
    st.session_state['picker'] = uuid.uuid4().hex[:10]
    switch_session()


@st.cache_data
def portrait_url():
    image = Path(__file__).with_name('wot-portrait.png').read_bytes()
    return 'data:image/png;base64,' + base64.b64encode(image).decode('ascii')


def render_header():
    contours = ''.join(
        f'<path d="M{-85+i*6} {73+i*6}C{26+i*4} {139+i*5},{97+i*3} {45+i*6},{102+i*4} -20 '
        f'M{293+i*6} -22C{283+i*4} 29,{332+i*4} {37+i*4},462 {52+i*5}"/>'
        for i in range(10))
    st.html(f'<header class="wot-hero"><svg viewBox="0 0 432 150" preserveAspectRatio="none" '
            f'aria-hidden="true">{contours}</svg><img src="{portrait_url()}" alt="">'
            '<h1>Wot</h1><p>私人秘书</p></header>')


def refresh_epoch(service):
    epoch = service.epoch()
    if st.session_state.get('epoch') == epoch:
        return False
    reset_context()
    st.session_state.pop('submission_failures', None)
    st.session_state.pop('source_revision', None)
    st.session_state.pop('reply_target', None)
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
    target = st.session_state.get('reply_target')
    changed = refresh_epoch(service)
    if target:
        if not changed:
            send_reply(service, session, target, text)
        return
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


def show_source(service,revision):
    st.subheader('记忆原文')
    st.button('关闭原文', key='close_source', on_click=st.session_state.pop,
              args=('source_revision', None))
    sources, version = service.source(revision)
    if not sources:
        st.info('这条来源已失效。')
        return
    if revision<0:
        st.write(f'原始片段 S{-revision}')
    else:
        st.write(f"M{version['memory_id']} · 版本 {version['version']}")
    for item in sources:
        st.write(f"会话 {item['session']} · 原始消息 #{item['message_id']} · {item['created_at']}")
        st.text(item['quote'])
        if item['text']!=item['quote']:
            st.write('完整原文')
            st.text(item['text'])


def source_link(label, revision, key):
    st.button(label, key=key, on_click=st.session_state.update,
              args=({'source_revision': revision},))


def bubble_details(message):
    row=message.get('details')
    with st.expander('本轮记忆',expanded=False):
        if row:
            for field,label in [('written','本轮记住'),('cited','回复引用')]:
                st.write(f"{label} · {len(row[field])} 条")
                for revision, ref, summary in row[field]:
                    source_link(ref, revision, f"source_{message['id']}_{field}_{revision}")
                    st.write(summary)
        if message.get('intents'):
            st.write('本轮理解')
            for goal in message['intents']:
                st.text('· '+goal)
        if message.get('recall'):
            st.write(message['recall'])
        trail=message.get('retrieval')
        if trail:
            st.write('本轮检索过程')
            for n,step in enumerate(trail['steps'],1):
                st.text(f"{n}. {step['stage']} · {step['count']} 条")
                if step.get('labels'):
                    st.write('、'.join(step['labels']))
                if step.get('summary'):
                    st.write(step['summary'])
            st.write('实际送入回答模型的证据')
            grouped='answer_evidence' in trail and 'supporting_context' in trail
            sections=[(None,trail['evidence'])]
            if grouped:
                core=set(trail['answer_evidence'])
                sections=[('回答依据',[e for e in trail['evidence'] if e[0] in core]),
                          ('辅助背景',[e for e in trail['evidence'] if e[0] not in core])]
            for title,entries in sections:
                if title:
                    st.write(f'{title} · {len(entries)} 条')
                for revision,label,summary in entries:
                    source_link(label, revision, f"sent_{message['id']}_{revision}")
                    st.write(summary)
            if not grouped and not trail['evidence']:
                st.write('无')
        if not row:
            st.write('这条消息没有可用的逐轮记录。')


def local_stamp(raw):
    stamp = datetime.fromisoformat(raw.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(BEIJING)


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
        first_id = job.get('user_id') or min((m['id'] for m in group['messages']), default=float('inf'))
        return local_stamp(raw), first_id

    return sorted(groups.values(), key=stamp)


def reply_button(job, part, excerpt):
    if not job.get('experience_enabled', 'stage_total' in job) or job.get('status') == 'error':
        return
    if st.button('回复', key=f"reply_{job['request_id']}_{part}", icon=':material/reply:'):
        st.session_state['reply_target'] = {
            'session': st.session_state['session'], 'epoch': st.session_state['epoch'],
            'rid': job['request_id'], 'excerpt': excerpt, 'id': uuid.uuid4().hex,
        }
        st.rerun()


def send_reply(service, session, target, text):
    if target['session'] != session or target['epoch'] != service.epoch():
        st.session_state.pop('reply_target', None)
        return
    if target.get('retry') and text != target['retry']:
        target['id'] = uuid.uuid4().hex
    try:
        service.submit_clarification(session, target['rid'], text.strip(), submission_id=target['id'])
    except ValueError as exc:
        target.update(error=str(exc), retry=text)
    except Exception:
        target.update(error='未能确认是否送达，可重试。', retry=text)
    else:
        st.session_state.pop('reply_target', None)


def render_quote_bar(service, session):
    target = st.session_state.get('reply_target')
    if not target:
        return
    # Keep the quote and any retry above the native bottom composer as it grows.
    with st._bottom.container(key='wot_quote'):
        label, cancel = st.columns([4, 1])
        label.text('引用 · ' + ' '.join(target['excerpt'].split())[:80])
        cancel.button('取消引用', on_click=st.session_state.pop, args=('reply_target', None))
        if 'error' in target:
            st.error(target['error'])
            st.text(target['retry'])
            st.button('重试补充', on_click=send_reply, args=(service, session, target, target['retry']))


def render_message(message, show_details=True, reply_to=None, job=None):
    with st.chat_message(message['role']):
        if reply_to:
            st.write(reply_to)
        st.write(message['text'])
        if show_details:
            bubble_details(message)
        if job:
            reply_button(job, message.get('id', 'pending'), message['text'])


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
    if eta is None and state in ('queued', 'running') and job.get('eta_basis'):
        time_label += f"（{job['eta_basis']}）"
    stage = job.get('stage') or {'queued':'等待处理', 'running':'正在处理', 'done':'已完成',
                                 'error':'处理已停止'}.get(state, '')
    total = job.get('stage_total') or 0
    index = job.get('stage_index') or 0
    stage_label = f'执行节点 {index}/{total} · {stage}' if total else f'执行节点 · {stage}'
    clock = min(1, max(0, fraction))
    node = min(1, max(0, index / total)) if total else 0
    # One stable disclosure per request. The native details element remains open while the clock ticks.
    rid = job['request_id']
    with st.container(key=f"turn_progress_{rid}"):
        st.html(f'<div class="ring-values" style="--clock:{clock:.4f}turn;--node:{node:.4f}turn" '
                f'data-time="{clock:.4f}" data-node="{node:.4f}"></div>')
        with st.expander(stage or '执行进度'):
            st.write(time_label)
            st.write(stage_label)


def render_preview(job, visible_requests, *, progress=False):
    preview = job.get('preview')
    question = job.get('clarifying_question')
    clarifications = job.get('clarifications') or []
    if preview or question:
        with st.chat_message('assistant'):
            if preview:
                st.write('初步回答')
                st.write(preview)
            if job['status'] in ('queued', 'running'):
                st.write(MEMORY_CHECK_NOTICE)
            elif job['status'] == 'done':
                st.write('记忆核查已完成。')
            if question:
                st.write(question)
            reply_button(job, 'preview', question or preview)
    if progress:
        render_progress(job)
    for item in clarifications:
        if item.get('followup_id') in visible_requests:
            st.write('已收到补充，后续答复会显示在补充消息下方。')
            continue
        with st.chat_message('user'):
            st.write('对本轮问题的补充')
            st.write(item['text'])


@st.fragment(run_every='1s')
def chat_history(service, current):
    if current != st.session_state.get('session'):
        return
    if refresh_epoch(service):
        # Remove all content belonging to a revoked epoch, including the source panel.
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
    last_date = None
    for group in groups:
        job = group['job'] or {}
        stamp = local_stamp(job.get('submitted_at') or group['messages'][0]['created_at'])
        if stamp.date() != last_date:
            last_date = stamp.date()
            day = '今天' if last_date == datetime.now(BEIJING).date() else stamp.strftime('%Y-%m-%d')
            st.html(f'<div class="wot-day"><time datetime="{last_date}">{day}</time></div>')
        state = job.get('status')
        reply_to = None
        if job.get('parent_id'):
            question = questions.get(job['parent_id'])
            reply_to = f'补充回复 · {question}' if question else '对之前问题的补充'
        users = [m for m in group['messages'] if m['role'] == 'user']
        replies = [m for m in group['messages'] if m['role'] != 'user']
        for message in users:
            render_message(message, show_details=state in (None, 'done'), reply_to=reply_to, job=job)
        if not users and state in ('queued', 'running', 'error') and job.get('text'):
            render_message({'role':'user','text':job['text']}, show_details=False, reply_to=reply_to, job=job)
        if state in ('queued', 'running', 'done') and st.session_state.get('show_receipts', True):
            st.html(f'<div class="wot-receipt">✓ 已接收　{stamp:%H:%M}</div>')
        experience = job.get('experience_enabled', 'stage_total' in job)
        if experience:
            if state == 'done':
                with st.expander('查看初答与补充'):
                    render_preview(job, questions)
                    st.write('执行节点 · 已完成')
            else:
                with st.container(key=f"wot_followup_{job['request_id']}"):
                    render_preview(job, questions, progress=True)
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
            render_message(message, job=job)
    revision = st.session_state.get('source_revision')
    if revision is not None:
        with st.container(key='wot_source_panel'):
            show_source(service, revision)


def close_settings():
    st.session_state['settings_open'] = False
    st.session_state['page'] = '聊天'


def navigate(page):
    st.session_state.pop('source_revision', None)
    st.session_state['page'] = page
    st.session_state['settings_open'] = page != '聊天'


def toggle_theme():
    dark = not st.session_state.get('dark_mode', False)
    st.session_state['dark_mode'] = dark
    st.query_params['theme'] = 'dark' if dark else 'light'


def main():
    fingerprint, runtime, missing = configuration()
    st.html('<style>' + Path(__file__).with_name('wot.css').read_text(encoding='utf-8') + '</style>')
    service = get_service(fingerprint, runtime)
    if 'session' not in st.session_state:
        st.session_state['session'] = next(iter(service.sessions()),uuid.uuid4().hex[:10])
        st.session_state['picker'] = st.session_state['session']
        reset_context()
    refresh_epoch(service)
    current = st.session_state['session']
    dark = st.session_state.setdefault('dark_mode', st.query_params.get('theme') == 'dark')
    opened = st.session_state.get('settings_open', False)
    page = st.session_state.setdefault('page', '聊天')
    with st.container(key='wot_masthead'):
        render_header()
        st.button('设置与详情', icon=':material/menu:', key='open_settings',
                  on_click=st.session_state.update, args=({'settings_open': True},))
        st.button('新建会话', icon=':material/add_comment:', key='new_chat', on_click=new_session)
        st.button('切换白天模式' if dark else '切换暗夜模式', key='switch_theme',
                  icon=':material/light_mode:' if dark else ':material/dark_mode:', on_click=toggle_theme)
    if dark:
        st.html('<span class="wot-night" hidden></span>')
    if opened:
        st.button('返回对话', key='settings_backdrop', on_click=close_settings)
    drawer_key = 'wot_settings_open' if opened else 'wot_settings_closed'
    with st.container(key=drawer_key):
        st.subheader('设置与详情')
        st.button('关闭设置', key='close_settings', on_click=close_settings)
        st.selectbox('会话', list(dict.fromkeys([current]+service.sessions())), key='picker', on_change=switch_session)
        st.checkbox('显示接收回执', value=True, key='show_receipts')
        with st.expander('模型与检索设置'):
            hybrid, retrieval_mode, evidence_filter_mode, start, end = retrieval_controls()
        if opened:
            for label in ('聊天', '已安排事务', '性格配置', '记忆与来源', '性能与上下文'):
                st.button(label, use_container_width=True, type='primary' if label==page else 'secondary',
                          on_click=navigate, args=(label,))
            if page != '聊天':
                detail_page(service, current, page, reset_context, sync_result)
    invalid_range = start and end and start > end
    if invalid_range:
        st.warning('请在设置中调整事件日期，开始日期不能晚于结束日期。')
    if missing:
        st.warning('请在 .env 或环境变量中配置 '+ '、'.join(missing)+' 后发送消息。')
    chat_history(service, current)
    render_quote_bar(service, current)
    input_key = f'chat_input_{current}_{st.session_state["epoch"]}'
    st.chat_input('发消息给 Wot…', max_chars=6000, key=input_key,
                  disabled=bool(missing or invalid_range), on_submit=submit_input,
                  args=(service, current, input_key, hybrid, 'relevance', start, end,
                        retrieval_mode=='原版 · BM25 + BGE', evidence_filter_mode))


if __name__=='__main__':
    main()

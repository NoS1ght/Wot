"""简序 v3 的 Streamlit 页面。"""
import json
import sys
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from v3.src.backend.service import SecretaryService, configuration

st.set_page_config(page_title='简序 · 私人秘书',page_icon='✦',layout='centered')


@st.cache_resource(max_entries=1)
def get_service(fingerprint, runtime):
    return SecretaryService(runtime)


def reset_context():
    st.session_state.pop('last',None)
    st.session_state['previous'] = []


def switch_session():
    st.session_state['session'] = st.session_state['picker']
    reset_context()


def queue_input():
    st.session_state['pending']=st.session_state['input']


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


@st.fragment(run_every='5s')
def chat_history(service,current):
    history=service.history(current)
    if not history and not st.session_state.get('sending'):
        st.subheader('今天有什么事要安排？')
    for message in history:
        message['session']=current
        with st.chat_message(message['role']):
            st.write(message['text'])
            bubble_details(service,message)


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
    .thinking-wheel {display:inline-block;width:1rem;height:1rem;vertical-align:middle;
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
                         'source':'按原文核验证据（实验）', 'all':'全部候选（对照）'}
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
    if st.session_state.get('epoch') != service.epoch():
        reset_context()
        st.session_state['epoch'] = service.epoch()
    current = st.session_state['session']
    with st.sidebar:
        if st.button('新建会话',use_container_width=True):
            current = uuid.uuid4().hex[:10]
            st.session_state['session'] = current
            st.session_state['picker'] = current
            reset_context()
            st.rerun()
        st.selectbox('会话',list(dict.fromkeys([current]+service.sessions())),key='picker',on_change=switch_session)
    text=st.session_state.pop('pending',None)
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
        st.session_state['sending']=bool(text)
        chat_history(service,current)
        if 'notice' in st.session_state:
            with st.chat_message('assistant'):
                st.write(st.session_state.pop('notice'))
        if text:
            with st.chat_message('user'):
                st.write(text)
            reply_slot=st.empty()
            with reply_slot.container():
                with st.chat_message('assistant'):
                    status = st.empty()
                    def show_progress(stage):
                        status.markdown(f'<span class="thinking-wheel" role="status"></span> {stage}',unsafe_allow_html=True)
                    show_progress('正在处理消息')
        st.chat_input('说件想记住的事，或安排一个提醒…',max_chars=6000,key='input',on_submit=queue_input,disabled=bool(text or missing))
        if text:
            st.session_state.pop('last',None)
            try:
                result=service.turn(current,text,st.session_state.get('previous',[]),hybrid,
                                   strategy=strategy,start=start,end=end,progress=show_progress,
                                   original_retrieval=retrieval_mode=='原版 · BM25 + BGE',
                                   evidence_filter_mode=evidence_filter_mode)
            except Exception as exc:
                if st.session_state.get('epoch') != service.epoch():
                    reset_context()
                st.session_state['notice']=str(exc)
            else:
                st.session_state['previous']=result['ids']
                st.session_state['epoch']=result['epoch']
                if result['mutated']:
                    reset_context()
                    st.session_state.pop('notice',None)
                else:
                    st.session_state['last']=result
            reply_slot.empty()
            st.rerun()


if __name__=='__main__':
    main()

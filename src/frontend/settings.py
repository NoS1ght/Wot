"""Wot 设置抽屉中的真实配置和管理页面。"""
import json

import streamlit as st


def retrieval_controls():
    hybrid = st.checkbox('使用向量检索', value=True, key='hybrid')
    retrieval_mode = st.selectbox('向量检索方案', ['Qwen3-Embedding-0.6B · 单向量', '原版 · BM25 + BGE'],
                                  key='retrieval_mode', disabled=not hybrid)
    filter_labels = {None:'按服务配置', 'llm':'分批筛选', 'joint':'分批筛选＋跨批复核',
                     'source':'按原文核验证据（实验）', 'fast':'快速筛选（同批候选）', 'all':'全部候选（对照）'}
    evidence_filter_mode = st.selectbox('送入回答的证据', list(filter_labels),
                                        format_func=filter_labels.get, key='evidence_filter_mode')
    st.write('分批筛选会调用管理模型核验证据；候选多时耗时会增加。')
    start = end = None
    if st.checkbox('按事件日期筛选'):
        start = st.date_input('开始日期')
        end = st.date_input('结束日期')
        if start>end:
            st.error('开始日期不能晚于结束日期。')
    st.write('日期筛选检查事件范围，长期事实仍可入选。计划的月份范围不表示整月都在目的地。')
    return hybrid, retrieval_mode, evidence_filter_mode, start, end


def detail_page(service, current, page, reset_context, sync_result):
    if page=='已安排事务':
        pending = service.pending_tasks()
        st.title('已安排事务')
        st.write('按北京时间排列 · 到期后投递到创建提醒的会话')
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
        st.write('从你明确表达的沟通习惯中总结。在「记忆与来源」中可查看或撤销对应记忆。')
        for item in learned:
            st.write(f"· {item['summary']}　[M{item['id']}]")
        if not learned:
            st.write('尚无交流偏好。试着告诉我“以后回答简短一些”。')
    elif page=='记忆与来源':
        st.title(page)
        st.write('遗忘会移除原句重叠的记忆并隐藏原始整段；独立原句支持的事实保留。失效版本不再检索。')
        with st.expander('空闲整理报告'):
            report = service.review_report()
            if not report:
                st.write('暂无待确认的关系线索。')
            for person,proofs in report:
                st.text(f'与{person}有 {len(proofs)} 天的共同活动记录；关系待确认。')
                st.write(' · '.join(f'{day} [M{mid}]' for day,mid in proofs))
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
                    st.write({'pending':'等待后台补提取', 'running':'正在补提取关键词与事实',
                                'failed':'后台补提取失败，原文和已保存事实仍可查询'}[state])
                    if state == 'failed' and row['derivation_available'] and st.button(
                            '重试后台提取', key=f"derive_retry_{row['id']}"):
                        service.retry_derivation(row['id'])
                        st.rerun()
                if row['agenda_status']:
                    st.write('日程状态：'+{'cancelled':'已取消','written':'已写完','completed':'已完成','submitted':'已提交'}[row['agenda_status']])
                if row['related']:
                    st.write('同一主体及属性的其他记录：'+'、'.join(f'M{i}' for i in row['related']))
                st.write(f"事件范围：{row['event_start'] or '未指定'} ～ {row['event_end'] or '未指定'}；过期：{row['expires_at'] or '不自动过期'}")
                for source in row['sources']:
                    st.write(f"原始消息 #{source['message_id']} · {source['created_at']} · 会话 {source['session']}")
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
            st.write('model_ms 为完整非流式调用耗时，不是首 token 延迟。input_chars 是字符数；真实 token 仅以 usage 为准。')
            usage = metrics['answer_usage']
            cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            st.write('服务商报告的缓存 token：',cached if cached is not None else '未报告')
            used = metrics['answer_mode']=='model'
            if used:
                st.write('发送给回答模型的记忆 ID：',last['ids'])
            else:
                st.write('本轮由程序生成回执，未向回答模型发送上下文。')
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

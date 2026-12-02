"""Streamlit 界面回归，隔离数据，注入固定模型回包。"""
import os
import re
import tempfile
import time
import unittest
from contextlib import closing
from threading import Event
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from v3.src.backend.service import SecretaryService
from v3.src.backend.store import Store


def progress_rings(app):
    values = []
    for item in app.get('html'):
        match = re.search(r'data-time="([\d.]+)" data-node="([\d.]+)"', item.proto.body)
        if match:
            values.append(tuple(map(float, match.groups())))
    return values


class ConcurrentInterfaceTests(unittest.TestCase):
    def test_progress_and_targeted_clarifications_with_retries_and_privacy_reset(self):
        service = Mock()
        service.epoch.return_value = 2
        service.sessions.return_value = ['s']
        service.pending_tasks.return_value = []
        service.turn_result.return_value = None
        stamp = '2026-12-01T00:00:01Z'
        jobs, history = [], []
        for n, rid in enumerate(('a', 'b'), 1):
            text = f'原始请求{rid}'
            jobs.append(dict(request_id=rid, status='running', text=text, submitted_at=stamp,
                             user_id=n, experience_enabled=True, preview=f'初答{rid}',
                             clarifying_question=f'具体日期{rid}？', clarifications=[], stage_index=n,
                             stage_total=4, stage='正在检索', eta_seconds=None, time_fraction=0.0,
                             eta_basis='同模型样本不足'))
            history.append(dict(id=n, role='user', text=text, created_at=stamp, request_id=rid))
        jobs[0].update(eta_seconds=5.4, time_fraction=.25, eta_basis='同模型历史耗时')
        service.chat_view.return_value = (history, jobs)
        script = str(Path(__file__).resolve().parents[1] / 'src/frontend/app.py')
        with patch('v3.src.backend.service.SecretaryService', return_value=service), patch(
                'v3.src.backend.service.configuration', return_value=('progress-ui-test', '', [])):
            app = AppTest.from_file(script, default_timeout=15).run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertFalse(any(b.label == '性格配置' for b in app.button))
            app.button(key='switch_theme').click().run()
            self.assertEqual(app.button(key='switch_theme').label, '切换白天模式')
            app.button(key='open_settings').click().run()
            self.assertTrue(any(b.label == '性格配置' for b in app.button))
            app.checkbox(key='show_receipts').uncheck().run()
            app.button(key='close_settings').click().run()
            self.assertFalse(any('class="wot-receipt"' in el.proto.body for el in app.get('html')))
            self.assertEqual(progress_rings(app), [(.25, .25), (0, .5)])
            labels = [m.value for m in app.markdown]
            self.assertIn('预计剩余约 6 秒', labels)
            self.assertTrue(any('暂无估算' in line and '同模型样本不足' in line for line in labels))
            self.assertIn('执行节点 2/4 · 正在检索', labels)
            self.assertEqual([m.value for m in app.markdown if m.value.startswith(('原始请求', '初答', '具体日期'))],
                             ['原始请求a', '初答a', '具体日期a？', '原始请求b', '初答b', '具体日期b？'])
            self.assertEqual(sum(c.value == '我正在查询实际记忆，看看有没有更新' for c in app.markdown), 2)

            jobs[1].update(status='done', stage_index=4, stage='已完成', answer_id=3)
            history.append(dict(id=3, role='assistant', text='最终答复b', created_at=stamp, request_id='b'))
            app.run()
            self.assertEqual(sum(c.value == '我正在查询实际记忆，看看有没有更新' for c in app.markdown), 1)
            self.assertIn('记忆核查已完成。',
                          [c.value for c in app.markdown])
            self.assertFalse(app.chat_input[0].disabled)
            app.button(key='reply_a_preview').click().run()
            self.assertTrue(any('具体日期a？' in label.value for label in app.text))
            next(b for b in app.button if b.label == '取消引用').click().run()
            self.assertNotIn('reply_target', app.session_state.filtered_state)
            app.chat_input[0].set_value('另一件事').run()
            self.assertEqual(service.submit_turn.call_args.args[:2], ('s', '另一件事'))
            service.submit_clarification.assert_not_called()

            app.button(key='reply_b_preview').click().run()
            self.assertTrue(any('具体日期b？' in label.value for label in app.text))
            service.submit_clarification.side_effect = OSError('连接中断')
            app.chat_input[0].set_value('仅指周五').run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertTrue(app.error)
            self.assertEqual(service.submit_clarification.call_args.args, ('s', 'b', '仅指周五'))
            first_id = service.submit_clarification.call_args.kwargs['submission_id']
            def accept(sid, rid, text, *, submission_id):
                jobs[1]['clarifications'].append({'text': text, 'followup_id':'new'})
                jobs.append(dict(request_id='new', parent_id=rid, user_id=4, status='queued', text=text,
                                 submitted_at=stamp, experience_enabled=True, stage_total=4, stage_index=0))
                return {'mode':'followup', 'followup_id':'new'}
            service.submit_clarification.side_effect = accept
            next(b for b in app.button if b.label == '重试补充').click().run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertEqual(service.submit_clarification.call_args.kwargs['submission_id'], first_id)
            self.assertEqual([m.value for m in app.markdown].count('仅指周五'), 1)
            self.assertIn('补充回复 · 具体日期b？', [c.value for c in app.markdown])
            self.assertNotIn('reply_target', app.session_state.filtered_state)
            app.run()
            self.assertEqual(service.submit_clarification.call_count, 2)
            self.assertEqual(service.submit_turn.call_count, 1)
            self.assertFalse(app.chat_input[0].disabled)

            app.button(key='reply_a_preview').click().run()
            service.epoch.return_value = 3
            jobs.clear()
            history.clear()
            app.chat_input[0].set_value('私密草稿').run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertNotIn('reply_target', app.session_state.filtered_state)
            self.assertEqual(service.submit_turn.call_count, 1)
            self.assertEqual(service.submit_clarification.call_count, 2)
            self.assertFalse(progress_rings(app))
            self.assertFalse(any('仅指周五' in m.value or '初答' in m.value for m in app.markdown))

    def test_identical_text_same_timestamp_and_legacy_message(self):
        from v3.src.frontend.app import chat_groups

        when='2026-11-30T00:00:00Z'
        jobs=[dict(request_id='first',user_id=2,answer_id=None,status='running',submitted_at=when),
              dict(request_id='second',user_id=3,answer_id=4,status='done',submitted_at=when)]
        old=dict(id=1,role='assistant',text='之前的提醒',created_at=when)
        history=[old,dict(id=3,role='user',text='再查一下',created_at=when),
                 dict(id=4,role='assistant',text='第二次查询结果',created_at=when)]
        groups=chat_groups(history,jobs)
        self.assertEqual(groups[0]['messages'],[old])
        self.assertEqual(groups[1]['job']['request_id'],'first')
        self.assertEqual(groups[2]['job']['request_id'],'second')
        self.assertEqual([m['id'] for m in groups[2]['messages']], [3,4])
        # Before the first answer is ready its user can also appear in durable history.
        history.append(dict(id=2,role='user',text='再查一下',created_at=when))
        self.assertEqual([[m['id'] for m in g['messages']] for g in chat_groups(history,jobs)],
                         [[1],[2],[3,4]])

    def test_running_turns_accept_input_pair_replies_and_isolate_sessions(self):
        # Drive job transitions directly. This test exercises the UI contract
        # without timing assumptions about the worker pool or model latency.
        service = Mock()
        current_epoch = [0]
        sessions, timelines, jobs, results = [], {}, {}, {}
        service.epoch.side_effect = lambda: current_epoch[0]
        service.sessions.side_effect = lambda: list(sessions)
        service.pending_tasks.return_value = []
        service.chat_view.side_effect = lambda sid: (timelines.get(sid, []), jobs.get(sid, []))
        service.turn_result.side_effect = lambda sid,rid: results.get((sid,rid))
        captured = []

        def submit(sid, text, previous, hybrid, *, request_id, **settings):
            if sid not in sessions:
                sessions.append(sid)
            n = len(captured)+1
            stamp = f'2026-11-30T00:00:{n:02d}+00:00'
            job = dict(request_id=request_id, text=text, user_id=n, answer_id=None, stage='处理中',
                       status='running', error='', submitted_at=stamp)
            jobs.setdefault(sid, []).append(job)
            timelines.setdefault(sid, []).append(dict(id=n, role='user', text=text, created_at=stamp,
                                                       request_id=request_id))
            captured.append((sid,request_id,previous,settings))
            return request_id
        service.submit_turn.side_effect = submit

        def finish(i, text):
            sid,rid,_,_ = captured[i]
            job = next(j for j in jobs[sid] if j['request_id']==rid)
            mid = 100+i
            job.update(status='done',answer_id=mid)
            timelines[sid].append(dict(id=mid,role='assistant',text=text,created_at='2026-11-30T00:01:01+00:00',
                                       request_id=rid,details={'written':[], 'cited':[]}))
            results[(sid,rid)] = dict(answer=text,epoch=current_epoch[0],mutated=False,ids=[mid])

        script = str(Path(__file__).resolve().parents[1] / 'src/frontend/app.py')
        with patch('v3.src.backend.service.SecretaryService', return_value=service), patch(
                'v3.src.backend.service.configuration',return_value=('ui-overlap-fixture','not-a-real-database',[])):
            app = AppTest.from_file(script,default_timeout=15).run()
            def send(text):
                app.chat_input[0].set_value(text).run()
                self.assertFalse(app.exception,str(app.exception))
                self.assertFalse(app.chat_input[0].disabled)
            send('先问的问题')
            app.button(key='open_settings').click().run()
            app.selectbox(key='evidence_filter_mode').select('fast').run()
            app.button(key='close_settings').click().run()
            send('后问的问题')
            self.assertIsNone(captured[0][3]['evidence_filter_mode'])
            self.assertEqual(captured[1][3]['evidence_filter_mode'],'fast')
            self.assertEqual(len(captured),2)
            self.assertEqual(len(app.chat_message),2)
            self.assertEqual(sum('role="status"' in m.value for m in app.markdown),2)
            self.assertNotEqual(captured[0][1],captured[1][1])
            first_session=captured[0][0]
            self.assertEqual(captured[1][0],first_session)
            finish(1,'后问先答')
            app.run()
            visible=[x.value for x in app.markdown]
            self.assertLess(visible.index('先问的问题'),visible.index('后问的问题'))
            self.assertLess(visible.index('后问的问题'),visible.index('后问先答'))
            self.assertEqual(app.session_state['last']['answer'],'后问先答')
            finish(0,'先问后答')
            app.run()
            visible=[x.value for x in app.markdown]
            self.assertLess(visible.index('先问的问题'),visible.index('先问后答'))
            self.assertLess(visible.index('先问后答'),visible.index('后问的问题'))
            self.assertEqual(app.session_state['last']['answer'],'后问先答')
            send('后续问题')
            self.assertEqual(captured[2][2],[101])
            jobs[first_session][2].update(status='error',error='本轮处理失败')
            app.run()
            self.assertTrue(any('本轮处理失败' in m.value and 'role="alert"' in m.value for m in app.markdown))
            next(b for b in app.button if b.label=='新建会话').click().run()
            app.run()
            self.assertNotIn('last', app.session_state)
            self.assertFalse(any('本轮处理失败' in m.value for m in app.markdown))
            self.assertFalse(any(x.value=='后问先答' for x in app.markdown))
            send('另一个会话')
            self.assertNotEqual(captured[-1][0],first_session)
            self.assertEqual(captured[-1][2],[])
            app.button(key='open_settings').click().run()
            app.selectbox(key='picker').select(first_session).run()
            self.assertEqual(app.session_state['last']['answer'],'后问先答')
            current_epoch[0] += 1
            timelines[first_session]=[]
            jobs[first_session]=[]
            app.run()
            self.assertNotIn('last',app.session_state)
            self.assertFalse(any(x.value=='后问先答' for x in app.markdown))
            self.assertEqual(service.submit_turn.call_count,4)


class InterfaceTests(unittest.TestCase):
    def test_real_workers_pair_overlapping_replies_after_switching_back_to_legacy_chat(self):
        entered, release = Event(), Event()
        opened = []
        class TrackedService(SecretaryService):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                opened.append(self)

        def reply(messages):
            if '慢问题' in messages[-1]['content']:
                entered.set()
                if not release.wait(15):
                    raise RuntimeError('慢问题等待测试释放超时')
                return '慢问题的回答', {}
            return '快问题的回答', {}

        def wait_done(service, text):
            deadline = time.monotonic()+8
            while time.monotonic()<deadline:
                for job in service.chat_view('legacy')[1]:
                    if job['text']==text and job['status'] in ('done','error'):
                        self.assertEqual(job['status'],'done',job['error'])
                        return
                time.sleep(.03)
            self.fail(f'未收到 {text} 的回答')

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with closing(Store(path/'data/live.sqlite3', path/'logs/turns.sqlite3')) as old:
                old.commit('legacy','没有请求编号的旧消息',[])
                old.add_answer('legacy','没有请求编号的旧回复')
            env = dict(MEMORY_V3_RUNTIME=tmp, MANAGER_MODEL='test', ANSWER_MODEL='test',
                       MANAGER_BASE_URL='http://test.invalid', ANSWER_BASE_URL='http://test.invalid')
            with patch.dict(os.environ,env), patch('v3.src.backend.service.SecretaryService',TrackedService), patch(
                    'v3.src.backend.models.Client',autospec=True) as factory:
                client=factory.return_value
                client.session=Mock()
                client.preliminary.return_value=({'reply':'我先核对现有记录。','question':'具体是哪一天？'}, {})
                client.decompose.return_value=([],{})
                client.plan.return_value=([],{})
                client.reply.side_effect=reply
                try:
                    script=str(Path(__file__).resolve().parents[1]/'src/frontend/app.py')
                    app=AppTest.from_file(script,default_timeout=8).run()
                    self.assertEqual(app.session_state['session'],'legacy')
                    app.button(key='open_settings').click().run()
                    app.checkbox(key='hybrid').uncheck().run()
                    app.button(key='close_settings').click().run()
                    app.chat_input[0].set_value('慢问题').run()
                    self.assertTrue(entered.wait(4))
                    app.run()
                    self.assertEqual(len(progress_rings(app)), 1)
                    self.assertIn('我正在查询实际记忆，看看有没有更新', [c.value for c in app.markdown])
                    self.assertFalse(app.chat_input[0].disabled)
                    app.chat_input[0].set_value('快问题').run()
                    wait_done(opened[-1],'快问题')
                    app.run()
                    text=[m.value for m in app.markdown]
                    self.assertIn('快问题的回答',text)
                    self.assertNotIn('慢问题的回答',text)
                    next(b for b in app.button if b.label=='新建会话').click().run()
                    release.set()
                    wait_done(opened[-1],'慢问题')
                    app.run()
                    self.assertFalse(app.chat_message)
                    app.button(key='open_settings').click().run()
                    app.selectbox(key='picker').select('legacy').run()
                    self.assertFalse(app.exception,str(app.exception))
                    expected=['没有请求编号的旧消息','没有请求编号的旧回复','慢问题','慢问题的回答','快问题','快问题的回答']
                    self.assertEqual([m.value for m in app.markdown if m.value in expected],expected)
                    self.assertEqual(app.session_state['last']['answer'],'快问题的回答')
                    slow = next(j for j in opened[-1].chat_view('legacy')[1] if j['text']=='慢问题')
                    app.button(key=f"reply_{slow['request_id']}_{slow['answer_id']}").click().run()
                    app.chat_input[0].set_value('只看周五').run()
                    wait_done(opened[-1],'只看周五')
                    app.run()
                    self.assertFalse(app.exception, str(app.exception))
                    self.assertEqual(sum(m.value=='只看周五' for m in app.markdown), 1)
                    child = next(j for j in opened[-1].chat_view('legacy')[1] if j['text']=='只看周五')
                    self.assertEqual(child['parent_id'], slow['request_id'])
                finally:
                    release.set()
                    for service in opened:
                        service.close()

    def test_chat_recall_forget_and_sources(self):
        opened=[]
        submitted=[]
        class TrackedService(SecretaryService):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                opened.append(self)

            def submit_turn(self,session,text,*args,**kwargs):
                rid = super().submit_turn(session,text,*args,**kwargs)
                submitted.append((self,session,rid))
                return rid
        with tempfile.TemporaryDirectory() as tmp:
            try:
                env={'MEMORY_V3_RUNTIME':tmp,'MANAGER_MODEL':'test','ANSWER_MODEL':'test',
                     'MANAGER_BASE_URL':'http://test.invalid','ANSWER_BASE_URL':'http://test.invalid'}
                with patch.dict(os.environ,env), patch('v3.src.backend.service.SecretaryService',TrackedService), patch('v3.src.backend.models.Client',autospec=True) as factory:
                    client=factory.return_value
                    client.session=Mock()
                    client.preliminary.return_value=({'reply':'我先核对现有记录。','question':'需要限定日期吗？'}, {})
                    client.decompose.return_value=([],{})
                    client.reply.return_value=('已查询。',{})
                    client.plan.return_value=([],{})
                    app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'src/frontend/app.py'),default_timeout=30).run()
                    self.assertFalse(app.exception)
                    with patch.dict(os.environ,{'MANAGER_MODEL':''}):
                        app.run()
                        self.assertTrue(app.chat_input[0].disabled)
                        self.assertTrue(any('MANAGER_MODEL' in w.value for w in app.warning))
                    app.run()
                    app.button(key='open_settings').click().run()
                    app.checkbox(key='hybrid').uncheck().run()
                    app.button(key='close_settings').click().run()
                    def send(text,*operations,answer='已查询。'):
                        client.plan.return_value=(list(operations),{})
                        client.reply.return_value=(answer,{})
                        prior_submissions = len(submitted)
                        epoch = app.session_state['epoch']
                        app.chat_input[0].set_value(text).run()
                        self.assertEqual(len(submitted), prior_submissions + 1, str(app.exception))
                        service, session, rid = submitted[-1]
                        deadline = time.monotonic()+15
                        while time.monotonic()<deadline:
                            job = next((j for j in service.chat_view(session)[1] if j['request_id']==rid), None)
                            if job and job['status'] in ('done','error') or not job and service.epoch()!=epoch:
                                break
                            time.sleep(.03)
                        else:
                            self.fail(f'请求 {rid} 没有完成')
                        app.run()
                        self.assertFalse(app.exception,str(app.exception))
                        self.assertFalse(app.error,str(app.error))
                    send('我住在北京',dict(action='ADD',kind='semantic',text='我住在北京',quote='我住在北京'),answer='已记住 [M1]')
                    details=[e for e in app.expander if e.label=='本轮记忆']
                    self.assertEqual(len(details),2)
                    origin=next(b for b in app.button if b.label=='M1')
                    origin.click().run()
                    self.assertFalse(app.exception,str(app.exception))
                    self.assertTrue(any(t.value=='我住在北京' for t in app.text))
                    self.assertEqual(app.session_state['source_revision'], 1)
                    self.assertFalse(app.chat_input[0].disabled)
                    app.button(key='close_source').click().run()
                    self.assertNotIn('source_revision', app.session_state.filtered_state)
                    self.assertFalse(any(t.value=='我住在北京' for t in app.text))
                    next(b for b in app.button if b.label=='M1').click().run()
                    send('今天我和小李去了咖啡店，我点了拿铁觉得太甜。我平时更喜欢不加糖的美式。小李喜欢拿铁。',
                         dict(action='ADD',kind='episode',text='在咖啡店点了拿铁',quote='我点了拿铁觉得太甜'),
                         dict(action='ADD',kind='semantic',text='偏好不加糖的美式',quote='我平时更喜欢不加糖的美式'))
                    def navigate(page):
                        if not app.session_state.filtered_state.get('settings_open'):
                            app.button(key='open_settings').click().run()
                        next(b for b in app.button if b.label==page).click().run()
                        self.assertFalse(app.exception,str(app.exception))
                    self.assertFalse(any('语义' in e.label for e in app.expander))
                    navigate('记忆与来源')
                    self.assertNotIn('source_revision', app.session_state.filtered_state)
                    self.assertTrue(any('语义' in e.label for e in app.expander))
                    self.assertTrue(any('事件' in e.label for e in app.expander))
                    navigate('性格配置')
                    app.text_area[0].set_value('温和，先给结论。').run()
                    next(b for b in app.button if b.label=='保存提示词').click().run()
                    navigate('聊天')
                    next(b for b in app.button if b.label=='新建会话').click().run()
                    app.run()
                    send('我那次点了什么拿铁',answer='你点了拿铁 [M2]')
                    self.assertTrue(any('拿铁' in m.value for m in app.markdown))
                    navigate('记忆与来源')
                    # 确认原始引用可见。
                    self.assertTrue(any('拿铁' in t.value for t in app.text))
                    navigate('聊天')
                    self.assertIn('温和，先给结论。',app.session_state['last']['messages'][0]['content'])
                    send('忘掉全部',*[dict(action='DELETE',target_id=i) for i in (1,2,3)],dict(action='CLEAR_CONTEXT'))
                    self.assertEqual(opened[-1].memories(),[])
                    self.assertFalse(app.code and any('记忆证据' in c.value for c in app.code))
                    send('我住在哪里')
                    self.assertEqual(opened[-1].memories(),[])
            finally:
                for service in opened:
                    service.close()


if __name__=='__main__':
    unittest.main()

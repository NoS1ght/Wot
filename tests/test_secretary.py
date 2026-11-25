"""隔离数据库验证性格、事务及独立调度进程。"""
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from datetime import datetime, timedelta
from pathlib import Path

from v3.src.backend.engine import Engine
from v3.src.backend.models import Client
from v3.src.backend.secretary import LOCAL, deliver, profile, tasks
from v3.src.backend.store import Store


class SecretaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name)/'secretary.db')
        self.addCleanup(self.store.close)
        client=Mock(spec=Client)
        client.decompose.return_value=([],{})
        client.plan.return_value=([],{})
        client.reply.return_value=('已收到。',{})
        self.engine = Engine(self.store,client)
        tomorrow=datetime.now(LOCAL)+timedelta(days=1)
        self.create_reminder=dict(action='TASK_CREATE',title='交周报',due=tomorrow.replace(hour=9,minute=0).isoformat())
        self.move_reminder=dict(action='TASK_MOVE',id=1,due=tomorrow.replace(hour=10,minute=30).isoformat())

    def turn(self,text,*operations):
        self.engine.client.plan.return_value=(list(operations),{})
        return self.engine.turn('原会话',text,hybrid=False)

    def test_cross_session_deadline_with_empty_reminders(self):
        for day in (19,20,21,22,23,24,25):
            title = '编译作业提交' if day==20 else f'第{day}日考试'
            stamp = f'2026-11-{day}'
            self.store.commit('旧会话',title,[dict(action='ADD',kind='episode',state='plan',
                text=title,quote=title,event_start=stamp,event_end=stamp)])
        with patch('v3.src.backend.engine.clock',return_value={'today':'2026-11-18'}), patch.object(
                self.engine.client,'plan',return_value=([{'action':'TASK_LIST'}],{})):
            result = self.engine.turn('全新会话','最近一周有什么事件要截止',hybrid=False,top_k=1)
        self.assertIn('编译作业提交',[item['text'] for item in result['memories']])
        self.assertEqual(len(result['metrics']['date_candidates']),6)
        self.assertEqual(result['metrics']['matched_plans'],1)
        self.assertEqual(result['metrics']['answer_mode'],'model')
        self.assertNotIn('第25日考试',result['answer'])
        self.assertEqual(len(result['ids']),1)
        reminder=self.turn('查看提醒',dict(action='TASK_LIST'))
        self.assertEqual(reminder['metrics']['answer_mode'],'task_receipt')
        self.assertFalse(reminder['ids'])

    def test_trace_cleanup_and_week_bounds(self):
        from v3.src.backend.calendar_query import calendar_window
        self.assertEqual(calendar_window('本周考试','2026-11-18'),('2026-11-16','2026-11-22'))
        self.assertEqual(calendar_window('未来七天','2026-11-18'),('2026-11-18','2026-11-24'))
        self.turn('我住在北京',dict(action='ADD',kind='semantic',text='我住在北京',quote='我住在北京'))
        trace=self.store.db.execute('SELECT trace FROM turn_context').fetchone()[0]
        self.assertIn('北京',trace)
        self.turn('忘掉全部',dict(action='DELETE',target_id=1))
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM turn_context').fetchone()[0],0)

    def test_manager_intent_overrides_calendar_words(self):
        note='用户给助手起了一个特别的昵称'
        self.store.commit('别的会话',note,[dict(action='ADD',kind='semantic',text=note,quote=note)])
        intent=dict(target='memory',query='助手昵称',date_role='ignore',start=None,end=None)
        with patch.object(self.engine.client,'plan',return_value=([],{'retrieval_intent':intent})):
            r=self.engine.turn('空会话','下周你有什么称呼？',hybrid=False)
        self.assertEqual(r['metrics']['selection'],'adaptive')
        self.assertEqual(r['metrics']['distribution'][0]['id'],1)
        self.assertEqual(len(r['messages']),3)
        self.assertEqual(r['receipts'],[])

    def test_task_lifecycle(self):
        self.assertIn('已安排',self.turn('明天 09:00 提醒我交周报',self.create_reminder)['answer'])
        day=self.create_reminder['due'][:10]
        agenda=self.turn('明天有什么安排',dict(action='TASK_LIST',start=day,end=day))
        self.assertIn('交周报',agenda['receipts'][0]['message'])
        self.assertIn('交周报',agenda['messages'][-1]['content'])
        self.assertIn('10:30',self.turn('提醒 #1 改到明天 10:30',self.move_reminder)['answer'])
        self.assertIn('已取消',self.turn('取消提醒 #1',dict(action='TASK_CANCEL',id=1))['answer'])
        self.assertEqual(tasks(self.store.db),[])

    def test_reminders_with_identical_titles_and_times_keep_their_own_plans(self):
        ids=[]
        for title in ('工作坊','研讨课'):
            r,_=self.store.commit('s',title,[dict(action='ADD',kind='episode',state='plan',text=title,quote=title)])
            ids.append(r[0]['id'])
        for linked in [ids[0],ids[1],None,ids[1]]:
            op=dict(self.create_reminder,title='带材料')
            if linked is not None:op['plan_id']=linked
            self.store.commit('s','提醒我',[op])
        self.assertEqual(len(tasks(self.store.db)),3)
        self.store.commit('s','取消工作坊',[dict(action='PLAN_STATUS',target_id=ids[0],status='cancelled',quote='取消工作坊')])
        self.assertEqual([r['id'] for r in tasks(self.store.db)],[2,3])

    def test_relative_reminder_requires_one_plan_even_when_deadlines_match(self):
        from v3.src.backend.secretary import apply_after_lookup
        ids=[]
        for title in ('采购表','签到表'):
            raw=title+'在2099-03-03 10:00截止'
            receipts,_=self.store.commit('seed',raw,[dict(action='ADD',kind='episode',state='plan',text=raw,
                quote=raw,event_start='2099-03-03',event_end='2099-03-03',time_kind='deadline',certainty='confirmed',
                facts=[dict(subject=title,relation='deadline',object='2099-03-03',quote=raw)])])
            ids.append(receipts[0]['id'])
        op=dict(action='TASK_CREATE',title='提醒交表',offset_minutes=-30)
        reports={'q':dict(answer_status='found',coverage='complete')}
        def apply(action,targets):
            return apply_after_lookup(self.store,'s',action,['q'],reports,[dict(intent_id='q',outcome={'exact_ids':targets})])
        self.assertEqual(apply(op,ids)['action'],'TASK_ASK')
        self.assertEqual(tasks(self.store.db),[])
        self.assertEqual(apply(op,ids[:1])['action'],'TASK_CREATE')
        self.assertEqual(apply(dict(op,action='TASK_MOVE',id=1),ids[1:])['action'],'TASK_MOVE')
        self.store.commit('s','取消采购表',[dict(action='PLAN_STATUS',target_id=ids[0],status='cancelled',quote='取消采购表')])
        self.assertEqual(len(tasks(self.store.db)),1)
        self.store.commit('s','取消签到表',[dict(action='PLAN_STATUS',target_id=ids[1],status='cancelled',quote='取消签到表')])
        self.assertEqual(tasks(self.store.db),[])

    def test_background_delivery_after_restart(self):
        when = datetime.now(LOCAL)+timedelta(days=1)
        self.turn('明天 09:00 提醒我交周报',self.create_reminder)
        self.turn('提醒 #1 改到明天 10:30',self.move_reminder)
        # 模拟进程恢复时已错过触发时刻。
        with self.store.db:
            self.store.db.execute('UPDATE tasks SET due=?',((when-timedelta(days=2)).isoformat(timespec='seconds'),))
        for _ in range(2):
            subprocess.run([sys.executable,'-m','v3.src.backend.scheduler',self.store.path],check=True,timeout=10)
        messages=self.store.history('原会话',30)
        self.assertEqual(sum(m['text'].startswith('到期提醒') for m in messages),1)
        self.assertEqual(tasks(self.store.db),[])

    def test_repeat_and_atomicity(self):
        self.turn('每天 09:00 提醒我整理待办',dict(self.create_reminder,title='整理待办',repeat='daily'))
        task = tasks(self.store.db)[0]
        due = datetime.fromisoformat(task['due'])
        start = (due+timedelta(days=7)).date().isoformat()
        receipts,_ = self.store.commit('a','查询',[dict(action='TASK_LIST',start=start,end=start)])
        self.assertIn(start,receipts[0]['message'])
        deliver(self.store.db,due+timedelta(days=3,hours=1))
        self.assertEqual(datetime.fromisoformat(tasks(self.store.db)[0]['due']),due+timedelta(days=4))
        with self.assertRaises(ValueError):
            self.store.commit('a','取消',[dict(action='TASK_CANCEL',id=1),dict(action='TASK_CANCEL',id=999)])
        self.assertEqual(len(tasks(self.store.db)),1)

    def test_conflicting_add_replaces_existing_slot(self):
        for city in ('北京','上海'):
            text='我住在'+city
            self.store.commit('a',text,[dict(action='ADD',kind='semantic',slot='user.residence',text=text,quote=text)])
        self.assertEqual([r['text'] for r in self.store.memories()],['我住在上海'])

    def test_learn_update_forget(self):
        self.turn('以后回答简短一些',dict(action='ADD',kind='semantic',text='以后回答简短一些',quote='以后回答简短一些',style='简短',slot='style.length'))
        self.assertIn('简短',profile(self.store.db)[1][0]['summary'])
        self.turn('以后回答详细一些',dict(action='UPDATE',target_id=1,kind='semantic',text='以后回答详细一些',quote='以后回答详细一些',style='详细',slot='style.length'))
        self.engine.client.plan.return_value=([],{})
        other=self.engine.turn('新会话','你好',hybrid=False)
        self.assertIn('详细',other['messages'][0]['content'])
        self.assertNotIn('以后回答简短一些',other['messages'][0]['content'])
        self.turn('忘掉全部',dict(action='DELETE',target_id=2))
        self.assertEqual(profile(self.store.db)[1],[])


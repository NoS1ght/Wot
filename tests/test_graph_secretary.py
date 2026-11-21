import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from v3.src.backend import graph_review, representations
from v3.src.backend.engine import Engine
from v3.src.backend.models import Client
from v3.src.backend.secretary import tasks
from v3.src.backend.store import Store


class GraphSecretaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name)/'test.db')
        self.addCleanup(self.store.close)
        self.client = Client({})
        self.engine = Engine(self.store,self.client)

    def write(self,text,**kwargs):
        op = dict(action='ADD',kind='semantic',text=text,quote=text)
        op.update(kwargs)
        receipts,_ = self.store.commit('seed',text,[op])
        return receipts[-1]['id']

    def chat(self,text,items,ops,queries=(),answer='我记下了。可以先选一件容易交换的礼物。'):
        plan = dict(check=dict(restated=text,covered=True,grounded=True),operations=ops,queries=list(queries))
        with patch.object(self.client,'call',side_effect=[
            (json.dumps(dict(items=items)),{}),(json.dumps(plan),{}),(answer,{})]):
            return self.engine.turn('chat',text,hybrid=False)

    def test_mixed_coffee_turn(self):
        homework = self.write('昨天的作业',kind='episode',state='plan')
        meeting = self.write('2026-11-23 项目会议',kind='episode',state='plan',event_start='2026-11-23',event_end='2026-11-23')
        text = '今天我和ABC去喝咖啡，AB喜欢甜味，A和B点了拿铁。我喜欢苦味，C选美式出于健康考虑。最近什么要截止？昨天那个作业写完了。下周一会议取消，帮我删掉。C好像要生日了，送什么？'
        items,ops=[],[]
        def item(key,kind,quote,**fields):
            items.append(dict(id=key,kind=kind,quote=quote,goal=quote,**fields))
        event = text.split('，')[0]
        participants=[]
        for person in ('用户','A','B','C'):
            key='p'+person
            item(key,'memory',event,purpose='assert')
            participants.append(dict(subject='今天喝咖啡',relation='participant',object=person,
                quote=event,basis_id=key,verified=True))
        ops.append(dict(action='ADD',intent_id='p用户',kind='episode',text=event,quote=event,facts=participants))
        for key,quote,who,rel,value in [('a','AB喜欢甜味','A','preference','甜味'),
                ('b','AB喜欢甜味','B','preference','甜味'),('ao','A和B点了拿铁','A','ordered','拿铁'),
                ('bo','A和B点了拿铁','B','ordered','拿铁'),('u','我喜欢苦味','用户','preference','苦味'),
                ('c','C选美式出于健康考虑','C','motive','健康考虑')]:
            item(key,'memory',quote,purpose='assert')
            ops.append(dict(action='ADD',intent_id=key,kind='episode' if rel=='ordered' else 'semantic',
                text=f'{who} {rel} {value}',quote=quote,facts=[dict(subject=who,relation=rel,object=value,
                quote=quote,basis_id=key,verified=True)]))
        for key,target,purpose,status,quote in [('h',homework,'progress','written','昨天那个作业写完了'),
                ('m',meeting,'cancel','cancelled','下周一会议取消，帮我删掉')]:
            item(key,'memory',quote,purpose=purpose)
            ops.append(dict(action='PLAN_STATUS',intent_id=key,status=status,target_id=target,matches=[target],quote=quote))
        queries=[]
        for key,quote,name in [('due','最近什么要截止','截止'),('gift','C好像要生日了，送什么','C')]:
            item(key,'query',quote)
            queries.append(dict(intent_id=key,query=name,plan=dict(operation='lookup',entities=[name],budget={'followups':0})))
        r=self.chat(text,items,ops,queries)
        self.assertEqual(r['answer'],'我记下了。可以先选一件容易交换的礼物。')
        self.assertEqual([m['id'] for m in self.store.plans()],[homework])
        self.assertEqual(representations.representation(self.store.db,homework)['facts'][-1]['object'],'written')
        self.assertTrue(representations.source(self.store.db,meeting))
        self.assertEqual(set(v[0] for v in self.store.db.execute("SELECT object FROM memory_facts WHERE relation='participant'")),
                         {'用户','A','B','C'})
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM memory_facts WHERE relation IN ('relationship','birthday')").fetchone()[0],0)
        self.assertEqual(len(json.loads(self.store.db.execute('SELECT details FROM logs.intent_details LIMIT 1').fetchone()[0])),len(items))

    def test_idle_graph_provenance_cooldown_confirmation_and_forgetting(self):
        revisions=[]
        for i,day in enumerate(('01','01','02','03')):
            quote=f'11月{day}日我和C参加活动{i}'
            revisions.append(self.write(quote,kind='episode',event_start=f'2026-11-{day}',event_end=f'2026-11-{day}',
                facts=[dict(subject='活动',relation='participant',object=x,quote=quote) for x in ('用户','C')]))
            graph_review.refresh(self.store)
            self.assertEqual(self.store.db.execute('SELECT count(*) FROM graph_review').fetchone()[0],int(i==3))
        self.store.schedule_review(delay=0)
        self.store._review_timer.join(timeout=3)
        self.assertFalse(self.store._review_timer.is_alive())
        now=datetime.now(timezone.utc)
        item=dict(kind='query',relationship_context='C')
        self.assertIsNone(graph_review.next_topic(self.store,[item],'我的日程',now))
        self.assertEqual(graph_review.next_topic(self.store,[item],'给C送礼',now),'C')
        question='送什么给C？'
        result=self.chat(question,[dict(item,id='q',quote=question,goal='向C送礼建议')],[],
            [dict(intent_id='q',query='C的喜好',plan=dict(operation='lookup',entities=['C'],budget={'followups':0}))])
        self.assertIn('你和C现在是什么关系',result['answer'])
        self.assertIsNone(graph_review.next_topic(self.store,[item],'给C送礼',now+timedelta(days=2)))
        confirmation='是大学同学'
        self.chat(confirmation,[dict(id='r',kind='memory',purpose='assert',quote=confirmation,goal='用户确认与C是大学同学')],
            [dict(action='ADD',intent_id='r',kind='semantic',text='C是用户的大学同学',quote=confirmation,
                  facts=[dict(subject='C',relation='relationship',object='大学同学',quote=confirmation,basis_id='r',verified=True)])])
        graph_review.refresh(self.store)
        self.assertFalse(self.store.db.execute('SELECT * FROM graph_review').fetchall())
        self.store.forget(revisions[-1])
        graph_review.refresh(self.store)
        self.assertFalse(self.store.db.execute('SELECT * FROM graph_review').fetchall())

    def test_cancel_only_linked_and_preserve_history(self):
        target=self.write('项目会议',kind='episode',state='plan')
        for title,link in [('会议准备',{'plan_id':target}),('其他会议',{})]:
            self.store.commit('chat',title,[dict(action='TASK_CREATE',title=title,due='2099-12-01T12:00:00+08:00',**link)])
        self.store.commit('chat','会议取消',[dict(action='PLAN_STATUS',status='cancelled',target_id=target,quote='会议取消')])
        self.assertEqual([r['title'] for r in tasks(self.store.db)],['其他会议'])
        self.assertEqual(self.store.plans(),[])
        self.assertEqual(len(self.store.memories()),1)

    def test_ambiguous_time_and_confirmed_language_habit(self):
        ids=[self.write(t,kind='episode',state='plan') for t in ('数学作业','编译作业')]
        self.store.add_answer('chat','查到了编译作业 [M2]',cited=[ids[1]])
        self.assertEqual(set(self.store.shown_dates()),{ids[1]})
        quote='昨天那个作业写完了'
        r=self.chat(quote,[dict(id='h',kind='memory',purpose='progress',quote=quote,goal=quote)],
            [dict(intent_id='h',action='PLAN_STATUS',target_id=ids[0],matches=ids,status='written',quote=quote)])
        self.assertIn('多个',r['answer'])
        self.assertFalse(self.store.db.execute('SELECT * FROM plan_status').fetchall())
        quote='我说昨天那个通常指昨天查过的'
        self.write(quote,facts=[dict(subject='用户',relation='interpretation',object='昨天那个通常指昨天查过的',quote=quote)])
        self.assertEqual(self.store.language_habits(),['昨天那个通常指昨天查过的'])

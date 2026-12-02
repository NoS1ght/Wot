"""Ordinary chat inputs resolve only questions visible at submission."""
import json
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from v3.src.backend import models
from v3.src.backend.service import SecretaryService
from v3.tests.test_concurrent_chat import OfflineModel, WRITE


class FollowupTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.entered=threading.Event()
        self.release=threading.Event()
        self.intents=[]
        self.answers=[]
        self.match=None
        self.items=None
        self.operations=None
        self.plans=[]
        offline=OfflineModel()
        offline.release()
        def transport(client,channel,messages):
            if channel=='PREVIEW':
                return json.dumps(dict(reply='稍后核对。',question='要看哪一部分？'),ensure_ascii=False),{}
            if channel=='ANSWER':
                self.answers.append(messages)
                return '已经核对。',{}
            data=json.loads(messages[1]['content'])
            output,metric=offline.call(client,channel,messages)
            if 'text' in data:
                self.intents.append(data)
                self.entered.set()
                if not self.release.wait(8):
                    raise AssertionError('intent gate timed out')
                result=json.loads(output)
                result['followup_match']=self.match
                if self.items is not None:
                    result['items']=self.items
                output=json.dumps(result,ensure_ascii=False)
            elif self.operations is not None:
                self.plans.append(data)
                result=json.loads(output)
                result['operations']=self.operations
                output=json.dumps(result,ensure_ascii=False)
            return output,metric
        for ctx in (patch.object(models,'config',return_value={'ANSWER_MODEL':'fixture'}),
                    patch.object(models.Client,'call',new=transport)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.svc=SecretaryService(tmp.name)
        self.addCleanup(self.svc.close)
        self.addCleanup(self.release.set)
        self.store=self.svc._store

    def parent(self,key,text,question):
        req=self.store.reserve_request('s',key,text)
        self.store.claim_request(key)
        self.store.request_phase(key,'readonly')
        self.store.enable_experience(key,req['epoch'],{})
        self.store.save_preview('s',key,'先核对。',question,req['epoch'])
        return req['user_message_id']

    def wait(self,rid):
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            state=self.store.request_info(rid)['status']
            if state in ('completed','failed'):
                self.assertEqual(state,'completed', self.svc.chat_view('s',details=False)[1])
                return
            time.sleep(.02)
        self.fail('request timed out')

    def test_parent_seals_while_model_selects_older_of_two_and_retry_is_idempotent(self):
        uid=self.parent('place','安排周会','你指哪个会议室？')
        self.parent('time','安排聚餐','想安排在哪天？')
        answer='会议室选三楼东侧。'
        self.match=dict(id='place',question='你指哪个会议室？',answer_quote=answer,unique=True,has_new_request=False)
        self.svc.submit_turn('s',answer,request_id='child',hybrid=False)
        self.assertTrue(self.entered.wait(4))
        self.assertEqual({r['id'] for r in self.intents[0]['followup_candidates']},{'place','time'})
        self.store.seal_experience('s','place')
        self.store.commit('s','安排周会',[],source_message=uid,request_id='place')
        self.store.add_answer('s','此前已核实会议类别。',user_message=uid,request_id='place')
        self.release.set()
        self.wait('child')
        self.assertEqual(self.store.request_info('child')['quote_ref'],'p:place')
        self.assertEqual(self.store.seal_experience('s','place')['quoted_replies'],[])
        self.assertIn('此前已核实会议类别。',self.answers[-1][-1]['content'])
        self.svc.submit_turn('s',answer,request_id='child',hybrid=False)
        self.assertEqual(len(self.intents),1)

    def test_early_binding_never_waits_and_unseen_or_explicit_targets_cannot_be_inferred(self):
        uid=self.parent('p','午餐','你选哪家餐厅？')
        req=self.store.reserve_request('s','child','蓝色餐厅')
        self.store.enable_experience('child',req['epoch'],{})
        self.store.claim_request('child')
        self.parent('new','出发','几点出发？')
        self.assertFalse(self.store.bind_followup('s','child','new'))
        self.assertTrue(self.store.bind_followup('s','child','p'))
        self.assertEqual(self.store.seal_experience('s','p')['quoted_replies'],['蓝色餐厅'])
        self.assertEqual(self.store.await_parent_answer('s','child',self.fail)[0]['original_question'],'午餐')
        self.store.reserve_request('s','explicit','回复这条',quote_ref='m:'+str(uid))
        self.assertFalse(self.store.followup_candidates('s','explicit'))
        self.store.reserve_request('other','cross','几点？')
        self.assertFalse(self.store.followup_candidates('other','cross'))

    def test_late_explicit_reference_reads_parent_and_keeps_new_instruction_executable(self):
        original='请记住我的旧项目叫青团。'
        uid=self.parent('parent',original,'具体想看哪一步？')
        self.store.add_clarification('s','parent','先看启动阶段','form-note')
        self.store.reserve_request('s','early','只看本周',quote_ref='p:parent')
        self.store.claim_request('early')
        self.store.request_phase('early','readonly')
        early_context=self.store.await_parent_answer('s','early',self.fail)
        self.assertEqual(early_context[-1]['user_details'],['先看启动阶段'])
        self.store.seal_experience('s','parent')
        self.release.set()
        text='请解释这次核对结果。'
        self.svc.submit_turn('s',text,request_id='late',quote_ref='p:parent',hybrid=False)
        deadline=time.monotonic()+8
        try:
            while time.monotonic()<deadline:
                jobs=self.svc.chat_view('s',details=False)[1]
                if any(j['request_id']=='late' and '等待原问题的终答' in j['stage'] for j in jobs):
                    break
                time.sleep(.02)
            else:
                self.fail('late reader did not reach the parent-answer gate')
            self.assertEqual(self.intents[-1]['text'],text)
            self.assertNotIn('followup_candidates',self.intents[-1])
            self.assertFalse(self.answers)
        finally:
            self.store.commit('s',original,[],source_message=uid,request_id='parent')
            self.store.add_answer('s','旧项目已经核实完毕。',user_message=uid,request_id='parent')
        self.wait('late')
        reader=self.answers[-1][-1]['content']
        for part in (original,'具体想看哪一步？','先看启动阶段','只看本周','旧项目已经核实完毕。'):
            self.assertIn(part,reader)
        self.svc.submit_turn('s',WRITE,request_id='new-write',quote_ref='p:parent',hybrid=False)
        self.wait('new-write')
        self.assertEqual([r['text'] for r in self.store.memories()],[WRITE])
        self.assertEqual(self.intents[-1]['text'],WRITE)

    def test_unrelated_input_and_invalid_matches_remain_independent(self):
        self.parent('p','出行','在哪见面？')
        self.release.set()
        for n,match in enumerate((None,dict(id='foreign',question='在哪见面？',unique=True),
                                  dict(id='p',question='谁参加？',unique=True),dict(id='p',question='在哪见面？',unique=False),
                                  dict(id='p',question='在哪见面？',unique=True,has_new_request=True))):
            rid='child'+str(n)
            text='帮我查询读书清单'+str(n)
            self.match=dict({'has_new_request':False},**match,answer_quote=text) if match else None
            self.svc.submit_turn('s',text,request_id=rid,hybrid=False)
            self.wait(rid)
            self.assertIsNone(self.store.request_info(rid)['quote_ref'])

    def mixed_reply(self,flag,legacy=False):
        self.parent('p','请记住旧口令是红色。','要看哪一天？')
        self.release.set()
        detail='只看周五'
        memory='请记住新项目的颜色是蓝色'
        reminder='请在2099年1月2日上午九点提醒我交稿'
        text=f'{detail}。另外，{memory}，{reminder}。'
        self.match=dict(id='p',question='要看哪一天？',answer_quote=text if legacy else detail,
                        unique=True,has_new_request=flag)
        self.items=[
            dict(id='i',kind='query',quote=detail,goal='核对周五的项目'),
            dict(id='save',kind='memory',purpose='assert',quote=memory,goal=memory),
            dict(id='task',kind='task',quote=reminder,goal=reminder)]
        self.operations=[
            dict(action='ADD',intent_id='save',kind='semantic',text='新项目的颜色是蓝色',quote=memory,
                 facts=[dict(subject='新项目',relation='颜色',object='蓝色',basis_id='save',quote=memory,verified=True)]),
            dict(action='TASK_CREATE',intent_id='task',title='交稿',due='2099-01-02T09:00:00+08:00')]
        with patch('v3.src.backend.service.start_worker'):
            self.svc.submit_turn('s',text,request_id='mixed',hybrid=False)
            self.wait('mixed')
            self.svc.submit_turn('s',text,request_id='mixed',hybrid=False)
        self.assertEqual(self.store.request_info('mixed')['quote_ref'],'p:p')
        self.assertEqual(self.plans[0]['current_user_message'],text)
        self.assertEqual([r['text'] for r in self.store.memories()],['新项目的颜色是蓝色'])
        self.assertEqual([r[0] for r in self.store.db.execute('SELECT title FROM tasks')],['交稿'])
        self.assertEqual(len(self.intents),1)
        self.assertIn(text,self.answers[-1][-1]['content'])

    def test_answer_and_new_write_request(self):
        self.mixed_reply(True)

    def test_grounded_new_writes_survive_incorrect_summary_flag(self):
        self.mixed_reply(False,legacy=True)

    def test_clarification_alone_does_not_authorize_writing_answer_as_memory(self):
        self.parent('p','项目查询','要看哪一天？')
        self.release.set()
        text='只看周五'
        self.match=dict(id='p',question='要看哪一天？',answer_quote=text,unique=True,has_new_request=False)
        self.items=[dict(id='i',kind='memory',purpose='assert',quote=text,goal='记下选定日期')]
        self.operations=[]
        self.svc.submit_turn('s',text,request_id='info',hybrid=False)
        self.wait('info')
        self.assertEqual(self.store.request_info('info')['quote_ref'],'p:p')
        self.assertEqual([i['kind'] for i in self.plans[0]['items']],['query'])
        self.assertFalse(self.store.memories())

    def test_legacy_linked_assertions_need_a_current_request_to_store_them(self):
        candidate=dict(id='p',original_question='筛选设备',question='看哪个楼层和时间？')
        first='三楼'
        for second,expected in [('只看周五',[]),('我希望把这个筛选条件记录下来',['a','b']),
                                ('我不希望把这个筛选条件记录下来',[])]:
            text=first+'，'+second
            frame=dict(items=[
                dict(id='a',kind='memory',purpose='assert',quote=first,goal='设备楼层',triple=['设备','楼层','三楼']),
                dict(id='b',kind='memory',purpose='assert',quote=second,goal='筛选条件',
                     triple=['用户','选择',second],context_refs=['a'])],
                followup_match=dict(id='p',question=candidate['question'],answer_quote=text,
                                    unique=True,has_new_request=False))
            client=models.Client({})
            try:
                with patch.object(client,'call',return_value=(json.dumps(frame,ensure_ascii=False),{})):
                    _,metric=client.decompose(text,[],followup_candidates=[candidate])
                self.assertEqual(metric['followup_write_ids'],expected)
            finally:
                client.session.close()

    def test_visibility_follows_dialogue_order_without_wall_clock_or_candidate_limit(self):
        uid=self.parent('done','原问','要看哪天？')
        self.store.seal_experience('s','done')
        self.store.commit('s','原问',[],source_message=uid,request_id='done')
        aid=self.store.add_answer('s','已核实。',user_message=uid,request_id='done')
        with self.store.db:
            self.store.db.execute("UPDATE messages SET created_at='2000-01-01' WHERE id=?",(aid,))
        self.store.reserve_request('s','first','周三')
        self.assertEqual([r['id'] for r in self.store.followup_candidates('s','first')],['done'])
        for n in range(10):
            self.parent('active'+str(n),'项目'+str(n),'项目'+str(n)+'的哪一步？')
        self.store.reserve_request('s','latest','第四步')
        self.assertEqual({r['id'] for r in self.store.followup_candidates('s','latest')},
                         {'active'+str(n) for n in range(10)})

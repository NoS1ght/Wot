import json
import tempfile
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from v3.src.backend import models
from v3.src.backend.service import SecretaryService
from v3.tests.test_concurrent_chat import OfflineModel


class ChatQuoteTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.captured={'preview':[],'intent':[],'plan':[],'answer':[]}
        offline=OfflineModel()
        def transport(client,channel,messages):
            if channel=='PREVIEW':
                payload=json.loads(messages[-1]['content'])
                self.captured['preview'].append(payload)
                return json.dumps({'reply':'先为你核对。','question':'你想从哪方面展开？'},ensure_ascii=False),{}
            if channel=='MANAGER':
                data=json.loads(messages[1]['content'])
                self.captured['intent' if 'text' in data else 'plan'].append(data)
                return offline.call(client,channel,messages)
            if channel=='ANSWER':
                self.captured['answer'].append(messages)
                return '已根据你选定的对话理解这个问题。',{}
            raise AssertionError(channel)
        stack=ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(models,'config',return_value={'ANSWER_MODEL':'mock','ANSWER_BASE_URL':'offline'}))
        stack.enter_context(patch.object(models.Client,'call',new=transport))
        self.service=SecretaryService(tmp.name)
        self.addCleanup(self.service.close)
        self.store=self.service._store

    def wait(self,rid):
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            row=self.store.request_info(rid)
            if row and row['status'] in ('failed','completed'):
                self.assertEqual(row['status'],'completed',self.service.chat_view('对话',details=False)[1])
                return row
            time.sleep(.02)
        self.fail('worker did not finish')

    def test_old_bubble_reaches_preview_planning_and_reader_without_replaying_its_command(self):
        origin='请记住这段曾经写下的旧指令。'+'前文。'*550+'仅在引文末尾：白桦树'
        self.store.commit('对话',origin,[])
        old=self.store.history('对话')[0]['id']
        for i in range(23):
            self.store.commit('对话',f'中间消息{i}',[])
            self.store.add_answer('对话',f'旧回复{i}')
        ref=f'm:{old}'
        text='这条消息末尾指的是哪种树？'
        submit=lambda:self.service.submit_turn('对话',text,request_id='independent',quote_ref=ref,
                                                expected_epoch=self.store.epoch(),hybrid=False)
        submit();self.wait('independent');submit()
        for key,field in [('preview','recent_conversation'),('intent','recent_dialogue'),('plan','recent_dialogue')]:
            payload=self.captured[key][0]
            joined=''.join(r['text'] for r in payload[field])
            self.assertIn('仅在引文末尾：白桦树',joined)
            self.assertIn(origin[:18],joined)
        self.assertEqual(self.captured['plan'][0]['current_user_message'],text)
        self.assertIn(origin,json.dumps(self.captured['answer'][0],ensure_ascii=False))
        self.assertFalse(self.store.memories())
        light,jobs=self.service.chat_view('对话',details=False)
        self.assertIn(old,[m['id'] for m in light])
        self.assertEqual((jobs[-1]['quote_ref'],jobs[-1]['quote']['s']),(ref,origin))
        self.assertEqual(self.service.session_list(),[{'sid':'对话','name':origin[:13]}])
        self.assertEqual(len(self.captured['answer']),1)
        with self.assertRaisesRegex(ValueError,'更换引用'):
            self.service.submit_turn('对话',text,request_id='independent',quote_ref=None,hybrid=False)

    def test_unsealed_preview_integrates_quoted_new_message_once_and_late_reference_stays_independent(self):
        p=self.store.reserve_request('s','parent','原问题')
        self.store.claim_request('parent')
        self.store.enable_experience('parent',p['epoch'],{})
        self.store.save_preview('s','parent','建议先确认地点。','在哪见面？',p['epoch'])
        ref='p:parent'
        self.assertEqual(self.store.resolve_quote('s',ref)['s'],'建议先确认地点。\n\n在哪见面？')
        early=self.store.reserve_request('s','early','在二楼。',quote_ref=ref,expected_epoch=p['epoch'])
        repeat=self.store.reserve_request('s','early','在二楼。',quote_ref=ref,expected_epoch=p['epoch'])
        self.assertTrue(early['created'])
        self.assertFalse(repeat['created'])
        self.assertNotEqual(early['user_message_id'],p['user_message_id'])
        self.assertEqual(self.store.seal_experience('s','parent')['quoted_replies'],['在二楼。'])
        late=self.store.reserve_request('s','late','再看那句。',quote_ref=ref,expected_epoch=p['epoch'])
        self.assertTrue(late['created'])
        self.assertEqual(self.store.seal_experience('s','parent')['quoted_replies'],['在二楼。'])
        self.assertEqual(self.store.request_quote('s','late')['kind'],'preview')
        self.assertEqual(self.store.clarification_context('s','early'),[])

    def test_session_visibility_clarification_and_epoch_are_checked_transactionally(self):
        req=self.store.reserve_request('s','parent','原文')
        self.store.enable_experience('parent',req['epoch'],{})
        self.store.save_preview('s','parent','初答','追问？',req['epoch'])
        self.store.add_clarification('s','parent','我的补充','response-note')
        self.assertEqual(self.store.resolve_quote('s','c:response-note')['s'],'我的补充')
        for ref in ('c:response-note','p:parent',f"m:{req['user_message_id']}"):
            with self.assertRaisesRegex(ValueError,'不可见'):
                self.store.reserve_request('other','bad','跨会话',quote_ref=ref,expected_epoch=req['epoch'])
        self.assertIsNone(self.store.request_info('bad'))
        child=self.store.reserve_request('s','child','处理这句',quote_ref='c:response-note',expected_epoch=req['epoch'])
        self.assertEqual(child['quote_ref'],'c:response-note')
        self.store.commit('s','清除旧上下文',[dict(action='CLEAR_CONTEXT')])
        self.assertIsNone(self.store.request_quote('s','child'))
        self.assertIsNone(self.store.resolve_quote('s','c:response-note'))
        self.assertIsNone(self.store.resolve_quote('s','p:parent'))
        with self.assertRaisesRegex(ValueError,'刷新'):
            self.store.reserve_request('s','race','错误版本',quote_ref='c:response-note',expected_epoch=req['epoch'])
        self.assertIsNone(self.store.request_info('race'))

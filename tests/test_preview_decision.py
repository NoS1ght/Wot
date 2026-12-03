import json
import unittest
from unittest.mock import patch

from v3.src.backend.models import Client, CONFIRM_RULE, confirmation_sources
from v3.src.desktop.server import dialogue


class PreviewDecisionTests(unittest.TestCase):
    def setUp(self):
        self.client=Client({})
        self.addCleanup(self.client.session.close)
        self.report=dict(action='QUERY_RESULT',answer_status='found',coverage='complete',
                         context_sources={'name':['M1']})
        self.preview='我叫星河。'

    def messages(self):
        return [dict(role='system',content=CONFIRM_RULE),
                dict(role='system',content='记忆证据：\n'+json.dumps({'label':'M1','text':'名字是星河'})),
                dict(role='user',content='后台操作回执：'+json.dumps([self.report]))]

    def test_only_explicit_grounded_confirmation_hides_a_reply(self):
        answer='我叫星河 [M1]。'
        ok=dict(decision='confirmed',sources=['M1'])
        for raw in (answer, json.dumps({'answer':answer}), json.dumps(dict(decision='supplement',answer=answer)),
                    json.dumps(dict(decision='confirmed',sources=['M2'],answer=answer)),json.dumps(ok)):
            with self.subTest(raw=raw),patch.object(self.client,'call',return_value=(raw,{})):
                text,metric=self.client.reply(self.messages(),confirmation_preview=self.preview)
                confirmed=raw==json.dumps(ok)
                self.assertEqual(text,self.preview if confirmed else answer)
                self.assertEqual(metric['preview_decision'],ok if confirmed else {'decision':'supplement'})
                self.assertEqual(metric['attempts'],1)

    def test_invalid_confirmation_or_bad_citation_retries_with_same_evidence(self):
        answer='我叫星河 [M1]。'
        for bad in (json.dumps({'decision':'confirmed','sources':['M2']}),'答复 [M2]'):
            with patch.object(self.client,'call',side_effect=[(bad,{}),(answer,{})]) as call:
                text,metric=self.client.reply(self.messages(),confirmation_preview=self.preview)
                self.assertEqual(text,answer)
                self.assertEqual(metric['preview_decision']['decision'],'supplement')
                self.assertEqual(call.call_args_list[0].args[1][1],call.call_args_list[1].args[1][1])

    def test_new_fact_is_delivered(self):
        answer='查到了，名字是星河 [M1]。'
        update=dict(decision='supplement',change='名字是星河',answer=answer)
        with patch.object(self.client,'call',return_value=(json.dumps(update),{})):
            text,metric=self.client.reply(self.messages(),confirmation_preview='我去查一下。')
        self.assertEqual(text,answer)
        self.assertEqual(metric['preview_decision']['decision'],'supplement')

    def test_partial_report_stays_on_normal_answer_path(self):
        self.report.update(coverage='partial',context_sources={})
        self.assertEqual(confirmation_sources([self.report]),[])
        answer='查到了，苗苗不喜欢香菜 [M29]。'
        msgs=self.messages()
        msgs[1]['content']='记忆证据：\n'+json.dumps(dict(label='M29',text='苗苗不喜欢香菜'))
        with patch.object(self.client,'call',return_value=(answer,{})):
            text,metric=self.client.reply(msgs)
        self.assertNotIn('preview_decision',metric)
        stamp='2026-12-03T10:00:00+08:00'
        job=dict(request_id='r',user_id=1,answer_id=2,text='苗苗讨厌吃什么',status='done',
                 preview='我再去记忆里查一下。',submitted_at=stamp)
        rows=dialogue([dict(id=2,request_id='r',text=text,created_at=stamp)],[job])
        self.assertEqual(rows[-1]['s'],answer)
        self.assertNotIn('confirmed',rows[-1])

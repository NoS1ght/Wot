import json
import os
import tempfile
import threading
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from v3.src.backend import async_memory, live_answer
from v3.src.backend.models import Client
from v3.src.backend.service import SecretaryService
from v3.tests.test_html_desktop import local_api


class StreamTests(unittest.TestCase):
    def test_only_one_direct_action_in_desktop_drawer(self):
        page=(Path(__file__).resolve().parents[1]/'src/frontend/Wot-Reply-Drawer.html').read_text(encoding='utf-8')
        self.assertEqual(page.count("action('direct:'+m.request"),1)
        self.assertNotIn("action('web:'",page)
        self.assertNotIn('id="searchDialog"',page)

    def test_streamed_search_arguments_join_without_becoming_answer_text(self):
        from v3.src.backend.context_cache import stream_result
        response=Mock(headers={'Content-Type':'text/event-stream'})
        chunks=[{'index':0,'id':'t1','function':{'name':'public_web_search','arguments':'{"query":'}},
                {'index':0,'function':{'arguments':'"天气"}'}}]
        response.iter_lines.return_value=[b'data: '+json.dumps({'choices':[{'delta':{'tool_calls':[c]}}]}).encode()
                                          for c in chunks]+[b'data: [DONE]']
        live=live_answer.LiveAnswer('session',1)
        message=stream_result(response,0,{},live=live)['choices'][0]['message']
        self.assertEqual(json.loads(message['tool_calls'][0]['function']['arguments']),{'query':'天气'})
        self.assertEqual(live.text,'')

    def test_early_click_waits_for_readonly_and_never_preempts_writes(self):
        for readonly in (False,True):
            live=live_answer.LiveAnswer('s',1)
            start=Mock()
            live.choose(start)
            live.choose(start)
            start.assert_not_called()
            live.enable(readonly)
            self.assertEqual(start.call_count,int(readonly))
            self.assertEqual(live.result is not None,readonly)

    def test_native_answer_chooses_whether_to_search_in_one_stream(self):
        config=dict(ANSWER_BASE_URL='https://api.deepseek.com/v1',ANSWER_MODEL='deepseek-flash',ANSWER_API_KEY='test')
        client=Client(config)
        self.addCleanup(client.session.close)
        for searched in (False,True):
            citation={'type':'url_citation','url_citation':{'url':'https://example.org/article','title':'资料'}}
            final={'annotations':[citation]} if searched else {}
            chunks=[{'choices':[{'delta':{'content':'正文'}}]},{'choices':[{'finish_reason':'stop','delta':final}]}]
            response=Mock(status_code=200,headers={'Content-Type':'text/event-stream'})
            response.iter_lines.return_value=[b'data: '+json.dumps(c).encode() for c in chunks]+[b'data: [DONE]']
            live=live_answer.LiveAnswer('s',1)
            token=live_answer.current.set(live)
            try:
                with patch.object(client.session,'post',return_value=response) as post:
                    text,metric,status=live_answer.auto_answer(client,[dict(role='user',content='问题')],lambda:None)
                post.assert_called_once()
                self.assertEqual(post.call_args.kwargs['json']['tools'],[dict(type='deepseek_web_search')])
                self.assertEqual(live.text,'正文')
                self.assertEqual(status,'已联网' if searched else '未联网')
                self.assertEqual('https://example.org/article' in text,searched)
            finally:
                live_answer.current.reset(token)

    def test_external_search_runs_only_on_model_tool_call_then_continues(self):
        client=Mock(settings={})
        call=dict(id='q1',type='function',function=dict(name='public_web_search',arguments='{"query":"公开主题"}'))
        client.call.side_effect=[('',{'tool_calls':[call]}),('回答',{})]
        with patch.object(live_answer,'web_sources',return_value=[dict(url='https://example.org/a',snippet='资料')]) as search:
            answer,_,status=live_answer.auto_answer(client,[dict(role='user',content='最近呢？')],lambda:None)
        search.assert_called_once_with('公开主题',{})
        self.assertEqual(status,'已联网')
        self.assertIn('https://example.org/a',answer)
        self.assertEqual(client.call.call_args.args[1][-1]['tool_call_id'],'q1')

    def test_only_explicit_provider_fields_reach_the_progress_line(self):
        self.assertEqual(live_answer.public_summary({}), '')
        self.assertEqual(live_answer.public_summary({'encrypted_content':'x'}), '')
        self.assertEqual(live_answer.public_summary({'reasoning_content':'x'}), '')
        self.assertEqual(live_answer.public_summary({'reasoning_content':'已定位依据'},deepseek=True),'已定位依据')
        self.assertEqual(live_answer.public_summary({'reasoning_summary':'查看来源'}),'查看来源')

    def test_direct_reply_streams_before_memory_plan_finishes_and_commits_once(self):
        planning=threading.Event()
        first=threading.Event()
        finish=threading.Event()
        release=threading.Event()

        class Provider(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                assert data['stream']
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.end_headers()
                def send(delta):
                    packet=json.dumps({'choices':[{'delta':delta}]})
                    self.wfile.write(('data: '+packet+'\n\n').encode())
                    self.wfile.flush()
                send({'reasoning_summary':'整理资料'})
                send({'content':'第一段'})
                first.set()
                finish.wait(8)
                send({'content':'第二段'})
                self.wfile.write(b'data: [DONE]\n\n')

        def plan(*args,**kwargs):
            planning.set()
            release.wait(10)
            raise ValueError('已由直接回答接管')
        with ThreadingHTTPServer(('127.0.0.1',0),Provider) as provider,tempfile.TemporaryDirectory() as tmp:
            worker=threading.Thread(target=provider.serve_forever,daemon=True)
            worker.start()
            config=dict(ANSWER_BASE_URL=f'http://127.0.0.1:{provider.server_port}',ANSWER_MODEL='offline',
                        WOT_CONTEXT_CACHE='1',WOT_ASYNC_MEMORY='1')
            try:
                with (patch.dict(os.environ,{'WOT_LOG_DIRECTORY':str(Path(tmp)/'logs')}),
                      patch('v3.src.backend.models.config',return_value=config),
                      patch.object(async_memory,'route',return_value={'mode':'foreground'}),
                      patch.object(Client,'preliminary',return_value=({'reply':'先核对','question':''},{})),
                      patch.object(Client,'decompose',return_value=([dict(id='q',kind='query',quote='问候',goal='问候')],{})),
                      patch.object(Client,'plan',plan),closing(SecretaryService(tmp)) as svc,local_api(svc) as http):
                    try:
                        svc.submit_turn('s','问候',hybrid=False,request_id='r')
                        self.assertTrue(planning.wait(6))
                        epoch=svc.epoch()
                        headers={'Content-Type':'application/json','X-Wot-Client':'desktop'}
                        for _ in range(2):
                            http.request('POST','/api/direct-answer',json.dumps(dict(session='s',epoch=epoch,request_id='r')),headers)
                            response=http.getresponse()
                            self.assertEqual(response.status,200,response.read())
                        self.assertTrue(first.wait(5))
                        http.request('GET',f'/api/answer-stream?session=s&request_id=r&epoch={epoch}')
                        response=http.getresponse()
                        while True:
                            line=response.readline().strip()
                            if line.startswith(b'data:'):
                                frame=json.loads(line[5:])
                                if frame['text']:break
                        self.assertEqual(frame['text'],'第一段')
                        self.assertEqual(frame['summary'],'整理资料')
                        self.assertEqual(svc._store.request_info('r')['status'],'running')
                        finish.set()
                        result=svc.stream_for('s','r',epoch).result.result(timeout=6)
                        self.assertEqual(result['answer'],'第一段第二段')
                        self.assertEqual(svc._store.db.execute("SELECT count(*) FROM messages WHERE role='assistant' AND text=?",
                                                              (result['answer'],)).fetchone()[0],1)
                    finally:
                        finish.set()
                        release.set()
            finally:
                provider.shutdown()
                worker.join()

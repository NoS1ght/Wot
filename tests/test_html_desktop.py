"""Desktop transport and the message ordering expected by the supplied HTML."""
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from threading import Lock, RLock, Thread
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import Mock

from v3.src.desktop.server import dialogue, make_server
from v3.src.backend.service import SecretaryService
from v3.src.backend.store import Store


@contextmanager
def local_api(service):
    server = make_server(service, 0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    http = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
    try:
        yield http
    finally:
        http.close()
        server.shutdown()
        server.server_close()
        thread.join()


class DesktopHTMLTests(unittest.TestCase):
    def test_avatar_preferences_survive_restart_and_merge_control_edits(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'avatar.sqlite3'
            for restart in (False,True):
                service=Mock()
                service._store=Store(path)
                try:
                    with local_api(service) as http:
                        def send(data,expected=200):
                            http.request('POST','/api/avatar',json.dumps(data),
                                {'Content-Type':'application/json','X-Wot-Client':'desktop'})
                            response=http.getresponse()
                            self.assertEqual(response.status,expected,response.read())
                        if not restart:
                            send({'initial':{'color':'#083055','flow':48}})
                            send({'changes':{'paused':True,'shadow':72}})
                            send({'changes':{'speed':1.7}})
                            send({'changes':{'shadow':101}},400)
                        else:
                            send({'initial':{'color':'#ffffff'}})
                        http.request('GET','/api/avatar')
                        self.assertEqual(json.load(http.getresponse()),dict(color='#083055',flow=48,
                            shadow=72,paused=True,speed=1.7))
                finally:
                    service._store.close()

    def test_update_keeps_display_context_separate_and_delete_preserves_memory(self):
        with TemporaryDirectory() as temp:
            service=SecretaryService.__new__(SecretaryService)
            store=service._store=Store(Path(temp)/'test.sqlite')
            service._jobs_lock=Lock()
            service._active,service._progress,service._errors,service._latest={},{},{},{}
            try:
                first='以后说话口语一点'
                op=dict(action='ADD',kind='semantic',slot='style.language',text=first,quote=first,style=first)
                receipts,_=store.commit('old',first,[op])
                old=receipts[-1]['id']
                store.add_answer('old','我记下了。',[],[],None)
                change='以后简洁一点'
                req=store.reserve_request('edit','r',change)
                store.claim_request('r')
                updated,_=store.commit('edit',change,[dict(op,action='UPDATE',target_id=old,
                    text=change,quote=change,style=change)],request_id='r',source_message=req['user_message_id'])
                mid=updated[-1]['id']
                store.add_answer('edit','已更新。',[mid],[],req['user_message_id'],request_id='r')
                self.assertEqual([m['s'] for m in dialogue(*service.chat_view('old',details=False))],[first,'我记下了。'])
                self.assertEqual([m['s'] for m in dialogue(*service.chat_view('edit',details=False))],[change,'已更新。'])
                self.assertFalse(store.planning_history('old'))
                store.reserve_request('edit','late','再问一句')
                service.delete_session('edit')
                self.assertEqual(service.chat_view('edit'),([],[]))
                self.assertEqual(store.request_info('late')['status'],'failed')
                self.assertEqual(store.planning_history('edit'),[])
                self.assertEqual([r['id'] for r in store.memories()],[mid])
                with self.assertRaises(ValueError):
                    store.reserve_request('edit','later','再问')
                store.forget(mid)
                self.assertEqual(service.history('old'),[])
            finally:
                store.close()

    def test_settings_and_chat_share_current_assistant_identity(self):
        with TemporaryDirectory() as temp:
            service=SecretaryService.__new__(SecretaryService)
            store=service._store=Store(Path(temp)/'test.sqlite')
            try:
                self.assertEqual(service.assistant_name(),'')
                self.assertEqual(service.set_assistant_name('s','青禾',''),'青禾')
                self.assertEqual(service.set_assistant_name('s','小禾','青禾'),'小禾')
                quote='你的名字是星野'
                store.commit('other',quote,[dict(action='ADD',kind='semantic',text=quote,quote=quote,
                    facts=[dict(subject='助手',relation='name',object='星野',quote=quote)])])
                self.assertEqual(service.assistant_name(),'星野')
                with self.assertRaises(ValueError):
                    service.set_assistant_name('s','旧名','小禾')
            finally:
                store.close()

    def test_out_of_order_final_stays_with_its_preview(self):
        stamp = '2026-12-02T01:41:00+00:00'
        a = dict(request_id='a', user_id=1, text='甲', status='running', preview='初甲',
                 submitted_at=stamp, answer_id=None, time_fraction=.7, stage_index=3, stage_total=8)
        b = dict(request_id='b', user_id=2, text='乙', status='done', preview='初乙',
                 submitted_at=stamp, answer_id=3, quote={'id':'m:1','s':'甲'})
        final = dict(id=3, request_id='b', text='答乙', created_at=stamp)
        rows = dialogue([final], [b, a])
        self.assertEqual([r['id'] for r in rows], ['m:1','p:a','m:2','p:b','m:3'])
        self.assertEqual(rows[1]['followup']['memory'], 70)
        self.assertEqual(rows[1]['followup']['compose'], 37.5)
        self.assertIsNone(rows[1]['followup']['eta'])
        self.assertEqual(rows[2]['quote']['id'], 'm:1')
        self.assertEqual(rows[-1]['after'], 'p:b')

    def test_page_and_guarded_mutations_over_http(self):
        service = Mock()
        service._store.lock = RLock()
        service.epoch.return_value = 3
        service.assistant_name.return_value = '青禾'
        service.session_list.return_value = []
        service.chat_view.return_value = ([], [])
        with local_api(service) as http:
            http.request('GET','/')
            response = http.getresponse()
            page = response.read().decode('utf-8')
            self.assertEqual(response.status, 200)
            self.assertIn('id="stage"', page)
            self.assertIn('src="/live.js"', page)
            self.assertNotIn('function replyPair(', page)
            for route in ('/live.js','/drawer-settings.js','/markdown-it.min.js','/bubble-markdown.js',
                          '/bubble-markdown.css','/avatar.js','/avatar.css',
                          '/jovian-renderer.js','/jovian-map.jpg','/health','/api/state'):
                http.request('GET', route)
                response = http.getresponse()
                self.assertEqual(response.status, 200)
                response.read()
            body = json.dumps(dict(session='s', epoch=1, request_id='old', text='撤销前的草稿'))
            headers = {'Content-Type':'application/json', 'X-Wot-Client':'desktop'}
            http.request('POST','/api/turn',body,{**headers,'Origin':'https://example.invalid'})
            response = http.getresponse()
            self.assertEqual(response.status,403)
            response.read()
            http.request('POST','/api/turn',body,headers)
            response = http.getresponse()
            self.assertEqual(response.status,409)
            response.read()
            service.submit_turn.assert_not_called()

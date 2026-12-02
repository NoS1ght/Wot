"""Desktop transport and the message ordering expected by the supplied HTML."""
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from threading import RLock, Thread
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

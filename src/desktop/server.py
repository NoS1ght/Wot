"""Loopback HTTP adapter for the Wot desktop page."""
import argparse
from datetime import date, datetime, timedelta, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from v3.src.backend.service import SecretaryService, configuration
from .settings_api import avatar_preferences, settings_action


FRONTEND = Path(__file__).resolve().parents[1] / 'frontend'
ASSETS = {'/': ('Wot-Reply-Drawer.html', 'text/html; charset=utf-8'),
          '/markdown-it.min.js': ('vendor/markdown-it.min.js', 'text/javascript; charset=utf-8'),
          '/bubble-markdown.js': ('bubble-markdown.js', 'text/javascript; charset=utf-8'),
          '/bubble-markdown.css': ('bubble-markdown.css', 'text/css; charset=utf-8'),
          '/avatar.js': ('avatar.js', 'text/javascript; charset=utf-8'),
          '/avatar.css': ('avatar.css', 'text/css; charset=utf-8'),
          '/jovian-renderer.js': ('jovian-renderer.js', 'text/javascript; charset=utf-8'),
          '/jovian-map.jpg': ('jovian-map.jpg', 'image/jpeg'),
          '/live.js': ('live.js', 'text/javascript; charset=utf-8'),
          '/drawer-settings.js': ('drawer-settings.js', 'text/javascript; charset=utf-8'),
          '/favicon.ico': ('wot.ico', 'image/x-icon')}
BEIJING = timezone(timedelta(hours=8))


def display_time(stamp):
    if not stamp:
        return ''
    dt = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(BEIJING).strftime('%H:%M')


def dialogue(history, jobs):
    """Each first reply and its supplement stay next to the question, even out of order."""
    by_id = {m['id']: m for m in history}
    groups = {}
    for message in history:
        if not message.get('request_id'):
            mid = message['id']
            groups[mid] = [dict(id=f'm:{mid}', s=message['text'], me=message['role']=='user',
                                t=display_time(message['created_at']))]
    for job in jobs:
        rid, uid, aid = job['request_id'], job['user_id'], job.get('answer_id')
        user_ref = f'm:{uid}'
        when = display_time(job['submitted_at'])
        items = groups[uid] = []
        if job.get('text') is not None:
            items.append(dict(id=user_ref, request=rid, me=True, s=job['text'], t=when,
                              read=job['status'] in ('running','done'), quote=job.get('quote')))
        initial = '\n\n'.join(part for part in (job.get('preview'), job.get('clarifying_question')) if part)
        if initial:
            first = dict(id=f'p:{rid}', request=rid, replyTo=user_ref, me=False, s=initial, t=when)
            if job['status'] in ('queued','running'):
                first['followup'] = dict(memory=100*(job.get('time_fraction') or 0),
                                         compose=100*(job.get('stage_index') or 0)/max(1,job.get('stage_total') or 0),
                                         eta=job.get('eta_seconds'), index=job.get('stage_index') or 0,
                                         total=job.get('stage_total') or 0, open=1)
            items.append(first)
        if aid in by_id and initial and job.get('confirmed'):
            first['confirmed']=aid
        elif aid in by_id:
            final = by_id[aid]
            items.append(dict(id=f'm:{aid}', request=rid, me=False, s=final['text'],
                              replyTo=user_ref, after=f'p:{rid}', t=display_time(final['created_at'])))
        elif job['status'] == 'error':
            items.append(dict(id=f'e:{rid}', me=False, s=job.get('error') or '这次处理未完成。', t=when))
        for extra in job.get('clarifications', ()):
            if not extra.get('followup_id') and extra.get('text'):
                items.append(dict(id='c:'+extra['submission_id'], me=True, s=extra['text'], t=when))
    return [m for uid in sorted(groups) for m in groups[uid]]


class WotHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, service, **kwargs):
        self.service = service
        super().__init__(*args, **kwargs)

    def log_message(self, *args):
        pass  # Browser polling contains private session IDs.

    def respond(self, status, body, mime='application/json; charset=utf-8'):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.end_headers()
        self.wfile.write(body)

    def local_request(self):
        port = self.server.server_port
        return self.headers.get('Host') in (f'127.0.0.1:{port}', f'localhost:{port}')

    def do_GET(self):
        if not self.local_request():
            return self.respond(403, {'error':'仅允许本机窗口访问。'})
        url = urlsplit(self.path)
        if url.path == '/health':
            return self.respond(200, b'wot-html', 'text/plain')
        try:
            if url.path == '/api/answer-stream':
                args=parse_qs(url.query)
                sid=args.get('session',[''])[0]
                rid=args.get('request_id',[''])[0]
                epoch=int(args.get('epoch',['-1'])[0])
                live=self.service.stream_for(sid,rid,epoch)
                if live is None or epoch!=self.service.epoch():
                    return self.respond(204,b'','text/plain')
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream; charset=utf-8')
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                import time
                version=-1
                while True:
                    version,frame=live.read(version)
                    if self.service.epoch()!=epoch:
                        frame=dict(done=True,text='',summary='')
                    self.wfile.write(b'data: '+json.dumps(frame).encode()+b'\n\n')
                    self.wfile.flush()
                    if frame['done']:break
                    time.sleep(.035)
                return
            if url.path in ASSETS:
                name, mime = ASSETS[url.path]
                return self.respond(200, (FRONTEND / name).read_bytes(), mime)
            if url.path == '/api/avatar':
                return self.respond(200, avatar_preferences(self.service._store))
            if url.path != '/api/state':
                return self.respond(404, {'error':'未找到资源。'})
            service = self.service
            # Read epoch and visible messages under the same store lock.
            with service._store.lock:
                epoch = service.epoch()
                sessions = service.session_list()
                sid = parse_qs(url.query).get('session', [''])[0] or (sessions[0]['sid'] if sessions else '')
                params=parse_qs(url.query)
                cursors=[params.get(k,['0'])[0] for k in ('before','since')]
                if not all(s.isascii() and s.isdecimal() and len(s)<=19 and int(s)<2**63 for s in cursors):
                    return self.respond(400,{'error':'历史分页位置无效。'})
                before,since=map(int,cursors)
                bubbles,cursor,busy=service.display_page(sid,before,since=since) if sid else ([],None,False)
                for bubble in bubbles:
                    bubble['t']=display_time(bubble.pop('stamp'))
                payload = dict(epoch=epoch, sessions=sessions, session=sid, messages=bubbles,
                               assistant_name=service.assistant_name(),before=cursor,busy=busy)
            self.respond(200, payload)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logging.exception('读取桌面页面失败')
            self.respond(500, {'error':'无法读取本地对话。'})

    def do_POST(self):
        origin = self.headers.get('Origin')
        if (not self.local_request() or (origin and origin != 'http://' + self.headers['Host'])
                or self.headers.get('X-Wot-Client') != 'desktop'
                or self.headers.get_content_type() != 'application/json'):
            return self.respond(403, {'error':'请求来源无效。'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            path = urlsplit(self.path).path
            if not 0 < size <= (950000 if path=='/api/avatar' else 131072):
                return self.respond(413, {'error':'请求大小无效。'})
            data = json.loads(self.rfile.read(size))
            if path=='/api/avatar':
                return self.respond(200,avatar_preferences(self.service._store,data))
            if not isinstance(data, dict) or not isinstance(data.get('session'),str) or not data['session']:
                raise ValueError('缺少会话编号。')
            with self.service._store.lock:
                if data.get('epoch') != self.service.epoch():
                    return self.respond(409, {'error':'记忆已更新，请核对当前对话后再试。'})
                if path == '/api/turn':
                    result = self.submit(data)
                elif path == '/api/direct-answer':
                    self.service.direct_answer(data['session'],data['request_id'],data['epoch'])
                    result={'accepted':True}
                elif path.startswith('/api/settings/'):
                    result = settings_action(self.service, path.removeprefix('/api/settings/'), data)
                else:
                    return self.respond(404, {'error':'未知操作。'})
            self.respond(200, result)
        except (KeyError, ValueError, TypeError) as exc:
            self.respond(400, {'error':str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            logging.exception('处理桌面请求失败')
            self.respond(500, {'error':'未能确认操作结果，请重试。'})

    def submit(self, data):
        opts = data.get('options') or {}
        sid = data['session']
        latest=self.service._store.db.execute("""SELECT request_id FROM turn_requests WHERE session=?
            AND status='completed' AND publish_user ORDER BY user_message_id DESC LIMIT 1""",(sid,)).fetchone()
        previous = self.service.turn_result(sid, latest[0]) if latest else None
        since, until = (date.fromisoformat(opts[k]) if opts.get(k) else None for k in ('start','end'))
        if since and until and since > until:
            raise ValueError('开始日期不能晚于结束日期。')
        mode = opts.get('evidence_filter_mode')
        judge = opts.get('relevance_provider')
        if judge not in (None,'cloud','local'):
            raise ValueError('未知的证据相关性判断模型。')
        if mode not in (None, 'llm','fast','joint','source','all'):
            raise ValueError('未知的证据筛选设置。')
        rid = self.service.submit_turn(sid, data['text'], previous.get('retrieved_ids',previous['ids']) if previous and not previous['mutated'] else (),
            hybrid=opts.get('hybrid',True), original_retrieval=opts.get('original_retrieval',False),
            strategy='relevance', start=since, end=until, evidence_filter_mode=mode, request_id=data['request_id'],
            quote_ref=data.get('quote_ref'), expected_epoch=data['epoch'], **({'relevance_provider':judge} if judge else {}))
        return {'request_id':rid, 'user_ref':f"m:{self.service._store.request_info(rid)['user_message_id']}"}


def make_server(service, port):
    return ThreadingHTTPServer(('127.0.0.1', port), partial(WotHandler, service=service))


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--port', type=int, default=8514)
    port = args.parse_args().port
    _, runtime, _ = configuration()
    service = SecretaryService(runtime)
    try:
        service.pending_tasks()
        with make_server(service, port) as http:
            http.serve_forever()
    finally:
        service.close()


if __name__ == '__main__':
    main()

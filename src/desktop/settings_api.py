"""Dispatch drawer operations to the same secretary service used by chat."""
import base64
import json
import re


def avatar_preferences(store, data=None):
    """One shared desktop preference record; independent controls update separate fields."""
    def valid(key, value):
        if key == 'color':
            return isinstance(value,str) and re.fullmatch(r'#[0-9a-fA-F]{6}',value)
        if key in ('speed','flow','shadow'):
            low,high=(.2,2) if key=='speed' else (0,100)
            return type(value) in (int,float) and low<=value<=high
        if key=='paused':return type(value) is bool
        if key=='mode':return value in ('photo','planet')
        if key=='photo' and isinstance(value,str):
            if not value:return True
            match=re.fullmatch(r'data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)',value)
            if match and len(value)<=450000:
                image=base64.b64decode(match[2],validate=True)
                return (image.startswith(b'\x89PNG\r\n\x1a\n') if match[1]=='png' else
                        image.startswith(b'\xff\xd8\xff') if match[1]=='jpeg' else
                        image.startswith(b'RIFF') and image[8:12]==b'WEBP')
        return False

    if data is not None:
        if not isinstance(data,dict) or set(data)-{'changes','initial'}:raise ValueError('头像设置格式无效')
        for patch in data.values():
            if not isinstance(patch,dict) or any(not valid(k,v) for k,v in patch.items()):
                raise ValueError('头像参数无效')
    with store.lock,store.db:
        if data is not None:store.db.execute('BEGIN IMMEDIATE')
        row=store.db.execute("SELECT value FROM settings WHERE name='desktop.avatar'").fetchone()
        if data is None:return json.loads(row[0]) if row else {}
        merged=json.loads(row[0]) if row else dict(data.get('initial',{}))
        merged.update(data.get('changes',{}))
        if merged:
            store.db.execute("INSERT OR REPLACE INTO settings(name,value) VALUES('desktop.avatar',?)",(json.dumps(merged),))
        return {'saved':True}


def _text(data, key, limit):
    value = data.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f'请输入 1～{limit} 字的内容。')
    return value.strip()


def _id(data):
    value = data.get('id')
    if type(value) is not int or value <= 0:
        raise ValueError('记录编号无效。')
    return value


def settings_action(service, name, data):
    session = data['session']
    if name == 'create-session':
        service._store.create_session(session)
        return {'session':session}
    if name == 'delete-session':
        service.delete_session(session)
        return {'deleted':session}
    if name == 'reply-sources':
        if isinstance(data.get('preview_request'),str):
            return {'records':service.reply_sources(session,None,data.get('label'),preview_request=data['preview_request'])}
        return {'records':service.reply_sources(session,_id(data),data.get('label'))}
    if name == 'assistant-name':
        return {'name':service.set_assistant_name(session,_text(data,'value',32),data.get('previous'))}
    if name == 'personality':
        persona, learned = service.personality()
        return {'persona': persona, 'learned': learned}
    if name == 'save-personality':
        service.save_personality(_text(data, 'value', 2400))
    elif name == 'tasks':
        return {'tasks': service.pending_tasks()}
    elif name == 'cancel-task':
        service.cancel_task(session, _id(data))
    elif name == 'memories':
        fields = ('id', 'kind', 'state', 'text', 'version', 'related', 'event_start',
                  'event_end', 'expires_at', 'agenda_status', 'derivation_state', 'derivation_available')
        return {'memories': [{k: row.get(k) for k in fields} for row in service.memories()],
                'report': service.review_report(),'unfinished':service.unfinished_writes(session)}
    elif name == 'source':
        sources, version = service.source(_id(data))
        return {'sources': sources, 'version': version}
    elif name in ('correct', 'forget', 'retry-derivation'):
        revision = _id(data)
        row = next((r for r in service.memories() if r['id'] == revision), None)
        if row is None:
            raise ValueError('这条记忆已失效。')
        if name == 'correct':
            service.correct(session, row, _text(data, 'value', 6000))
        elif name == 'forget':
            service.forget(revision)
        elif not service.retry_derivation(revision):
            raise ValueError('当前没有可重试的后台提取。')
    elif name == 'logs':
        logs = service.logs(session)
        _, jobs = service.chat_view(session)
        job = next((job for job in reversed(jobs) if job['status'] == 'done'), None)
        result = service.turn_result(session, job['request_id']) if job else None
        latest = None
        if result and not result.get('mutated') and result['epoch'] == service.epoch():
            latest = {k: result.get(k) for k in ('metrics', 'ids', 'receipts', 'messages')}
        return {'turns': [{'id': key, 'date': date} for key, date in logs.items()], 'latest': latest}
    elif name == 'trace':
        return {'trace': service.trace(session, _id(data))}
    else:
        raise ValueError('未知设置操作。')
    return {'epoch': service.epoch()}

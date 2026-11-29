"""SQLite 存储：原始片段、两类记忆、来源关系、版本及持久化向量。"""
import hashlib
import json
import sqlite3
import threading
from datetime import date, datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


from . import graph_review, provenance, representations as reps
from .calendar_query import KINDS, CERTAINTIES, legacy_time
from .secretary import SCHEMA, apply_task


class Store:
    def __init__(self, path, log_path=None):
        self.path = str(Path(path).resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=15)
        self.db.row_factory = sqlite3.Row
        # Rollback journals allow one atomic commit across both attached on-disk databases.
        log_path = Path(log_path) if log_path else Path(self.path).with_suffix('.logs.sqlite3')
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.db.execute('ATTACH DATABASE ? AS logs', (str(log_path),))
        self.db.executescript("""
        PRAGMA main.journal_mode=DELETE;
        PRAGMA logs.journal_mode=DELETE;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
        INSERT OR IGNORE INTO meta VALUES('revision',0);
        INSERT OR IGNORE INTO meta VALUES('privacy_epoch',0);
        CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY, session TEXT NOT NULL, role TEXT NOT NULL,
            text TEXT NOT NULL, created_at TEXT NOT NULL, usable INTEGER NOT NULL DEFAULT 1);
        CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session,id);
        CREATE TABLE IF NOT EXISTS memories(
            id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('semantic','episode')),
            text TEXT NOT NULL, slot TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'fact', event_start TEXT, event_end TEXT,
            expires_at TEXT, created_at TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
            reason TEXT NOT NULL DEFAULT '', supersedes INTEGER,
            content_hash TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_memory_active ON memories(active,kind);
        CREATE INDEX IF NOT EXISTS idx_active_memory_hash ON memories(content_hash) WHERE active=1;
        CREATE INDEX IF NOT EXISTS idx_active_memory_slot ON memories(slot) WHERE active=1 AND slot!='';
        CREATE TABLE IF NOT EXISTS embeddings(
            memory_id INTEGER REFERENCES memories(id), model TEXT NOT NULL,
            content_hash TEXT NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY(memory_id,model));
        CREATE TABLE IF NOT EXISTS memory_times(memory_id INTEGER PRIMARY KEY REFERENCES memories(id),
            time_kind TEXT NOT NULL,certainty TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS pending_changes(session TEXT PRIMARY KEY, answer_id INTEGER NOT NULL,
            source_id INTEGER NOT NULL, choices TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.bubble_retrieval(message_id INTEGER PRIMARY KEY, detail TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.recall_summaries(message_id INTEGER PRIMARY KEY, summary TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.turn_context(turn_id INTEGER PRIMARY KEY REFERENCES turns(id), trace TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS logs.turns(
            id INTEGER PRIMARY KEY, session TEXT, created_at TEXT, metrics TEXT NOT NULL);
        """ + SCHEMA + reps.SCHEMA + graph_review.SCHEMA)
        try:
            provenance.migrate(self.db)
            from . import derive_queue
            derive_queue.install(self.db)
        except Exception:
            self.db.close()
            raise

    def schedule_review(self, delay=60):
        with self.lock:
            timer = getattr(self,'_review_timer',None)
            if timer:
                timer.cancel()
            def run():
                with self.lock:
                    if self._review_timer is timer:
                        graph_review.refresh(self)
            timer = threading.Timer(delay,run)
            timer.daemon = True
            self._review_timer = timer
            timer.start()

    def close(self):
        with self.lock:
            worker = getattr(self, '_derivation_worker', None)
            if worker:
                worker.close()
            timer = getattr(self,'_review_timer',None)
            if timer:
                timer.cancel()
                self._review_timer = None
            self.db.close()

    def language_habits(self):
        return [r[0] for r in self.db.execute("""SELECT DISTINCT f.object FROM memory_facts f
            JOIN memories m ON m.id=f.revision_id JOIN readable_revisions a ON a.id=m.id
            WHERE m.active AND f.relation='interpretation' AND f.subject='用户'
              AND NOT coalesce(json_extract(f.qualifiers,'$.negated'),0)
              AND coalesce(json_extract(f.qualifiers,'$.certainty'),'confirmed')='confirmed'""")]

    def shown_dates(self):
        shown = {}
        for revision,day in self.db.execute("""SELECT j.value,date(msg.created_at,'+8 hours')
            FROM bubble_details b JOIN messages msg ON msg.id=b.message_id, json_each(b.cited) j
            WHERE msg.role='assistant' AND msg.usable GROUP BY j.value,date(msg.created_at,'+8 hours')"""):
            shown.setdefault(revision,[]).append(day)
        return shown

    def revision(self):
        return self.db.execute("SELECT value FROM meta WHERE key='revision'").fetchone()[0]

    def epoch(self):
        return self.db.execute("SELECT value FROM meta WHERE key='privacy_epoch'").fetchone()[0]

    def bump(self, privacy=False):
        self.db.execute("UPDATE meta SET value=value+1 WHERE key='revision'")
        self.db.execute("DELETE FROM graph_review")
        if privacy:
            self.db.execute('DELETE FROM pending_changes')
            self.db.execute("DELETE FROM logs.intent_details")
            self.db.execute("DELETE FROM review_questions")
            self.db.execute('DELETE FROM logs.turn_context')
            self.db.execute('DELETE FROM logs.recall_summaries')
            self.db.execute('DELETE FROM logs.bubble_retrieval')
            self.db.execute("UPDATE meta SET value=value+1 WHERE key='privacy_epoch'")

    def memories(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM memories WHERE active=1 ORDER BY id")]

    def query_memories(self, historical):
        """Read versions, indexed time roles and source presence together for one plan."""
        visibility = ('JOIN readable_revisions a ON a.id=m.id' if historical else 'WHERE m.active=1')
        return [dict(row) for row in self.db.execute(f"""
            SELECT m.*, coalesce(v.memory_id,m.id) AS memory_id, coalesce(v.version,1) AS version,
                   t.time_kind, EXISTS(SELECT 1 FROM sources s WHERE s.memory_id=m.id) AS has_source
            FROM memories m LEFT JOIN memory_versions v ON v.revision_id=m.id
            LEFT JOIN memory_times t ON t.memory_id=m.id {visibility} ORDER BY m.id""")]

    def time_details(self,row):
        saved=self.db.execute('SELECT time_kind,certainty FROM memory_times WHERE memory_id=?',(row['id'],)).fetchone()
        return self._format_time(row,saved)

    @staticmethod
    def _format_time(row,saved):
        kind,certainty = saved if saved else legacy_time(row['text'])
        if not row['event_start']:
            certainty='unknown'
        return {'time_kind':kind,'certainty':certainty}

    def packet_metadata(self, rows):
        """Fetch version and episode timing in the same read for each batch of selected IDs."""
        by_id = {row['id']: row for row in rows}
        result = {mid: (dict(memory_id=mid,version=1), {}) for mid in by_id}
        ids = [mid for mid in by_id if mid > 0]
        for start in range(0,len(ids),500):
            batch = ids[start:start+500]
            marks = ','.join('?' for _ in batch)
            records = self.db.execute(f"""SELECT m.id,coalesce(v.memory_id,m.id),coalesce(v.version,1),
                t.time_kind,t.certainty FROM memories m
                LEFT JOIN memory_versions v ON v.revision_id=m.id
                LEFT JOIN memory_times t ON t.memory_id=m.id WHERE m.id IN ({marks})""",batch)
            for mid, logical, version, kind, certainty in records:
                row = by_id[mid]
                saved = (kind,certainty) if kind is not None else None
                timing = self._format_time(row,saved) if row['kind']=='episode' else {}
                result[mid] = (dict(memory_id=logical,version=version),timing)
        return result

    def plans(self, start=None, end=None):
        sql = "SELECT * FROM memories WHERE active=1 AND state='plan'"
        sql += """ AND NOT EXISTS (SELECT 1 FROM current_plan_status s JOIN memory_versions v
            ON v.memory_id=s.memory_id WHERE v.revision_id=memories.id AND s.status='cancelled')"""
        args = []
        if start:
            sql += " AND event_end>=?"
            args.append(str(start))
        if end:
            sql += " AND event_start<=?"
            args.append(str(end))
        sql += " ORDER BY event_start IS NULL,event_start,id"
        return [dict(row) for row in self.db.execute(sql,args)]

    def raw(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM messages WHERE usable=1 AND role='user' ORDER BY id")]

    def sessions(self):
        return [r[0] for r in self.db.execute("SELECT session FROM messages GROUP BY session ORDER BY MAX(id) DESC")]

    def history(self, session, limit=8):
        rows = self.db.execute(
            "SELECT id,role,text,created_at FROM messages WHERE session=? AND usable=1 ORDER BY id DESC LIMIT ?",
            (session, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def planning_history(self,session,limit=8):
        """Use derived context for earlier user turns; the chat screen still displays the originals."""
        rows=self.db.execute("""SELECT m.id,m.role,m.created_at,CASE WHEN m.role='assistant' THEN substr(m.text,1,1600)
            ELSE coalesce((SELECT group_concat(text,'；') FROM (
                SELECT k.text FROM source_ranges s JOIN memories k ON k.id=s.memory_id
                JOIN readable_revisions a ON a.id=k.id WHERE s.message_id=m.id AND k.active
                GROUP BY k.id ORDER BY min(s.source_id))),
                 (SELECT details FROM logs.intent_details WHERE message_id=m.id),'先前对话') END AS text
            FROM messages m WHERE m.session=? AND m.usable ORDER BY m.id DESC LIMIT ?""",(session,limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def evidence(self, memory_id):
        return [dict(r) for r in self.db.execute("""
            SELECT s.message_id,s.quote,
                   CASE WHEN m.usable=1 THEN m.text ELSE s.quote END AS text,
                   m.created_at,m.session
            FROM source_ranges s JOIN messages m ON m.id=s.message_id
            JOIN memories k ON k.id=s.memory_id JOIN readable_revisions a ON a.id=k.id
            WHERE s.memory_id=? AND k.active=1 ORDER BY m.id,s.source_id
        """, (memory_id,))]

    def _revoke(self, memory_ids=(), message_ids=(), reason="forgotten", source_quote=None):
        """撤销目标及原句重叠的派生记忆；原始整段隐藏，独立原句的事实保留。"""
        ids = set(memory_ids)
        pending = []
        sources = set()
        def include_memory(mid):
            rows = self.db.execute('SELECT message_id,starts,char_length FROM source_ranges WHERE memory_id=?',(mid,))
            for sid, starts, length in rows:
                pending.extend((sid,p,p+length) for p in json.loads(starts))
        for mid in ids:
            include_memory(mid)
        for sid in message_ids:
            raw = self.db.execute('SELECT text FROM messages WHERE id=?',(sid,)).fetchone()[0]
            if source_quote:
                pending.extend((sid,p,p+len(source_quote)) for p in provenance.occurrences(raw,source_quote))
            else:
                pending.append((sid,0,len(raw)))
        seen = set()
        linked = {}
        while pending:
            sid, start, end = pending.pop()
            sources.add(sid)
            if reason=='superseded' or (sid,start,end) in seen:
                continue
            seen.add((sid,start,end))
            if sid not in linked:
                linked[sid] = [(mid,json.loads(starts),length) for mid,starts,length in self.db.execute(
                    'SELECT memory_id,starts,char_length FROM source_ranges WHERE message_id=?',(sid,))]
            for mid, starts, length in linked[sid]:
                if mid not in ids and any(p<end and start<p+length for p in starts):
                    ids.add(mid)
                    # A broad overlapping summary may also cover independent sibling facts.
                    # Hide its other complete messages without extending the user's forgotten span.
                    sources.update(r[0] for r in self.db.execute(
                        'SELECT message_id FROM source_ranges WHERE memory_id=?',(mid,)))
        if sources:
            q = ','.join('?' * len(sources))
            self.db.execute(f"UPDATE messages SET usable=0 WHERE id IN ({q})", tuple(sources))
        if ids:
            q = ','.join('?' * len(ids))
            self.db.execute(f"UPDATE memories SET active=0,reason=? WHERE id IN ({q}) AND (active=1 OR reason='superseded')", (reason, *ids))
            if reason!='superseded':
                self.db.execute(f'DELETE FROM plan_status_entries WHERE memory_id IN (SELECT memory_id FROM memory_versions WHERE revision_id IN ({q}))',tuple(ids))
                self.db.execute(f'DELETE FROM fact_entries WHERE revision_id IN ({q})',tuple(ids))
                self.db.execute(f'DELETE FROM representations WHERE revision_id IN ({q})',tuple(ids))
                self.db.execute(f'DELETE FROM source_links WHERE memory_id IN ({q})',tuple(ids))
                self.db.execute(f'DELETE FROM derivation_jobs WHERE revision_id IN ({q})',tuple(ids))
                self.db.execute('''DELETE FROM quote_refs WHERE NOT EXISTS(SELECT 1 FROM source_links WHERE ref_id=quote_refs.id)
                    AND NOT EXISTS(SELECT 1 FROM fact_entries WHERE ref_id=quote_refs.id)
                    AND NOT EXISTS(SELECT 1 FROM plan_status_entries WHERE ref_id=quote_refs.id)''')
            self.db.execute(f"DELETE FROM embeddings WHERE memory_id IN ({q})", tuple(ids))
        # 助手回复可能转述了任意旧记忆，全部退出上下文。原始用户片段按来源组撤销。
        self.db.execute("UPDATE messages SET usable=0 WHERE role='assistant'")
        return sorted(ids)

    def expire(self):
        with self.lock, self.db:
            ids = [r[0] for r in self.db.execute(
                "SELECT id FROM memories WHERE (active=1 OR reason='superseded') AND expires_at IS NOT NULL AND julianday(expires_at)<=julianday(?)", (now(),))]
            if ids:
                self._revoke(ids, reason="expired")
                self.bump(privacy=True)
            return ids

    @staticmethod
    def _fingerprint(op):
        data = {k: op[k] for k in ('kind', 'text', 'state', 'event_start', 'event_end', 'expires_at')}
        return digest(json.dumps(data, ensure_ascii=False, sort_keys=True))

    def _match_add(self, op, fingerprint, source_text):
        """Return an equivalent active revision, or an unambiguous conflicting slot."""
        incoming = op.get('facts') or []
        terms = op.get('search_terms', [])
        if not isinstance(terms, list) or not all(isinstance(term, str) for term in terms):
            return None, None
        if not isinstance(incoming, list) or not all(
            isinstance(f, dict) and all(isinstance(f.get(k), str) and f[k].strip()
                                        for k in ('subject', 'relation', 'object', 'quote'))
            and f['quote'] in op['quote'] and f.get('verified', True) is True for f in incoming
        ):
            return None, None
        keys = {reps.fact_key(f) for f in incoming}
        scopes = {reps.fact_key(f, include_object=False) for f in incoming}
        # Two undated accounts of an event can describe separate occurrences.
        cross_summary = bool(incoming) and (op['kind'] == 'semantic' or bool(op['event_start']))
        candidates = ['SELECT id FROM memories WHERE active=1 AND content_hash=?']
        params = [fingerprint]
        if cross_summary:
            candidates.append('SELECT revision_id FROM memory_facts WHERE subject=? AND relation=? AND object=?')
            params.extend(incoming[0][key] for key in ('subject', 'relation', 'object'))
        if op['slot']:
            candidates.append("SELECT id FROM memories WHERE active=1 AND slot!='' AND slot=?")
            params.append(op['slot'])
        rows = self.db.execute(f"""WITH candidates(id) AS ({' UNION '.join(candidates)})
            SELECT m.id,m.text,t.time_kind,t.certainty,s.summary AS style
            FROM candidates c JOIN memories m ON m.id=c.id
            LEFT JOIN memory_times t ON t.memory_id=m.id LEFT JOIN styles s ON s.memory_id=m.id
            WHERE m.active=1 AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))
              AND m.kind=? AND m.state=? AND m.slot=? AND m.event_start IS ? AND m.event_end IS ?
              AND m.expires_at IS ? ORDER BY (m.text=?) DESC,m.id""",
            [*params, *(op[k] for k in ('kind', 'state', 'slot', 'event_start', 'event_end', 'expires_at', 'text'))]).fetchall()
        stored = reps.load_representations(self.db, (row['id'] for row in rows), quotes=False, core_only=True)
        conflicts = []
        for row in rows:
            if op['kind'] == 'episode':
                timing = (row['time_kind'], row['certainty']) if row['time_kind'] else legacy_time(row['text'])
                if timing != (op['time_kind'], op['certainty']):
                    continue
            mid = row['id']
            old = stored[mid]
            same_text = row['text'] == op['text']
            if row['style'] == (op.get('style') or None):
                if keys and old['status'] == 'ready':
                    if (same_text or cross_summary) and keys == {reps.fact_key(f) for f in old['facts']}:
                        return mid, None
                elif same_text and self._same_source_wording(mid, op['quote'], source_text):
                    # Legacy entries have no complete fact set; require the same source wording.
                    return mid, None
            if op['slot'] and not same_text:
                if scopes == {reps.fact_key(f, include_object=False) for f in old['facts']}:
                    conflicts.append(mid)
        return None, conflicts[0] if len(conflicts) == 1 else None

    def _same_source_wording(self, mid, quote, text):
        return self.db.execute("""SELECT 1 FROM sources s JOIN messages m ON m.id=s.message_id
            WHERE s.memory_id=? AND s.quote=? AND m.text=? LIMIT 1""", (mid, quote, text)).fetchone() is not None

    def validate(self, operations, user_text):
        if not isinstance(operations, list) or len(operations) > 1000:
            raise ValueError("operations 必须是数组，且不能超过 1000 项。")
        active = {r['id']: r for r in self.memories()}
        raw_ids = {r['id'] for r in self.raw()}
        clean, touched = [], set()
        for op in operations:
            if not isinstance(op, dict):
                raise ValueError("记忆操作必须是对象。")
            action = op.get('action')
            if action=='LINK':
                quote = op.get('quote')
                if op.get('target_id') not in active or not isinstance(quote,str) or not quote.strip() or quote not in user_text:
                    raise ValueError('合并来源缺少有效目标或原文。')
                if not self._same_source_wording(op['target_id'], quote, user_text):
                    raise ValueError('LINK 需要相同原始消息和引文；新的措辞请用 ADD 提供事实与限定，交由存储层核对。')
                clean.append(dict(action=action,target_id=op['target_id'],quote=quote) |
                             ({'intent_id':op['intent_id']} if op.get('intent_id') else {}))
                continue
            if action=='PLAN_STATUS':
                target = active.get(op.get('target_id'))
                if not target or target['state']!='plan' or op.get('status') not in ('cancelled','written','submitted','completed'):
                    raise ValueError('日程状态或目标无效。')
                quote = op.get('quote')
                if not isinstance(quote,str) or not quote.strip() or quote not in user_text:
                    raise ValueError('日程变更需要本轮原文依据。')
                clean.append(dict(action=action,target_id=target['id'],status=op['status'],quote=quote))
                continue
            if action == 'CLEAR_CONTEXT':
                if {'action': action} not in clean:
                    clean.append({'action': action})
                continue
            if action == 'FORGET_SOURCE':
                target = op.get('message_id')
                if type(target) is not int or target not in raw_ids:
                    raise ValueError("原始消息不存在或已失效。")
                quote=op.get('quote')
                source_text=self.db.execute('SELECT text FROM messages WHERE id=?',(target,)).fetchone()[0]
                if not isinstance(quote,str) or not quote.strip() or quote not in source_text:
                    raise ValueError('遗忘原始片段必须指定该片段中的连续原句。')
                clean.append({'action':action, 'message_id':target,'quote':quote})
                continue
            if action not in ('ADD','UPDATE','DELETE'):
                raise ValueError("未知操作类型。")
            item = {'action':action}
            if op.get('intent_id'):
                item['intent_id']=op['intent_id']
            if action != 'ADD':
                target = op.get('target_id')
                historical_delete=action=='DELETE' and type(target) is int and self.db.execute(
                    'SELECT 1 FROM readable_revisions WHERE id=?',(target,)).fetchone()
                if type(target) is not int or (target not in active and not historical_delete) or target in touched:
                    raise ValueError("目标记忆不存在或本轮重复修改。")
                touched.add(target)
                item['target_id'] = target
            if action == 'DELETE':
                clean.append(item)
                continue
            text, quote = op.get('text'), op.get('quote')
            if not isinstance(text,str) or not text.strip() or len(text)>1200:
                raise ValueError("每条记忆需包含 1～1200 字符。")
            if not isinstance(quote,str) or not quote.strip() or quote not in user_text:
                raise ValueError("记忆必须引用本轮用户消息中的原句，不能编造来源。")
            kind, state = op.get('kind'), op.get('state','fact')
            if kind not in ('semantic','episode') or state not in ('fact','plan'):
                raise ValueError("记忆类别或事实状态无效。")
            if state == 'plan' and kind != 'episode':
                raise ValueError("出行等计划应归入情景记忆。")
            slot = op.get('slot','')
            if not isinstance(slot,str) or len(slot)>120:
                raise ValueError("slot 无效。")
            if kind=='episode':
                inferred_kind,inferred_certainty=legacy_time(text)
                time_kind=op.get('time_kind') or inferred_kind
                certainty=op.get('certainty') or inferred_certainty
                if time_kind not in KINDS or certainty not in CERTAINTIES:
                    raise ValueError('事件时间类型或确定性无效。')
                item.update(time_kind=time_kind,certainty=certainty)
            style=op.get('style')
            if style and (kind!='semantic' or not isinstance(style,str) or len(style)>240):
                raise ValueError('学习偏好须来自语义记忆，限 240 字。')
            item['style']=style
            item.update(text=text.strip(), quote=quote, kind=kind, state=state, slot=slot)
            for name in ('event_start','event_end'):
                value = op.get(name)
                if value is not None:
                    value = date.fromisoformat(value).isoformat()
                item[name] = value
            if bool(item['event_start']) != bool(item['event_end']):
                raise ValueError("事件时间范围需要同时提供开始和结束日期。")
            if item['event_start'] and item['event_start'] > item['event_end']:
                raise ValueError("事件开始日期晚于结束日期。")
            if state == 'plan' and re_relative(text):
                raise ValueError("计划中的相对日期必须转为绝对日期后再保存。")
            expiry = op.get('expires_at')
            if expiry:
                dt = datetime.fromisoformat(expiry.replace('Z','+00:00'))
                if dt.tzinfo is None:
                    raise ValueError("过期时间必须包含时区。")
                expiry = dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
                if expiry <= now():
                    raise ValueError("过期时间已经过去。")
            item['expires_at'] = expiry or None
            item.update(facts=op.get('facts'),search_terms=op.get('search_terms',[]))
            if action == 'ADD' and slot:
                _, conflict = self._match_add(item, self._fingerprint(item), user_text)
                if conflict is not None:
                    if conflict in touched:
                        raise ValueError('本轮对同一属性给出了多种修改。')
                    touched.add(conflict)
                    item.update(action='UPDATE', target_id=conflict)
            clean.append(item)
        return clean

    def pending_changes(self,session):
        row=self.db.execute('''SELECT p.*,m.text FROM pending_changes p JOIN messages m ON m.id=p.source_id
            WHERE p.session=? AND m.session=p.session AND m.usable AND p.answer_id=(
                SELECT MAX(id) FROM messages WHERE session=p.session)''',(session,)).fetchone()
        if row is not None:
            return dict(row,choices=json.loads(row['choices']))

    def commit(self, session, text, operations, *, independent_tasks=False, confirmation=None, source_message=None, expected_revision=None):
        with self.lock:
            if not isinstance(operations,list) or len(operations)>1000:
                raise ValueError('操作列表无效。')
            task_ops = [op for op in operations if isinstance(op,dict) and str(op.get('action')).startswith('TASK_')]
            if not independent_tasks and any(op['action']=='TASK_ASK' for op in task_ops):
                task_ops = [op for op in task_ops if op['action']=='TASK_ASK']
            memory_ops = [op for op in operations if not (isinstance(op,dict) and str(op.get('action')).startswith('TASK_'))]
            receipts = []
            with self.db:
                self.db.execute('BEGIN IMMEDIATE')
                if expected_revision is not None and self.revision()!=expected_revision:
                    raise ValueError('条件核验后记忆已更新')
                operations = self.validate(memory_ops, confirmation['text'] if confirmation else text)
                mutating = any(o['action'] in ('UPDATE','DELETE','FORGET_SOURCE','CLEAR_CONTEXT') for o in operations)
                if source_message is not None and not self.db.execute(
                        "SELECT 1 FROM messages WHERE id=? AND session=? AND role='user' AND text=?",
                        (source_message,session,text)).fetchone():
                    raise ValueError('依赖操作未绑定本轮原句')
                if confirmation:
                    current=self.pending_changes(session)
                    if current!=confirmation or len(operations)!=1:
                        raise ValueError('待确认事项已发生变化，请重新核对。')
                    target=operations[0]['target_id']
                    choice=next(c for c in current['choices'] if c['op']['target_id']==target)
                    status=self.db.execute('SELECT message_id FROM current_plan_status WHERE memory_id=?',(choice['logical'],)).fetchone()
                    if (not self.db.execute('SELECT 1 FROM memories m JOIN readable_revisions a ON a.id=m.id WHERE m.active AND m.id=?',(target,)).fetchone()
                            or (status[0] if status else None)!=choice['status_stamp']):
                        raise ValueError('这项记录已经变更，请重新核对。')
                self.db.execute('DELETE FROM pending_changes WHERE session=?',(session,))
                for task in task_ops:
                    try:
                        task_receipt=apply_task(self.db,session,task)
                        if task.get('intent_id'):task_receipt['intent_id']=task['intent_id']
                        receipts.append(task_receipt)
                    except ValueError as exc:
                        if not independent_tasks:
                            raise
                        receipts.append(dict(action='TASK_FAILED',message=f'提醒未完成：{exc}'))
                for op in operations:
                    if op['action'] in ('UPDATE','DELETE'):
                        ids = self._revoke([op['target_id']], reason='superseded' if op['action']=='UPDATE' else 'forgotten')
                        receipts.append({'action':op['action'], 'target_id':op['target_id'], 'revoked_ids':ids})
                    elif op['action'] == 'FORGET_SOURCE':
                        ids = self._revoke(message_ids=[op['message_id']],source_quote=op['quote'])
                        receipts.append({'action':'FORGET_SOURCE','message_id':op['message_id'],'revoked_ids':ids})
                    elif op['action'] == 'CLEAR_CONTEXT':
                        # 没有独立来源目标也可以清除近期历史；这不是删除全部记忆。
                        self.db.execute("UPDATE messages SET usable=0")
                        receipts.append({'action':'CLEAR_CONTEXT','status':'done'})
                source=source_message
                if source is None:
                    source=self.db.execute("INSERT INTO messages(session,role,text,created_at,usable) VALUES(?,?,?,?,?)",
                        (session,'user',text,now(),int(not mutating))).lastrowid
                elif mutating:
                    self.db.execute('UPDATE messages SET usable=0 WHERE id=?',(source,))
                if confirmation:
                    source=confirmation['source_id']
                writes = False
                for op in operations:
                    if op['action']=='LINK':
                        _, added = provenance.link(self.db, op['target_id'], source, op['quote'])
                        writes |= added
                        receipts.append(dict(action='DEDUP',id=op['target_id']) |
                                        ({'intent_id':op['intent_id']} if op.get('intent_id') else {}))
                    if op['action']!='PLAN_STATUS':
                        continue
                    target = op['target_id']
                    logical = reps.version_info(self.db,target)['memory_id']
                    ref, _ = provenance.link(self.db, target, source, op['quote'])
                    self.db.execute('INSERT INTO plan_status_entries VALUES(?,?,?,?)',(logical,source,op['status'],ref))
                    if op['status']=='cancelled':
                        self.db.execute("UPDATE tasks SET status='cancelled' WHERE status='pending' AND id IN (SELECT task_id FROM reminder_plans WHERE memory_id=?)",(logical,))
                    receipts.append(dict(action='PLAN_STATUS',id=target,status=op['status']))
                    writes = True
                for op in operations:
                    if op['action'] not in ('ADD','UPDATE'):
                        continue
                    fingerprint = self._fingerprint(op)
                    duplicate = self._match_add(op, fingerprint, text)[0] if op['action']=='ADD' else None
                    if duplicate is not None:
                        mid = duplicate
                        action = 'DEDUP'
                    else:
                        mid = self.db.execute("""INSERT INTO memories
                            (kind,text,slot,state,event_start,event_end,expires_at,created_at,supersedes,content_hash)
                            VALUES(?,?,?,?,?,?,?,?,?,?)""", (op['kind'],op['text'],op['slot'],op['state'],op['event_start'],op['event_end'],op['expires_at'],now(),op.get('target_id'),fingerprint)).lastrowid
                        writes = True
                        action = 'ADD' if op['action']=='ADD' else 'REPLACEMENT'
                    _, added = provenance.link(self.db, mid, source, op['quote'])
                    writes |= added
                    if reps.persist(self.db,mid,source,text,op['quote'],op):
                        writes=True
                    if op['kind']=='episode':
                        self.db.execute('INSERT OR REPLACE INTO memory_times VALUES(?,?,?)',(mid,op['time_kind'],op['certainty']))
                    if op.get('style'):
                        self.db.execute('INSERT OR REPLACE INTO styles VALUES(?,?)',(mid,op['style']))
                    from . import derive_queue
                    derive_queue.enqueue(self.db, mid)
                    receipt=dict(action=action,id=mid,kind=op['kind'])
                    if op.get('intent_id'):
                        receipt['intent_id']=op['intent_id']
                        # A memory can contain several validated assertion items. Only
                        # acknowledge contributions whose facts exist in this revision.
                        facts=op.get('facts') or []
                        if any(f.get('basis_id')!=op['intent_id'] for f in facts if isinstance(f,dict)):
                            stored={reps.fact_key(f) for f in reps.representation(self.db,mid,quotes=False)['facts']}
                            basis={}
                            for f in facts:
                                if (isinstance(f,dict) and f.get('verified') is True and f.get('basis_id')
                                        and isinstance(f.get('quote'),str) and f['quote'] and f['quote'] in op['quote']):
                                    basis.setdefault(f['basis_id'],set()).add(reps.fact_key(f))
                            receipt['covered_intents']=[k for k,values in basis.items() if values<=stored]
                    receipts.append(receipt)
                if writes or mutating:
                    self.bump(privacy=mutating)
                return receipts, mutating

    def add_answer(self, session, text, written=(), cited=(), user_message=None, recall=None, details=None, asked=None, retrieval=None, choices=(), choice_source=None):
        with self.db:
            answer_id=self.db.execute("INSERT INTO messages(session,role,text,created_at) VALUES(?,?,?,?)", (session,'assistant',text,now())).lastrowid
            if choices:
                self.db.execute('INSERT OR REPLACE INTO pending_changes VALUES(?,?,?,?)',
                    (session,answer_id,choice_source or user_message,json.dumps(choices,ensure_ascii=False)))
            if asked:
                self.db.execute("INSERT OR REPLACE INTO meta VALUES('last_review_question',?)",(int(datetime.now(timezone.utc).timestamp()),))
                self.db.execute('INSERT OR REPLACE INTO review_questions VALUES(?,?)',(asked,now()))
            for mid in (answer_id,user_message):
                if mid:
                    if retrieval is not None:
                        self.db.execute('INSERT OR REPLACE INTO logs.bubble_retrieval VALUES(?,?)',(mid,json.dumps(retrieval,ensure_ascii=False)))
                    if details:
                        self.db.execute('INSERT OR REPLACE INTO logs.intent_details VALUES(?,?)',(mid,json.dumps(details,ensure_ascii=False)))
                    if recall:
                        self.db.execute('INSERT OR REPLACE INTO logs.recall_summaries VALUES(?,?)',(mid,recall))
                    self.db.execute('INSERT OR REPLACE INTO bubble_details VALUES(?,?,?)',(mid,json.dumps(written),json.dumps(cited)))
            return answer_id

    def forget(self, memory_id):
        return self.commit('界面操作', '通过界面要求遗忘该记忆。', [{'action':'DELETE','target_id':memory_id}])

    def log_metrics(self, session, metrics, trace=None):
        with self.db:
            logged=self.db.execute("INSERT INTO logs.turns(session,created_at,metrics) VALUES(?,?,?)", (session,now(),json.dumps(metrics)))
            if trace is not None:
                self.db.execute('INSERT INTO logs.turn_context VALUES(?,?)',(logged.lastrowid,json.dumps(trace,ensure_ascii=False)))


def re_relative(text):
    return any(word in text for word in ('下个月','下下个月','明天','后天','下周','明年'))

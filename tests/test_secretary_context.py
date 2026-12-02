"""Inspect the actual preview and reader inputs across sessions and linked requests."""
import json
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, closing
from copy import deepcopy
from unittest.mock import patch

from v3.src.backend import engine, models
from v3.src.backend.service import SecretaryService
from v3.src.backend.store import Store


NAME_QUESTION = '你的称呼是什么？'
UNRELATED = '只查风塔的架号。'
DIRECTIVE = '我的档案柜编号是雪垛。'
QUESTION = '档案柜的资料应该去哪里找？'
PARENT = DIRECTIVE + QUESTION
DETAIL = '青桥站，凭据这一项。'
OTHER = '另查白帆仓的架号。'
CHILD_PREVIEW = '我先按青桥站这一项定位。'
CHILD_FINAL = '青桥站的凭据已经核实。'
SIBLING_FINAL = '白帆仓属于本轮之外的独立对话。'


def json_text(value):
    return json.dumps(value, ensure_ascii=False)


def evidence_packets(messages):
    header, separator, body = messages[1]['content'].partition('\n')
    if not separator or not body.strip():
        return []
    if header.startswith('分层'):
        groups = json.loads(body)
        return groups['answer_evidence'] + groups['supporting_context'] + groups.get('resident_facts', [])
    return [json.loads(line) for line in body.splitlines() if line.strip()]


class SecretaryContextTests(unittest.TestCase):
    def setUp(self):
        runtime = tempfile.TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.settings = {
            'ANSWER_MODEL': 'offline', 'ANSWER_BASE_URL': 'offline',
            'MEMORY_EVIDENCE_TIERS': 'off', 'MEMORY_EVIDENCE_FILTER': 'all',
        }
        patches.enter_context(patch.object(models, 'config', return_value=self.settings))
        self.previews = {}
        self.answers = {}
        self.reviews = []
        self.searches = []
        self.writes = []
        self.search_gate = threading.Event()
        self.release = threading.Event()
        self.block_parent = False
        self.identity_citation = None
        self.mark_core = True
        self.planning = {
            NAME_QUESTION: ('助手', '名字'), PARENT: ('档案柜', '地点'),
            DETAIL: ('青桥站', '凭据'), OTHER: ('白帆仓', '架号'), UNRELATED: ('风塔', '架号'),
        }
        real_search = engine.run_queries
        real_commit = Store.commit

        def commit(store, session, text, operations, **options):
            for op in operations:
                if op.get('action') == 'ADD' and op.get('quote') == DIRECTIVE:
                    self.writes.append(models.active_request.get())
            return real_commit(store, session, text, operations, **options)

        def search(*args, **kwargs):
            result = real_search(*args, **kwargs)
            rid = models.active_request.get()
            self.searches.append((rid, [r['id'] for r in result[0]]))
            if self.block_parent and rid == 'parent' and not self.search_gate.is_set():
                self.search_gate.set()
                self.assertTrue(self.release.wait(15), 'parent query was never released')
            return result

        def transport(client, channel, messages):
            if channel == 'PREVIEW':
                payload = json.loads(messages[1]['content'])
                text = payload['current_message']
                self.previews[text] = deepcopy(messages)
                reply = CHILD_PREVIEW if text == DETAIL else '我会为你查阅对应记录。'
                return json_text({'reply': reply, 'question': '你具体关心哪一项？'}), {}
            if channel == 'ANSWER':
                rid = models.active_request.get()
                self.answers[rid] = deepcopy(messages)
                packets = evidence_packets(messages)
                answer = {'child': CHILD_FINAL, 'other': SIBLING_FINAL}.get(rid, '已查阅本轮依据。')
                if self.identity_citation:
                    answer = f"我的名字是山岬 [{self.identity_citation}]。"
                elif packets:
                    answer += ' ' + ' '.join(f"[{p['label']}]" for p in packets)
                return answer, {}
            if channel == 'EVIDENCE':
                payload = json.loads(messages[1]['content'])
                if isinstance(payload, list):
                    return json_text(dict(questions=[dict(number=q['number'], requested_value='属性',
                        bindings=[dict(subject='', relation='属性', object_type='', qualifiers=[],
                                       basis=q['question'])]) for q in payload])), {}
                groups = []
                if self.mark_core:
                    for candidate in payload['candidates']:
                        point = candidate['evidence'][0]
                        groups.append(dict(question=1, claim='已确认属性', refs=[
                            dict(id=candidate['id'], ref=point['ref'])]))
                return json_text(dict(groups=groups)), {}
            self.assertEqual(channel, 'MANAGER')
            payload = json.loads(messages[1]['content'])
            if 'original_question' in payload and 'clarifications' in payload and 'plans' in payload:
                self.reviews.append(deepcopy(payload))
                scope = next(iter(payload['plans']))
                return json_text(dict(action='search', scope=scope, query='青桥站 凭据',
                                      entities=['青桥站'], requested_fields=['凭据'],
                                      filters={'subject':'青桥站'}, time_constraints=[],
                                      filter_basis={'subject':'青桥站'})), {}
            if 'text' in payload:
                text = payload['text']
                requested = QUESTION if text == PARENT else text
                items = [dict(id='i', kind='query', quote=requested, goal=requested)]
                if text == PARENT:
                    items.insert(0, dict(id='write', kind='memory', purpose='assert',
                                         quote=DIRECTIVE, goal=DIRECTIVE))
                match = None
                if text == DETAIL:
                    for candidate in payload.get('followup_candidates', []):
                        if candidate['id'] == 'parent':
                            match = dict(id='parent', question=candidate['question'], answer_quote=text,
                                         unique=True, has_new_request=False)
                return json_text(dict(items=items, followup_match=match)), {}
            text = payload['current_user_message']
            subject, field = self.planning.get(text, ('观测记录', '标记'))
            if DETAIL in text:
                subject, field = self.planning[DETAIL]
            plan = dict(operation='lookup', entities=[subject], requested_fields=[field],
                        budget={'followups': 0})
            if text == UNRELATED:
                plan.update(filters={'subject': subject}, filter_basis={'subject': subject})
            operations = []
            if text == PARENT:
                operations.append(dict(intent_id='write', action='ADD', kind='semantic', text=DIRECTIVE,
                                       quote=DIRECTIVE, facts=[dict(subject='用户', relation='档案柜编号',
                                       object='雪垛', quote=DIRECTIVE, basis_id='write', verified=True)]))
            return json_text(dict(check=dict(restated=text, covered=True, grounded=True),
                                  operations=operations, queries=[dict(intent_id='i', query=subject+' '+field,
                                                                plan=plan)])), {}

        patches.enter_context(patch.object(engine, 'run_queries', search))
        patches.enter_context(patch.object(Store, 'commit', commit))
        patches.enter_context(patch.object(models.Client, 'call', transport))
        self.service = SecretaryService(runtime.name)
        self.addCleanup(self.service.close)
        self.addCleanup(self.release.set)
        self.store = self.service._store

    def seed(self, source, subject, relation, value, **extra):
        change = dict(action='ADD', kind='semantic', text=source, quote=source,
                      facts=[dict(subject=subject, relation=relation, object=value, quote=source)])
        change.update(extra)
        receipts, _ = self.store.commit('旧会话', source, [change])
        return next(r['id'] for r in receipts if 'id' in r)

    def submit(self, session, text, rid, **options):
        self.service.submit_turn(session, text, request_id=rid, hybrid=False, **options)

    def wait(self, session, rid, *, preview=False):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            _, jobs = self.service.chat_view(session, details=False)
            row = next((j for j in jobs if j['request_id'] == rid), {})
            if row.get('status') == 'error':
                self.fail(str(row))
            ready = bool(row.get('preview')) if preview else row.get('status') == 'done'
            if ready:
                return row
            time.sleep(.02)
        self.fail(f'{rid} timed out')

    def check_style(self, text, rid, expected, excluded):
        self.submit('新会话-'+rid, text, rid)
        self.wait('新会话-'+rid, rid)
        preview = json.loads(self.previews[text][1]['content'])
        self.assertFalse(preview['recent_conversation'])
        for guidance in (json_text(preview['communication_style']), self.answers[rid][0]['content']):
            for value in expected:
                self.assertIn(value, guidance)
            for value in excluded:
                self.assertNotIn(value, guidance)
        return preview

    def test_style_in_both_calls_and_one_off_request_does_not_become_a_default(self):
        style = '长期使用中性措辞，优先回答时间。'
        learned = '将材料清单按尺寸排序。'
        temporary = '仅这次用海鸥符号分段。'
        self.service.save_personality(style)
        self.seed('以后'+learned, '用户', '交流偏好', learned, style=learned, slot='style.presentation')
        question = temporary + '怎么归档？'
        self.check_style(question, 'once', (style, learned), (temporary,))
        self.assertIn(temporary, self.answers['once'][-1]['content'])
        fresh = self.check_style('换个话题，如何给资料编号？', 'fresh', (style, learned), (temporary,))
        self.assertNotIn(temporary, json_text(fresh))
        self.assertNotIn(temporary, json_text(self.answers['fresh']))
        # Domain-specific examples belong to regression data, never to the shared preview instruction.
        self.assertEqual(self.previews[question][0], self.previews['换个话题，如何给资料编号？'][0])
        for fixture_text in (temporary, NAME_QUESTION, PARENT, DETAIL):
            self.assertNotIn(fixture_text, self.previews[question][0]['content'])

    def test_new_session_identity_once_with_traceable_citation_and_revocation(self):
        def save_name(name, **change):
            quote = '你以后就叫'+name+'。'
            return self.seed(quote, '助手', '名字', name, slot='assistant.name',
                             resident=dict(subject='assistant', relation='name', object=name,
                                           quote=quote), **change)

        # Simulate opening a pre-index database: the source, structured fact and version
        # already exist, but neither the derived identity table nor its migration marker does.
        first = self.seed('你以后就叫栖禾。', '助手', '名字', '栖禾', slot='assistant.name')
        with self.store.lock, self.store.db:
            self.store.db.execute('DROP TABLE resident_identities')
            self.store.db.execute("DELETE FROM meta WHERE key='resident_backfill_v1'")
        with closing(Store(self.store.path, self.store.log_path)) as reopened:
            self.assertIn('栖禾', json_text(reopened.resident_context({})['items']))
        self.seed('风塔的架号是丙二。', '风塔', '架号', '丙二')
        self.submit('旁题新会话', UNRELATED, 'unrelated')
        self.wait('旁题新会话', 'unrelated')
        ordinary = [ids for rid, ids in self.searches if rid == 'unrelated']
        self.assertTrue(ordinary)
        self.assertFalse(any(first in ids for ids in ordinary))
        self.assertIn('栖禾', json_text(evidence_packets(self.answers['unrelated'])))
        for rid, current, stale in (('first', '栖禾', None), ('revised', '澄屿', '栖禾'),
                                    ('forgotten', None, '澄屿')):
            if rid == 'revised':
                revision = save_name(current, action='UPDATE', target_id=first)
            elif rid == 'forgotten':
                self.service.forget(revision)
            else:
                revision = first
            sid = '新会话-'+rid
            self.submit(sid, NAME_QUESTION, rid)
            self.wait(sid, rid)
            preview = json.loads(self.previews[NAME_QUESTION][1]['content'])
            self.assertEqual(preview['recent_conversation'], [])
            reader = self.answers[rid]
            if stale:
                self.assertNotIn(stale, json_text(preview))
                self.assertNotIn(stale, json_text(reader))
            if current:
                self.assertIn(current, json_text(preview['resident_facts']))
                packets = [p for p in evidence_packets(reader) if current in json_text(p)]
                self.assertEqual(len(packets), 1)
                result = self.service.turn_result(sid, rid)
                self.assertEqual(result['ids'].count(revision), 1)
                self.assertIn('['+packets[0]['label']+']', result['answer'])
                answer_row = next(row for row in self.service.history(sid) if row['role']=='assistant')
                self.assertIn(revision, [r[0] for r in answer_row['details']['cited']])
                sources, _ = self.service.source(revision)
                self.assertTrue(any(current in item['quote'] for item in sources))

    def test_tiered_resident_and_retrieved_identity_cite_the_same_version_once(self):
        self.settings['MEMORY_EVIDENCE_TIERS'] = 'on'
        name_fact = '你以后就叫山岬。'
        date_fact = '展览开幕日期是2031-04-08。'
        name_id = self.seed(name_fact+date_fact, '助手', '名字', '山岬', slot='assistant.name', facts=[
            dict(subject='助手', relation='名字', object='山岬', quote=name_fact),
            dict(subject='展览', relation='开幕日期', object='2031-04-08', quote=date_fact)])
        self.seed('风塔的架号是丁七。', '风塔', '架号', '丁七')
        self.identity_citation = f'M{name_id}'
        for rid, question, tier in [('outside', UNRELATED, 'resident_facts'),
                                    ('core', NAME_QUESTION, 'answer_evidence'),
                                    ('background', NAME_QUESTION, 'supporting_context')]:
            self.mark_core = rid != 'background'
            sid = '分层-'+rid
            self.submit(sid, question, rid)
            self.wait(sid, rid)
            reader = self.answers[rid]
            groups = json.loads(reader[1]['content'].split('\n', 1)[1])
            records = [p for p in evidence_packets(reader) if p['label'] == self.identity_citation]
            self.assertEqual(len(records), 1)
            self.assertIn('山岬', json_text(records[0]))
            self.assertTrue(any(p['label']==self.identity_citation for p in groups.get(tier, [])))
            if rid == 'background':
                mark = records[0]['resident_identity']
                self.assertEqual((mark['subject'], mark['relation'], mark['object']),
                                 ('assistant', 'name', '山岬'))
                self.assertNotIn('2031-04-08', json_text(mark))
                client = models.Client(self.settings)
                try:
                    supported = f'展览在2031-04-08开幕 [{self.identity_citation}]。'
                    with patch.object(client, 'call', return_value=(supported, {})):
                        self.assertEqual(client.reply(reader)[0],supported)
                    unsupported = f'展览在2031-04-09开幕 [{self.identity_citation}]。'
                    with patch.object(client, 'call', return_value=(unsupported, {})):
                        with self.assertRaisesRegex(ValueError, '日期|身份'):
                            client.reply(reader)
                finally:
                    client.session.close()
            self.assertEqual(self.service.turn_result(sid, rid)['ids'].count(name_id), 1)
            row = next(msg for msg in self.service.history(sid) if msg['role']=='assistant')
            self.assertIn(name_id, [item[0] for item in row['details']['cited']])

    def check_linked_dialogue(self, use_quote):
        sid = '办事会话'
        self.seed('档案柜的资料地点在北厅。', '档案柜', '地点', '北厅')
        gold = self.seed('青桥站的凭据为潮痕-45。', '青桥站', '凭据', '潮痕-45')
        self.seed('白帆仓的架号为乙排。', '白帆仓', '架号', '乙排')
        self.block_parent = True
        self.submit(sid, PARENT, 'parent')
        self.wait(sid, 'parent', preview=True)
        self.assertTrue(self.search_gate.wait(8), 'parent did not finish its original search')
        self.submit(sid, OTHER, 'other')
        self.wait(sid, 'other')
        options = {'quote_ref':'p:parent', 'expected_epoch':self.store.epoch()} if use_quote else {}
        self.submit(sid, DETAIL, 'child', **options)
        self.wait(sid, 'child')
        self.assertEqual(self.store.request_quote(sid, 'child')['id'], 'p:parent')
        self.assertIsNone(self.store.request_quote(sid, 'other'))
        self.release.set()
        self.wait(sid, 'parent')
        self.assertEqual(self.writes, ['parent'])
        self.assertEqual(len(self.reviews), 1)
        self.assertIn(DETAIL, json_text(self.reviews[0]))
        reader = self.answers['parent']
        for expected in (DETAIL, CHILD_PREVIEW, CHILD_FINAL):
            self.assertIn(expected, reader[-1]['content'])
        self.assertNotIn(SIBLING_FINAL, reader[-1]['content'])
        # Check both the final evidence envelope and its provenance in the database.
        packet = next(p for p in evidence_packets(reader) if '潮痕-45' in json_text(p))
        result = self.service.turn_result(sid, 'parent')
        self.assertIn(gold, result['ids'])
        self.assertIn('[' + packet['label'] + ']', result['answer'])
        trace = next(t for t in (self.service.trace(sid, tid) for tid in self.service.logs(sid))
                     if t and t['request_id'] == 'parent')
        reviewed = trace['clarification_review']
        self.assertEqual(reviewed['action'], 'search')
        self.assertEqual(reviewed['reads'][0]['ids'], [gold])
        self.assertEqual(reviewed['searches'][0]['plan']['filters']['subject'], '青桥站')
        self.assertEqual([child['request_id'] for child in trace['linked_dialogue']], ['child'])
        sources, _ = self.service.source(gold)
        self.assertIn('潮痕-45', sources[0]['quote'])

    def test_quoted_child_evidence_and_completed_reply_reach_parent(self):
        self.check_linked_dialogue(use_quote=True)

    def test_unquoted_child_evidence_and_completed_reply_reach_parent(self):
        self.check_linked_dialogue(use_quote=False)


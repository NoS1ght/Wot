"""Replay turns 37–39 with recorded manager outputs, keeping all writes in a temporary database."""
import json
import tempfile
import time
import unittest
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from v3.src.backend import models
from v3.src.backend.service import SecretaryService


TURNS = json.loads((Path(__file__).parent / 'fixtures/style_turns_37_39.json').read_text(encoding='utf-8'))
TEMPORARY = '只要这一次把回复写得简短一点。'
NO_MEANING = '我的意思是纸放在桌上，这句话没特殊含义。'
FRESH = '帮我列一下准备材料的顺序。'


class StyleTurnReplayTests(unittest.TestCase):
    def setUp(self):
        runtime = tempfile.TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(models, 'config', return_value=dict(
            ANSWER_MODEL='fixture', ANSWER_BASE_URL='offline', MEMORY_EVIDENCE_FILTER='all',
            MEMORY_EVIDENCE_TIERS='off')))
        self.frames = {}
        self.previews = {}
        self.answers = {}
        self.first_plan = Counter()
        self.reject_repair = False
        self.omit_question = False

        def call(client, channel, messages):
            stage, attempt = models.call_stage.get()
            payload = json.loads(messages[1]['content']) if channel != 'ANSWER' else {}
            rid = models.active_request.get()
            if channel == 'PREVIEW':
                text = payload['current_message']
                self.previews[text] = payload
                body = {'reply':'我明白你的要求。'}
                if not self.omit_question:
                    body['question'] = {TURNS['37']['input']:TURNS['38']['intent']['followup_match']['question'],
                                        TURNS['38']['input']:TURNS['39']['intent']['followup_match']['question']}.get(text, '')
            elif channel == 'ANSWER':
                self.answers[rid] = deepcopy(messages)
                return '我会按你说的方式交流。', {}
            else:
                self.assertEqual(channel, 'MANAGER')
                self.frames.setdefault((rid, stage), []).append(payload)
                body = self.manager(rid, stage, attempt, payload)
            return json.dumps(body, ensure_ascii=False), {}

        patches.enter_context(patch.object(models.Client, 'call', call))
        self.service = SecretaryService(runtime.name)
        self.addCleanup(self.service.close)

    def manager(self, rid, stage, attempt, payload):
        no = rid.removeprefix('turn-')
        recorded = TURNS.get(no)
        if stage == '意图拆解':
            if recorded:
                return deepcopy(recorded['intent'])
            text = payload['text']
            if text in (TEMPORARY, NO_MEANING):
                return dict(items=[dict(id='i1', kind='memory', purpose='assert', goal=text, quote=text)])
            return dict(items=[dict(id='i1', kind='query', quote=text, goal=text)])
        if stage == '管理规划':
            text = payload['current_user_message']
            if recorded and attempt == 1:
                self.first_plan[no] += 1
                body = deepcopy(recorded['plan'])
                if no in ('38', '39'):
                    for op in body['operations']:
                        if 'target_id' in op:
                            op['target_id'] = self.tone_id
                if self.reject_repair and no == '38':
                    body['operations'][0]['facts'][0]['quote'] = '本轮并没有说过的内容'
                return body
            check = dict(restated=text, covered=True, grounded=True, question='')
            if no == '39':
                # Correct the mismatched query slot and the historical/constructed quotes
                # on the second planning call, using this user's message as the sole source.
                facts = [dict(subject='用户', relation='交流方式', object=value,
                              basis_id=item['id'], quote=item['quote'], verified=True)
                         for item, value in zip(recorded['intent']['items'], ('简短直接','高效流畅'))]
                op = dict(action='ADD', intent_id='i1', kind='semantic', slot='style.length',
                          text='用户希望回复简短直接，交流高效流畅。', style='简短直接，交流高效流畅。',
                          quote=recorded['input'], facts=facts)
                return dict(check=check, operations=[op], queries=[])
            if text in (TEMPORARY, NO_MEANING):
                style = text == TEMPORARY
                value = '每次都只用短句' if style else '“纸放在桌上”表示停止讨论'
                op = dict(action='ADD',intent_id='i1',kind='semantic',quote=text,text=value,
                          facts=[dict(subject='用户', relation='交流方式' if style else 'interpretation',
                                      object=value, basis_id='i1', quote=text, verified=True)])
                if style:
                    op.update(style=value, slot='style.length')
                return dict(check=check, operations=[op], queries=[])
            return dict(check=check, operations=[], queries=[
                dict(intent_id='i1', query=text, plan=dict(operation='lookup', budget={'followups':0}))])
        if stage == '事项纠正':
            if self.reject_repair or no != '38':
                return {}
            return dict(payload['operation'], matches=[self.tone_id])
        if stage == '补查决策':
            return dict(action='stop')
        if stage == '补充条件核对':
            return dict(action='use_existing')
        raise AssertionError(f'Unexpected stage: {stage}')

    def turn(self, rid, text, session='连续会话'):
        self.service.submit_turn(session, text, request_id=rid, hybrid=False)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            _, jobs = self.service.chat_view(session, details=False)
            job = next((j for j in jobs if j['request_id'] == rid), {})
            if job.get('status') == 'error':
                self.fail(str(job))
            # A correction may retract the old conversation row while publishing
            # its program receipt. The durable request still owns the completion.
            request = self.service._store.request_info(rid)
            if request and request['status'] == 'completed':
                result = self.service.turn_result(session, rid)
                if result is not None:
                    # The worker can finish between chat_view() and request_info().
                    _, published = self.service.chat_view(session, details=False)
                    return next((j for j in published if j['request_id']==rid), {}), result
            time.sleep(.02)
        self.fail(f'{rid} timed out')

    def start_history(self):
        _, first = self.turn('turn-37', TURNS['37']['input'])
        saved = [r['id'] for r in first['receipts'] if r['action'] == 'ADD']
        self.assertEqual(len(saved), 1)
        self.tone_id = saved[0]

    def test_37_to_39_corrects_then_saves_without_replaying_previous_operations(self):
        self.start_history()
        _, second = self.turn('turn-38', TURNS['38']['input'])
        updated = [r for r in second['receipts'] if r['action'] == 'REPLACEMENT']
        self.assertEqual(len(updated), 1, second['receipts'])
        self.check_current_sources('38', updated[0]['id'])
        self.assertFalse(any(r['action'] in ('OPERATION_FAILED','TASK_ASK') for r in second['receipts']))
        _, third = self.turn('turn-39', TURNS['39']['input'])
        self.assertEqual(self.first_plan, Counter({'37':1, '38':1, '39':1}))
        written = [r for r in third['receipts'] if r['action'] in ('ADD','REPLACEMENT')]
        self.assertEqual([r['action'] for r in written], ['ADD'])
        self.check_current_sources('39', written[0]['id'])
        self.assertFalse(any(r['action'] in ('OPERATION_FAILED','TASK_ASK') for r in third['receipts']))
        self.assertEqual(self.answers['turn-39'][-1]['content'].splitlines()[0], TURNS['39']['input'])
        self.assertFalse(self.service._store.language_habits())
        self.turn('fresh', FRESH, '新会话')
        self.assertEqual(self.previews[FRESH]['recent_conversation'], [])
        for style in (self.previews[FRESH]['communication_style'], self.answers['fresh'][0]['content']):
            text = json.dumps(style, ensure_ascii=False)
            self.assertIn('连续', text)
            self.assertIn('语气词', text)
            self.assertIn('简短直接', text)
            self.assertIn('高效流畅', text)
            self.assertNotIn(TURNS['37']['plan']['operations'][0]['style'], text)

    def check_current_sources(self, no, revision):
        sources, _ = self.service.source(revision)
        mid = self.service._store.request_info('turn-'+no)['user_message_id']
        self.assertEqual({s['message_id'] for s in sources}, {mid})
        for part in TURNS[no]['intent']['items']:
            self.assertTrue(any(part['quote'] in s['quote'] for s in sources))

    def test_failed_maintenance_yields_one_outcome_and_no_repeated_question(self):
        self.start_history()
        self.reject_repair = True
        _, second = self.turn('turn-38', TURNS['38']['input'])
        failures = [r for r in second['receipts'] if r['action']=='OPERATION_FAILED']
        self.assertEqual(len(failures), 1, second['receipts'])
        self.assertFalse(any(r['action'] in ('REPLACEMENT','ADD','TASK_ASK') for r in second['receipts']))
        self.assertTrue(any(s in second['answer'] for s in ('未能','尚未执行')))
        self.assertNotIn('？', second['answer'])
        # A failed correction leaves the previous preview visible. Also cover the
        # original turn-39 failure mode in which an automatic link is actually made.
        _, third = self.turn('turn-39', TURNS['39']['input'])
        match = self.service._store.request_quote('连续会话','turn-39')
        self.assertEqual(match['id'], 'p:turn-38')
        self.assertTrue(match['inferred'])
        self.assertEqual([r['action'] for r in third['receipts'] if r['action'] in ('ADD','REPLACEMENT')], ['ADD'])
        self.assertEqual(self.answers['turn-39'][-1]['content'].splitlines()[0], TURNS['39']['input'])
        self.check_current_sources('39', next(r['id'] for r in third['receipts'] if r['action']=='ADD'))

    def test_transient_style_and_denied_interpretation_do_not_become_defaults(self):
        for rid, text in [('once',TEMPORARY),('literal',NO_MEANING)]:
            self.omit_question = rid == 'literal'
            job, _ = self.turn(rid, text)
            self.assertEqual(job['preview'], '我明白你的要求。')
            self.assertFalse(job.get('clarifying_question'))
        self.assertFalse(self.service._store.language_habits())
        _, learned = self.service.personality()
        self.assertFalse(learned)
        self.turn('fresh', FRESH, '新会话')
        fresh_wire = json.dumps([self.previews[FRESH], self.answers['fresh']],ensure_ascii=False)
        for unsupported in ('每次都只用短句', '表示停止讨论'):
            self.assertNotIn(unsupported, fresh_wire)

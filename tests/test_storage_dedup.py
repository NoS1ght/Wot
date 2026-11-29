import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from v3.src.backend.engine import Engine
from v3.src.backend.models import Client
from v3.src.backend.representations import excerpts, representation, version_info
from v3.src.backend.service import SecretaryService
from v3.src.backend.store import Store


def assertion(key, message, summary='用户喝茶', *, qualifiers=None, **metadata):
    fact = dict(subject='用户', relation='饮用', object='茶', quote=message, basis_id=key, verified=True)
    fact.update(qualifiers or {})
    return dict(action='ADD', intent_id=key, kind='semantic', text=summary,
                quote=message, facts=[fact], search_terms=['茶']) | metadata


class StoredFactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'dedup.sqlite3'
        self.store = Store(self.path)
        self.addCleanup(self.store.close)

    def write(self, op):
        receipts, _ = self.store.commit('s', op['quote'], [op])
        return receipts[-1]

    def test_cross_session_grounds_rephrasing_after_link_repair(self):
        client = Client({})
        engine = Engine(self.store, client)
        first = assertion('i1', '我工作时喝茶', '工作时用户喝茶', qualifiers={'condition':'工作时'}, slot='user.tea')
        second = assertion('i7', '上班的时候我喝茶', '用户上班时喝茶', qualifiers={'condition':'工作时'}, slot='user.tea')
        for session, op in [('one', first), ('two', second)]:
            key, quote = op['intent_id'], op['quote']
            item = dict(id=key, kind='memory', purpose='assert', quote=quote, goal='记住饮茶习惯')
            offer = op if session == 'one' else dict(action='LINK', intent_id=key, target_id=1, quote=quote)
            messages = [dict(items=[item]), dict(check=dict(restated=quote, covered=True, grounded=True),
                                                 operations=[offer], queries=[])]
            if session == 'two':
                messages.append(op)
            with patch.object(client, 'call', side_effect=[(json.dumps(m), {}) for m in messages]):
                result = engine.turn(session, '记住，' + quote, hybrid=False)
            self.assertEqual([(r['action'], r['id']) for r in result['receipts']],
                             [('ADD' if session == 'one' else 'DEDUP', 1)])
        self.assertEqual(len(self.store.memories()), 1)
        self.assertEqual([r['session'] for r in self.store.evidence(1)], ['one', 'two'])
        self.assertEqual([r['quote'] for r in self.store.evidence(1)], [first['quote'], second['quote']])
        self.assertEqual(len(representation(self.store.db, 1)['facts']), 1)
        self.assertEqual(version_info(self.store.db, 1)['version'], 1)

    def test_same_summary_qualifiers_and_all_existing_candidates(self):
        variants = [{}, {'condition':'工作时'}, {'scope':'工作日'}, {'negated':True}, {'certainty':'tentative'},
                    {'time':{'role':'event','start':'2088-02-10'}},
                    {'time':{'role':'event','start':'2088-02-11'}}]
        for i, qualifiers in enumerate(variants, 1):
            first = assertion('old', f'第一次陈述第{i}项', qualifiers=qualifiers)
            self.assertEqual(self.write(first)['id'], i)
        for i, qualifiers in reversed(list(enumerate(variants, 1))):
            repeat = assertion('new', f'再次陈述第{i}项', qualifiers={'negated':False} | qualifiers)
            receipt = self.write(repeat)
            self.assertEqual((receipt['action'],receipt['id']), ('DEDUP',i))
            self.assertEqual(len(excerpts(self.store.db, i)), 2)
        self.assertEqual(len(self.store.memories()), len(variants))

    def test_scoped_slots_and_dates_do_not_replace_each_other(self):
        home = assertion('a', '我在家喝茶', qualifiers={'condition':'在家'}, slot='user.tea')
        office = assertion('b', '我工作时喝茶', '上班时用户喝茶', qualifiers={'condition':'工作时'}, slot='user.tea')
        self.assertEqual([self.write(x)['action'] for x in (home, office)], ['ADD','ADD'])
        metadata = dict(kind='episode', state='plan', time_kind='event', certainty='confirmed',
                        event_start='2088-03-01', event_end='2088-03-01')
        original = assertion('a', '三月一日茶会', '三月一日喝茶', **metadata)
        event = self.write(original)['id']
        self.assertEqual(self.write(assertion('b', '同一场茶会', '当天安排喝茶', **metadata))['id'], event)
        for varying in [dict(time_kind='deadline'), dict(certainty='tentative'), dict(state='fact'),
                        dict(event_start='2088-03-02',event_end='2088-03-02'),
                        dict(expires_at='2088-03-01T22:00:00+08:00')]:
            self.assertEqual(self.write(original | varying)['action'], 'ADD')
        left = assertion('a', '一起喝茶', '一起喝茶', kind='episode')
        right = assertion('b', '又一起喝茶', '又一起喝茶', kind='episode')
        self.assertEqual([self.write(x)['action'] for x in (left, right)], ['ADD','ADD'])

    def test_repeated_prior_version_and_forgotten_memory_stay_inaccessible(self):
        one = assertion('first', '我喝茶')
        mid = self.write(one)['id']
        self.write(assertion('new', '平常也喝茶'))
        replacement = assertion('update', '我喝水', '用户喝水')
        replacement['facts'][0]['object'] = '水'
        current = self.write(replacement | dict(action='UPDATE',target_id=mid))['id']
        self.assertEqual(version_info(self.store.db, current), {'memory_id':mid, 'version':2})
        independent = self.write(one | dict(intent_id='new-assertion'))
        self.assertEqual(independent['action'], 'ADD')
        self.assertNotIn(independent['id'], (mid, current))
        self.store.forget(independent['id'])
        self.assertEqual(excerpts(self.store.db, independent['id']), [])
        self.assertEqual(self.write(one)['action'], 'ADD')

    def test_legacy_source_grounds_exact_repeat_and_enrichment(self):
        plain = dict(action='ADD',kind='semantic',text='用户喝茶',quote='我喝茶')
        mid = self.write(plain)['id']
        self.write(dict(action='LINK',target_id=mid,quote='我喝茶'))
        self.assertEqual(self.write(assertion('first','我喝茶'))['id'], mid)
        self.assertEqual(representation(self.store.db, mid)['status'], 'ready')
        self.assertEqual(len(self.store.evidence(mid)), 3)
        with self.assertRaises(ValueError):
            self.store.commit('s','我仅在周末喝茶',[dict(action='LINK',target_id=mid,quote='喝茶')])

    def test_previous_schema_keeps_distinct_spans_and_forgets_them_together(self):
        first = assertion('a', '我喝茶')
        second = assertion('b', '我的饮品是茶')
        text = first['quote'] + '。' + second['quote'] + '。'
        runtime = self.path.parent / 'legacy'
        path = runtime / 'data' / 'live.sqlite3'
        log = runtime / 'logs' / 'turns.sqlite3'
        with closing(Store(path, log)) as old:
            old.commit('s', text, [first])
            # Reconstruct the source key shipped before multiple spans per message.
            with old.db:
                old.db.execute('CREATE TABLE legacy_pairs(memory_id INTEGER REFERENCES memories(id),'
                               'message_id INTEGER REFERENCES messages(id), quote TEXT NOT NULL,PRIMARY KEY(memory_id,message_id))')
                old.db.execute('INSERT INTO legacy_pairs SELECT * FROM sources')
                old.db.execute('DROP VIEW sources')
                old.db.execute('ALTER TABLE legacy_pairs RENAME TO sources')
                old.db.execute('DELETE FROM source_links')
                old.db.execute('CREATE INDEX idx_sources_message ON sources(message_id)')
        with patch.object(Store, 'schedule_review'), patch('v3.src.backend.service.models.config', return_value={}):
            service = SecretaryService(runtime)
        with closing(service._store) as store:
            sourced, version = service.source(1)
            self.assertEqual(([row['quote'] for row in sourced], version['version']), ([first['quote']], 1))
            message_id = sourced[0]['message_id']
            for _ in range(2):
                receipts, _ = store.commit('s', text, [second], source_message=message_id)
                self.assertEqual((receipts[0]['action'], receipts[0]['id']), ('DEDUP', 1))
            sources, _ = service.source(1)
            self.assertEqual([(r['message_id'],r['quote']) for r in sources],
                             [(message_id, first['quote']), (message_id, second['quote'])])
            self.assertEqual(store.planning_history('s')[0]['text'], first['text'])
        with closing(Store(path, log)) as reopened:
            self.assertEqual(reopened.db.execute('PRAGMA foreign_key_check').fetchall(), [])
            self.assertEqual(len(reopened.evidence(1)), 2)
            reopened.commit('s', '忘记我的饮品', [dict(action='FORGET_SOURCE',message_id=message_id,quote=second['quote'])])
            self.assertEqual(excerpts(reopened.db, 1), [])
            self.assertEqual(reopened.memories(), [])

    def test_concurrent_add_from_separate_connections_keeps_both_sources(self):
        gate = Barrier(2)
        def write(other, key):
            op = assertion(key, '新消息' + key)
            gate.wait(timeout=5)
            return other.commit(key, op['quote'], [op])[0][0]
        with closing(Store(self.path)) as second, ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(write, db, key) for db,key in [(self.store,'a'),(second,'b')]]
            receipts = [f.result(timeout=10) for f in futures]
        self.assertEqual(sorted(r['action'] for r in receipts), ['ADD','DEDUP'])
        self.assertEqual([r['id'] for r in receipts], [1,1])
        self.assertEqual(len(self.store.evidence(1)), 2)

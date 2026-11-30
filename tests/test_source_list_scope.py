"""Structured list membership stays distinct from the evidence for verifying it."""
import tempfile
import unittest
from pathlib import Path

from v3.src.backend.models import clock
from v3.src.backend.query_plan import execute, parse_plan
from v3.src.backend.retrieval import Index
from v3.src.backend.store import Store


class SourceListScopeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / 'case.sqlite3')
        self.index = Index(self.store)
        self.yes = self.add('甲已领取白杨批次', '甲', '领到', '白杨批次')
        self.no = self.add('乙拒绝领取白杨批次', '乙', '领用', '白杨批次', negated=True)
        self.wait = self.add('丙要等管理员同意才领取白杨批次', '丙', '领用', '白杨批次', condition='批准后')
        self.other = self.add('丁已领取云杉批次', '丁', '领到', '云杉批次')

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def add(self, text, actor, rel, obj, **qualifiers):
        op = dict(action='ADD', kind='semantic', text=text, quote=text,
                  facts=[dict(subject=actor, relation=rel, object=obj, quote=text, **qualifiers)])
        return self.store.commit('历史',text,[op])[0][0]['id']

    def query(self, filters=None, **settings):
        plan = parse_plan(dict(operation='list', entities=['白杨批次'], requested_fields=['领取人'],
                               filters=filters or {}, **settings))
        return execute(self.store,self.index,plan,'白杨批次的领取人',False,[],clock())

    def test_auxiliary_evidence_is_not_a_matched_list_member(self):
        kwargs = dict(relation='领到', object='白杨批次')
        rows, outcome = self.query(kwargs, _verify_list_sources=True,
                                   filter_basis={'relation':'领到','object':'白杨批次'})
        self.assertEqual([r['id'] for r in rows], [self.yes])
        self.assertEqual(outcome['matched_count'], 1)
        self.assertEqual(set(outcome['source_scope_ids']),{self.yes,self.no,self.wait})
        _, old = self.query(kwargs)
        self.assertNotIn('source_scope_ids',old)

    def test_uncertain_storage_encoding_preserves_explicit_hard_filters(self):
        # Give these rows a real stored date role distinct from the planner's generic event guess.
        with self.store.db:
            self.store.db.executemany('INSERT OR REPLACE INTO memory_times VALUES(?,?,?)',
                                      [(mid, 'deadline', 'confirmed') for mid in (self.yes,self.no,self.wait)])
        conditions = dict(state='plan',relation='ownership_status',object='claimed',time_kind='event')
        rows, result = self.query(conditions, _verify_list_sources=True)
        self.assertFalse(rows)
        self.assertEqual(set(result['source_scope_ids']),{self.yes,self.no,self.wait})
        for basis in ({'state':'只查计划'}, {'time_kind':'只查事件'}):
            _, strict = self.query(conditions, _verify_list_sources=True, filter_basis=basis)
            self.assertEqual(strict['source_scope_ids'],[])
        _, by_date=self.query(conditions,_verify_list_sources=True,
             time_constraints=[dict(role='event',start='2030-01-01',end='2030-01-01',timezone='Asia/Shanghai')])
        self.assertEqual(by_date['source_scope_ids'],[])

    def test_ids_ambiguity_and_forgetting_apply_to_the_auxiliary_set(self):
        plan=parse_plan(dict(operation='list',entities=[dict(id=self.no,name='白杨批次')], _verify_list_sources=True))
        self.assertEqual(execute(self.store,self.index,plan,'q',False,[],clock())[1]['source_scope_ids'],[self.no])
        _, ambiguous=self.query(_verify_list_sources=True,ambiguities=['哪一批？'])
        self.assertNotIn('source_scope_ids',ambiguous)
        self.store.forget(self.no)
        _, result=self.query(_verify_list_sources=True)
        self.assertNotIn(self.no,result['source_scope_ids'])
        self.assertNotIn(self.other,result['source_scope_ids'])

    def test_only_an_explicit_user_page_limit_disables_source_expansion(self):
        opts=dict(_verify_list_sources=True, budget={'page_size':1},
                  _source_question='白杨批次每页只看一条')
        _, scoped = self.query({'relation':'领到'}, **opts)
        self.assertEqual(set(scoped['source_scope_ids']), {self.yes,self.no,self.wait})
        _, invented = self.query({'relation':'领到'}, **opts, budget_basis={'page_size':'每页十条'})
        self.assertIn('source_scope_ids', invented)
        _, paged = self.query({'relation':'领到'}, **opts, budget_basis={'page_size':'每页只看一条'})
        self.assertNotIn('source_scope_ids', paged)

    def test_missing_planner_entity_requires_unambiguous_literal_fact_endpoint(self):
        plan=parse_plan(dict(operation='list',entities=[],_verify_list_sources=True,
            _source_question='白杨批次由谁领取？',_source_endpoints=['?', '白杨批次的领取者'],
            filters={'state':'plan','relation':'hypothesis'}))
        _, result=execute(self.store,self.index,plan,'改写词',False,[],clock())
        self.assertEqual(result['source_scope_entities'],['白杨批次'])
        self.assertEqual(set(result['source_scope_ids']),{self.yes,self.no,self.wait})
        plan['_source_question']='白杨批次与云杉批次由谁领取？'
        plan['_source_endpoints']=['白杨批次、云杉批次']
        self.assertNotIn('source_scope_ids',execute(self.store,self.index,plan,'q',False,[],clock())[1])


if __name__ == '__main__':
    unittest.main()


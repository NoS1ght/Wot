import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from v3.src.backend import representations, style_maintenance
from v3.src.backend.engine import Engine
from v3.src.backend.models import Client
from v3.src.backend.store import Store


class StyleMaintenanceTests(unittest.TestCase):
    def setUp(self):
        runtime = tempfile.TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        self.store = Store(Path(runtime.name) / 'isolated.db')
        self.addCleanup(self.store.close)
        self.client = Client({})
        self.engine = Engine(self.store, self.client)
        self.mid = self.seed('style.format', '版式偏好', '回答用编号')
        self.first = '以后请用小标题分段'
        self.second = '说明文字用普通段落'
        self.text = self.first + '。我的货号暂时是九。' + self.second + '。'
        self.items = [dict(id=key, kind='memory', purpose='update', quote=quote, goal=quote,
                           triple=['用户', '版式偏好', quote])
                      for key,quote in [('a',self.first),('b',self.second)]]
        self.ops = [dict(intent_id=item['id'], action='UPDATE', target_id=self.mid,
                         kind='semantic', slot='style.format', text=item['quote'], quote=item['quote'],
                         style=item['quote'], facts=[dict(subject='用户',relation='版式偏好',
                             object=item['quote'],quote=item['quote'],basis_id=item['id'],verified=True)])
                    for item in self.items]

    def seed(self,slot,relation,quote):
        records,_ = self.store.commit('另一会话',quote,[dict(action='ADD',kind='semantic',slot=slot,
            text=quote,quote=quote,style=quote,facts=[dict(subject='用户',relation=relation,object=quote,quote=quote)])])
        return records[-1]['id']

    def plan(self, ops, items, candidates=None, responses=()):
        rows = self.store.memories() if candidates is None else candidates
        body = dict(check=dict(covered=True,grounded=True,restated=self.text),operations=ops,queries=[])
        with patch.object(self.client,'call', side_effect=[(json.dumps(o),{}) for o in [body,*responses]]):
            return self.client.plan(self.text,rows,[],[],[],items,self.store.validate,rows)

    def test_two_grounded_corrections_publish_once_and_keep_only_their_source_ranges(self):
        body = dict(check=dict(covered=True,grounded=True,restated=self.text),operations=self.ops,queries=[])
        with patch.object(self.client,'call',side_effect=[(json.dumps(o),{}) for o in
                [dict(items=self.items),body]]) as call:
            result=self.engine.turn('新会话',self.text,hybrid=False)
        self.assertEqual(call.call_count,2)
        self.assertEqual([r['action'] for r in result['receipts']],['UPDATE','REPLACEMENT'])
        receipt=result['receipts'][-1]
        self.assertEqual(receipt['covered_intents'],['a','b'])
        self.assertEqual([r['id'] for r in self.store.memories()],[receipt['id']])
        self.assertEqual(representations.version_info(self.store.db,receipt['id']),dict(memory_id=self.mid,version=2))
        facts=representations.representation(self.store.db,receipt['id'])['facts']
        self.assertEqual({(f['quote'],f['offset']) for f in facts},
                         {(q,self.text.index(q)) for q in (self.first,self.second)})
        source=representations.source(self.store.db,receipt['id'])
        self.assertEqual([s['quote'] for s in source],[self.first,self.second])
        self.assertTrue(all('货号' not in s['text'] for s in source))

    def test_no_target_completion_with_incomplete_scan_or_competing_owner_slot(self):
        other=self.seed('style.audience','受众偏好','写给已经入门的人')
        rows=self.store.memories()
        for supplied in ([r for r in rows if r['id']==self.mid],None):
            if supplied is None:
                with self.store.db:
                    self.store.db.execute('UPDATE memories SET slot=? WHERE id=?',('style.format',other))
            with self.subTest(complete=supplied is None):
                ops,metric=self.plan(self.ops[:1],self.items[:1],supplied,responses=[{}])
                self.assertEqual(ops,[])
                self.assertEqual(metric['blocked_intents'],['a'])
                self.assertFalse(any(r.get('method')=='unique_live_style_target' for r in metric.get('operation_repairs',[])))

    def test_explicit_conflict_and_dependency_cannot_receive_inferred_matches(self):
        self.seed('style.audience','受众偏好','写给已经入门的人')
        index=self.store.verified_style_scope([r['id'] for r in self.store.memories()])
        item=self.items[0]
        op=self.ops[0]
        for changed_item,changed_op in [
                (dict(item,depends_on=['check']),op), (dict(item,context_refs=['earlier']),op),
                (dict(item,triple=['同学','版式偏好','小标题']),op),
                (item,dict(op,confirm_target=True)), (item,dict(op,slot='style.audience')),
                (item,dict(op,facts=[dict(op['facts'][0],condition='只有写报告时')])),
                (item,dict(op,facts=[dict(op['facts'][0],relation='受众偏好')])),
                (item,dict(op,facts=[dict(op['facts'][0],quote='这句话从未出现')]))]:
            with self.subTest(item=changed_item,op=changed_op):
                self.assertFalse(style_maintenance.certified(changed_op,{'a':changed_item},index,self.text))
        ops,metric=self.plan([dict(op,matches=[])],[item],responses=[op])
        self.assertEqual(ops,[])
        self.assertEqual(metric['validation_failures'][0]['field'],'matches')

    def test_completed_secondary_update_unblocks_its_dependent_query(self):
        question='刚才改了哪些版式要求？'
        text=self.text+question
        query=dict(id='read',kind='query',quote=question,goal=question,depends_on=['b'])
        plan=dict(check=dict(covered=True,grounded=True,restated=text), operations=self.ops, queries=[
            dict(intent_id='read',query='用户的版式偏好',plan=dict(operation='lookup',
                 entities=['用户'],requested_fields=['版式偏好'],budget={'followups':0}))])
        with (patch.object(self.client,'call',side_effect=[(json.dumps(o),{}) for o in
                 [dict(items=[*self.items,query]),plan]]),
              patch.object(self.client,'reply',return_value=('已经修改。',{}))):
            result=self.engine.turn('包含后续查询',text,hybrid=False)
        report=next(r for r in result['receipts'] if r.get('intent_id')=='read')
        self.assertEqual(report['answer_status'],'found')
        self.assertIn(next(r['id'] for r in result['receipts'] if r['action']=='REPLACEMENT'),result['ids'])

    def test_distinct_dimensions_keep_targets_and_revision_barrier_rejects_stale_writes(self):
        other=self.seed('style.audience','受众偏好','写给已经入门的人')
        second=dict(self.ops[1],target_id=other,slot='style.audience',
                    facts=[dict(self.ops[1]['facts'][0],relation='受众偏好')])
        items=[self.items[0], dict(self.items[1],triple=['用户','受众偏好',self.second])]
        ops,metric=self.plan([self.ops[0],second],items)
        self.assertEqual([(o['intent_id'],o['matches']) for o in ops],[('a',[self.mid]),('b',[other])])
        self.assertEqual(metric['style_update_coverage'],[])
        revision=self.store.revision()
        self.store.commit('并发','新的记录',[dict(action='ADD',kind='semantic',text='新的记录',quote='新的记录')])
        with self.assertRaisesRegex(ValueError,'已变更'):
            self.store.commit('本轮',self.text,ops,planning_revision=revision)
        self.assertTrue({self.mid,other} <= {m['id'] for m in self.store.memories()})

    def test_failed_fact_installation_reverts_the_group(self):
        ops,metric=self.plan(self.ops,self.items)
        self.assertEqual(len(metric['style_update_coverage']),1)
        with patch.object(representations,'persist',return_value=False), self.assertRaisesRegex(ValueError,'事实来源'):
            self.store.commit('新会话',self.text,ops)
        self.assertEqual([r['id'] for r in self.store.memories()],[self.mid])

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from v3.src.backend import representations as reps
from v3.src.backend.store import Store


def memory(summary, quote, fact_quote, **extra):
    return dict(action='ADD', kind='semantic', text=summary, quote=quote, search_terms=['词'],
                facts=[dict(subject='甲',relation='选择',object=summary,quote=fact_quote)]) | extra


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'sample.sqlite'
        self.store = Store(self.path)
        self.addCleanup(self.store.close)

    def test_repeated_unicode_ranges_are_not_guessed(self):
        quote = '赏🌼'
        raw = '甲\x00' + quote + '，再' + quote
        self.store.commit('s',raw,[memory('花',quote,'🌼')])
        s = reps.source(self.store.db,1)[0]
        self.assertEqual((s['text'],s['quote'],s['ranges'],s['ambiguous']), (raw,quote,[[2,4],[6,8]],True))
        f = reps.representation(self.store.db,1)['facts'][0]
        self.assertEqual((f['offset'],f['quote']),(None,'🌼'))
        exact = memory('地点','再赏🌼','🌼')
        self.store.commit('s',raw,[exact])
        self.assertEqual(reps.representation(self.store.db,2)['facts'][0]['offset'],7)
        literal_nul = memory('符号','甲\x00','\x00')
        self.store.commit('s',raw,[literal_nul])
        self.assertEqual(reps.representation(self.store.db,3)['facts'][0]['quote'],'\x00')
        with self.assertRaises(sqlite3.IntegrityError), self.store.db:
            self.store.db.execute("UPDATE messages SET text='另一条原文' WHERE id=1")
        self.assertEqual(reps.source(self.store.db,1)[0]['text'],raw)
        for tab in ('quote_refs','source_links','fact_entries','plan_status_entries'):
            cols = {r['name'] for r in self.store.db.execute(f'PRAGMA table_info({tab})')}
            self.assertFalse(cols.intersection({'quote','text','raw_text'}))

    def test_forget_overlap_keeps_disjoint_source_without_returning_full_text(self):
        raw = '密码丙，周末徒步'
        ops = [memory('密钥','密码丙','丙'),memory('步行','周末徒步','徒步'),memory('整段',raw,'丙')]
        self.store.commit('s',raw,ops)
        self.store.forget(1)
        self.assertEqual([r['id'] for r in self.store.memories()],[2])
        self.assertEqual(reps.source(self.store.db,1), [])
        self.assertEqual(reps.source(self.store.db,3), [])
        self.assertEqual(reps.source(self.store.db,-1), [])
        source = reps.source(self.store.db,2)[0]
        self.assertEqual((source['text'], source['quote']),('周末徒步','周末徒步'))
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM quoted_ranges WHERE instr(quote,?)',('丙',)).fetchone()[0],0)

    def test_status_points_to_its_own_source(self):
        self.store.commit('s','参加会议',[memory('会议','参加会议','参加',kind='episode',state='plan')])
        self.store.commit('s','我决定了：取消会议。',[dict(action='PLAN_STATUS',target_id=1,status='cancelled',quote='取消会议')])
        f = next(f for f in reps.representation(self.store.db,1)['facts'] if f['relation']=='status')
        self.assertEqual((f['message_id'],f['offset'],f['quote']), (2,5,'取消会议'))

    def test_supplement_preserves_original_identity_and_exact_source(self):
        text='甲选绿茶，泡两次'
        core=memory('绿茶',text,'绿茶',search_terms=[])
        self.store.commit('one',text,[core])
        extra={'search_terms':['冲泡'],'facts':[
            dict(subject='甲',relation='选择',object='红茶',quote='茶'),
            dict(subject='茶',relation='冲泡次数',object='两次',quote='泡两次')]}
        with self.store.db:
            self.assertTrue(reps.persist(self.store.db,1,1,text,text,extra,supplement=True))
        self.assertEqual(dict(self.store.db.execute('SELECT object,origin FROM fact_entries')),
                         {'绿茶':'core','两次':'derived'})
        self.assertEqual(self.store.commit('two',text,[core])[0][0]['action'],'DEDUP')
        self.assertEqual(len(reps.source(self.store.db,1)),2)
        self.assertEqual(reps.representation(self.store.db,1)['search_terms'],['冲泡'])

    def test_parallel_values_keep_independent_sources_and_the_core_identity(self):
        text = '甲喜欢散步和游泳。档案号甲七。'
        core = memory('档案','甲喜欢散步和游泳。档案号甲七。','甲七')
        self.store.commit('one',text,[core])
        def preference(value, quote):
            return dict(subject='甲',relation='喜欢',object=value,quote=quote)
        left = preference('散步','甲喜欢散步')
        right = preference('游泳','游泳')
        with self.store.db:
            self.assertTrue(reps.persist(self.store.db,1,1,text,text,{'facts':[right,left]},supplement=True))
            self.assertFalse(reps.persist(self.store.db,1,1,text,text,{'facts':[left,right]},supplement=True))
        facts = {f['object']:f for f in reps.representation(self.store.db,1)['facts']}
        self.assertEqual([(facts[obj]['quote'],facts[obj]['offset']) for obj in ('散步','游泳')],
                         [('甲喜欢散步',0),('游泳',6)])
        self.assertEqual(self.store.commit('two',text,[core])[0][0]['action'],'DEDUP')
        self.assertEqual(dict(self.store.db.execute('SELECT object,origin FROM fact_entries')),
                         {'档案':'core','散步':'derived','游泳':'derived'})

    def test_scoped_supplements_can_coexist_and_conflicting_changes_cannot_replace_core(self):
        text = '在家选茶，在办公室选水。过去选甲，之后选乙。原来选甲，改为丙。'
        core = memory('茶',text,'在家选茶',search_terms=[])
        core['facts'][0]['condition']='在家'
        self.store.commit('one',text,[core])
        def value(relation, obj, quote, **limits):
            return dict(subject='甲',relation=relation,object=obj,quote=quote,**limits)
        rows = [value('选择','水','在办公室选水',condition='在办公室'),
                value('型号','甲','过去选甲',time={'role':'event','start':'2026-05-02'}),
                value('型号','乙','之后选乙',time={'role':'event','start':'2026-05-03'}),
                value('变动','甲','原来选甲'),value('变动','丙','改为丙'),
                value('选择','茶','在家选茶',condition='在家',negated=True)]
        with self.store.db:
            self.assertTrue(reps.persist(self.store.db,1,1,text,text,{'facts':rows},supplement=True))
        facts = reps.representation(self.store.db,1)['facts']
        self.assertEqual({(f['relation'],f['object']) for f in facts},
                         {('选择','茶'),('选择','水'),('型号','甲'),('型号','乙')})
        self.assertEqual(next(f for f in facts if f['object']=='水')['condition'],'在办公室')
        self.assertFalse(any(f.get('negated') for f in facts))

    def test_supplement_cannot_expand_a_qualified_core_by_dropping_other_limits(self):
        text='周末在家喝茶。周末上午在家喝茶。'
        core=memory('茶',text,'周末在家喝茶')
        day={'role':'event','start':'2026-11-28'}
        core['facts'][0].update(condition='周末',scope='在家',certainty='confirmed',time=day)
        self.store.commit('s',text,[core])
        base=dict(subject='甲',relation='选择',object='茶',quote='周末上午在家喝茶',
                  condition='周末上午',scope='在家',certainty='confirmed',time=day)
        proposals=[dict(subject='甲',relation='选择',object='茶',quote='喝茶')]
        for missing in ('condition','scope','time','certainty'):
            proposals.append({k:v for k,v in base.items() if k!=missing})
        proposals.append(base)
        with self.store.db:
            reps.persist(self.store.db,1,1,text,text,{'facts':proposals},supplement=True)
        facts=reps.representation(self.store.db,1)['facts']
        self.assertEqual(len(facts),2)
        self.assertEqual({f['condition'] for f in facts},{'周末','周末上午'})
        self.assertTrue(all(f['scope']=='在家' and f['time']==day and f['certainty']=='confirmed' for f in facts))

    def test_legacy_invalid_span_rolls_back_replacement(self):
        with closing(Store(self.path.with_name('bad.sqlite'))) as old:
            old.commit('s','甲选乙',[memory('乙','甲选乙','乙')])
            with old.db:
                old.db.execute('DROP VIEW sources')
                old.db.execute('CREATE TABLE sources(memory_id INTEGER,message_id INTEGER,quote TEXT)')
                old.db.execute("INSERT INTO sources VALUES(1,1,'来源中没有这句话')")
        with self.assertRaisesRegex(ValueError,'不匹配'):
            Store(self.path.with_name('bad.sqlite'))
        with closing(sqlite3.connect(self.path.with_name('bad.sqlite'))) as db:
            self.assertEqual(db.execute("SELECT type FROM sqlite_master WHERE name='sources'").fetchone()[0],'table')
            self.assertEqual(db.execute('SELECT quote FROM sources').fetchone()[0],'来源中没有这句话')

    def test_legacy_first_match_and_explicit_offset_in_repeated_phrase(self):
        path = self.path.with_name('repeated.sqlite')
        with closing(Store(path)) as old:
            old.commit('s','苹果，苹果',[memory('水果','苹果','果')])
            with old.db:
                old.db.execute('CREATE TABLE old_sources AS SELECT * FROM sources')
                old.db.execute('CREATE TABLE old_facts AS SELECT * FROM memory_facts')
                old.db.execute('UPDATE old_facts SET offset=1')
                old.db.execute("INSERT INTO old_facts SELECT revision_id,subject,relation,'末句',message_id,4,quote,qualifiers FROM memory_facts")
                for name, legacy in [('sources','old_sources'),('memory_facts','old_facts')]:
                    old.db.execute('DROP VIEW '+name)
                    old.db.execute(f'ALTER TABLE {legacy} RENAME TO {name}')
                old.db.execute('DELETE FROM fact_entries')
                old.db.execute('DELETE FROM source_links')
                old.db.execute('DELETE FROM quote_refs')
        with closing(Store(path)) as new:
            self.assertEqual(reps.source(new.db,1)[0]['ranges'],[[0,2],[3,5]])
            facts = {f['object']:f for f in reps.representation(new.db,1)['facts']}
            self.assertEqual((facts['水果']['quote'],facts['水果']['offset']),('果',None))
            self.assertEqual((facts['末句']['quote'],facts['末句']['offset']),('果',4))

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from v3.src.backend.models import Client, clock
from v3.src.backend.query_plan import parse_plan
from v3.src.backend.refinement import replace_read
from v3.src.backend.retrieval import Index
from v3.src.backend.store import Store


class ClarificationReadTests(unittest.TestCase):
    def test_narrow_date_without_losing_sibling_or_widening_manual_dates(self):
        with TemporaryDirectory() as tmp, closing(Store(Path(tmp)/'data.sqlite3')) as store:
            ids=[]
            for day in ('2031-05-11','2031-05-12','2031-05-13'):
                text=day+'去图书馆'
                receipts,_=store.commit('s',text,[dict(action='ADD',kind='episode',state='plan',
                    text=text,quote=text,event_start=day,event_end=day,time_kind='event')])
                ids.append(receipts[0]['id'])
            parent=parse_plan(dict(operation='list',filters={'state':'plan'},budget={'followups':0},
                                   time_constraints=[dict(role='event',start='2031-05-11',end='2031-05-12')]))
            new_time=dict(role='event',start='2031-05-12',end='2031-05-12',basis='只看12日',timezone='Asia/Shanghai')
            model=Client({})
            self.addCleanup(model.session.close)
            model.call=Mock(return_value=(json.dumps(dict(action='search',scope='days',query='12日图书馆',
                time_constraints=[new_time]),ensure_ascii=False),{}))
            read=model.assess_clarifications('近期安排',['只看12日'],{'days':parent},[],[])['searches'][0]
            self.assertEqual(len(read['plan']['time_constraints']),2)
            selected=[dict(r,query_views={'days':None} if r['id']!=ids[2] else {'other':None}) for r in store.memories()]
            steps=[dict(intent_id='days',outcome={'hits':ids[:2]}),dict(intent_id='other',outcome={'hits':ids[2:]})]
            for upper,expected in [('2031-05-12',[ids[1]]),('2031-05-11',[])]:
                with self.subTest(upper=upper):
                    rows,_,_,hits=replace_read(store,Index(store),model,read,selected,{'steps':steps},False,[],
                        clock(),[('2031-05-11',upper)],None,lambda stage:None)
                    self.assertEqual(hits,expected)
                    self.assertEqual({r['id'] for r in rows},set(expected+[ids[2]]))

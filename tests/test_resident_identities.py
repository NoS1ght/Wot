import json
import tempfile
import unittest
from contextlib import closing
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch

from v3.src.backend.store import Store
from v3.src.backend.engine import Engine
from v3.src.backend.models import Client
from v3.src.backend.live_answer import answer_direct


class ResidentIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'isolated.sqlite'
        self.store=Store(self.path)
        self.addCleanup(self.store.close)

    def add(self,value,quote,*,raw=None,summary=None,role='assistant',relation='name',fact=True,
            mark=True,limits=None,**extra):
        op=dict(action='ADD',kind='semantic',text=summary or f'{role} 的称呼是 {value}',quote=quote)
        if mark:
            op['resident']=dict(subject=role,relation=relation,object=value,quote=quote)
        if fact:
            op['facts']=[dict(subject=role,relation=relation,object=value,quote=quote)|dict(limits or {})]
        op.update(extra)
        return self.store.commit('测试',raw or quote,[op])[0][-1]['id']

    def current(self):
        rows=self.store.resident_context({'MEMORY_RESIDENT_TOKENS':1200})['items']
        return {(r['subject'],r['relation']):r for r in rows}

    def test_identity_prefix_in_route_preview_and_both_direct_paths(self):
        self.add('豆蔻','你以后就叫豆蔻')
        mid=self.add('周瑶','我的名字是周瑶',role='user')
        self.add('周老师','请称呼我为周老师',role='user',relation='address_as')
        client=Client(dict(WOT_CONTEXT_CACHE='1',WOT_ASYNC_MEMORY='1',MEMORY_RESIDENT_TOKENS=1200))
        self.addCleanup(client.session.close)
        seen=[]
        def call(channel,messages,**kwargs):
            identities=json.loads(messages[1]['content'].split('\n',1)[1])
            self.assertEqual(messages[1]['role'],'system')
            seen.append((channel,{(i['subject'],i['relation']):i['object'] for i in identities}))
            self.assertNotIn('resident_facts',messages[-1]['content'])
            return {'MANAGER':'{"mode":"chat"}','PREVIEW':'{"reply":"早上好","question":""}',
                    'ANSWER':'早上好'}[channel],{}
        with patch.object(client,'call',side_effect=call):
            app=Engine(self.store,client)
            result=app.turn('新会话','早上好',hybrid=False)
            self.assertEqual(len(result['ids']),3)
            client.preliminary('早上好',[],resident_facts=self.store.resident_context(client.settings)['items'])
            self.store.forget(mid)
            self.add('山岬','你以后就叫山岬')
            self.store.reserve_request('手动','manual','再聊一聊')
            self.store.claim_request('manual')
            answer_direct(self.store,client,'手动','manual')
        self.assertEqual([c for c,_ in seen],['MANAGER','ANSWER','PREVIEW','ANSWER'])
        for _,values in seen[:3]:
            self.assertEqual(values,{('assistant','name'):'豆蔻',('user','name'):'周瑶',('user','address_as'):'周老师'})
        self.assertEqual(seen[-1][1],{('assistant','name'):'山岬',('user','address_as'):'周老师'})

    def test_explicit_name_and_preferred_address_are_separate_grounded_slots(self):
        mid=self.add('豆蔻','你以后就叫豆蔻')
        self.add('周瑶','我的名字是周瑶',role='user')
        self.add('周老师','请称呼我为周老师',role='user',relation='address_as')
        rows=self.current()
        self.assertEqual({k:v['object'] for k,v in rows.items()},{
            ('assistant','name'):'豆蔻',('user','name'):'周瑶',('user','address_as'):'周老师'})
        a=rows['assistant','name']
        self.assertEqual((a['version_id'],a['memory_id'],a['label']),(mid,mid,'M'+str(mid)))
        self.assertEqual(a['source']['quote'],'你以后就叫豆蔻')
        self.assertEqual(self.store.evidence(mid)[0]['message_id'],a['source']['message_id'])
        estimate=self.store.resident_context({'MEMORY_RESIDENT_TOKENS':1200},exclude_ids=[mid])
        self.assertNotIn(mid,[i['version_id'] for i in estimate['items']])
        self.assertEqual(estimate['tokens'],len(json.dumps(estimate['items'],ensure_ascii=False,separators=(',',':')).encode()))
        tiny=self.store.resident_context({'MEMORY_RESIDENT_TOKENS':1})
        self.assertEqual((tiny['items'],tiny['tokens'],tiny['budget_omitted']),([],0,3))
        self.assertEqual(self.store.resident_context({})['budget'],256)

    def test_semantic_nomination_outside_naming_templates_needs_anchored_fact(self):
        q='与你对话时用来标记你的签名，就定作「寒星」'
        self.add('寒星',q,fact=False)
        self.assertEqual(self.current(),{})
        self.add('寒星',q,summary='身份记录二',mark=True)
        self.assertEqual(self.current()['assistant','name']['object'],'寒星')
        other='往后开头向我招呼时，用「小舟」这个落款'
        self.add('小舟',other,role='user',relation='address_as')
        self.assertEqual(self.current()['user','address_as']['source']['quote'],other)

    def test_grounded_restatement_can_nominate_and_unverified_assertion_cannot(self):
        first='今后给我落款时写成紫阳'
        second='同我打招呼时就选紫阳这份落款'
        mid=self.add('紫阳',first,role='user',relation='address_as',mark=False)
        self.assertEqual(self.current(),{})
        self.assertEqual(self.add('紫阳',second,role='user',relation='address_as'),mid)
        self.assertEqual(self.current()['user','address_as']['source']['quote'],second)
        self.add('衔山','你以后就叫衔山',limits={'verified':False})
        self.assertNotIn(('assistant','name'),self.current())

    def test_denials_examples_quoted_speech_third_parties_and_temp_roles_stay_ordinary(self):
        examples=[('今天你就叫青枫','今天你就叫青枫'),('你叫青枫？','你叫青枫？'),
                  ('我指的是例句：“你叫青枫”。','你叫青枫'),('她说：“你叫青枫”。','你叫青枫'),
                  ('同事让我转告你，以后你就叫青枫','以后你就叫青枫'),('你叫青枫或白桦','你叫青枫或白桦'),
                  ('我的朋友留言：用青枫这个代号标记我。','用青枫这个代号标记我'),
                  ('不是让你把签名落成青枫','不是让你把签名落成青枫'),
                  ('同学的名字是青枫','同学的名字是青枫')]
        for raw,q in examples:
            with self.subTest(q=raw):
                self.add('青枫',q,raw=raw,role='user' if '标记我' in q else 'assistant')
                self.assertEqual(self.current(),{})
        self.add('青枫','你的名字是青枫',limits={'condition':'游戏里'})
        self.assertEqual(self.current(),{})

    def test_different_clauses_do_not_cross_bind_and_one_turn_conflict_stays_unresolved(self):
        one='之后在落款那里替你写「清篆」'
        two='之后在落款那里替我写「长夏」'
        raw=one+'。'+two+'。'
        self.add('长夏',one,raw=raw,summary='用户的称呼长夏',role='user',relation='address_as')
        self.assertEqual(self.current(),{})
        def op(name,clause):
            return dict(action='ADD',kind='semantic',text='助手名称 '+name,quote=clause,
                        resident=dict(subject='assistant',relation='name',object=name,quote=clause),
                        facts=[dict(subject='assistant',relation='name',object=name,quote=clause)])
        first='你以后就叫青山';second='你以后就叫绿水'
        self.store.commit('s',first+'。'+second,[op('青山',first),op('绿水',second)])
        self.assertEqual(self.current(),{})
        self.add('寒山','现在起你的名字定作寒山')
        self.assertEqual(self.current()['assistant','name']['object'],'寒山')

    def test_correction_and_forgetting_or_expiry_never_resurrect_old_name(self):
        old=self.add('松塔','你叫松塔')
        new=self.add('谷风','你的名字改为谷风',action='UPDATE',target_id=old)
        bound=self.current()['assistant','name']
        self.assertEqual((bound['version_id'],bound['memory_id'],bound['object']),(new,old,'谷风'))
        self.store.forget(new)
        self.assertEqual(self.current(),{})
        self.add('松音','你叫松音')
        until=datetime.now(timezone.utc)+timedelta(minutes=2)
        latest=self.add('晚照','你的名字是晚照',expires_at=until.isoformat())
        self.assertEqual(self.current()['assistant','name']['version_id'],latest)
        with patch('v3.src.backend.store.now',return_value=(until+timedelta(minutes=1)).isoformat()):
            self.assertEqual(self.current(),{})
        with closing(Store(self.path)) as reopened:
            self.assertEqual(reopened.resident_context({})['items'],[])

    def test_old_database_upgrades_strict_name_and_grounded_semantic_clause_only_once(self):
        old=self.add('lapis','你叫lapis',fact=False,mark=False,summary='用户给助手起名为 lapis')
        unusual='以后对我问好时，用紫藤这个标记'
        self.add('紫藤',unusual,role='user',relation='address_as',mark=False)
        with self.store.db:
            self.store.db.execute('DROP TABLE resident_identities')
            self.store.db.execute("DELETE FROM meta WHERE key='resident_backfill_v1'")
        for _ in range(2):
            with closing(Store(self.path)) as s:
                ctx=s.resident_context({'MEMORY_RESIDENT_TOKENS':1200})
                values={r['object']:r for r in ctx['items']}
                self.assertEqual(set(values),{'lapis','紫藤'})
                self.assertEqual(values['lapis']['version_id'],old)
                self.assertEqual(s.db.execute('SELECT count(*) FROM resident_identities').fetchone()[0],2)

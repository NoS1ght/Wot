"""Exercise idle scheduling with a replay clock, independent DB connections and offline model replies."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

from v3.src.backend import proactive, transcript
from v3.src.backend.service import SecretaryService
from v3.src.backend.store import Store


HOUR = 3600
BEIJING = timezone(timedelta(hours=8))
START = datetime(2030, 1, 2, 9, tzinfo=BEIJING).timestamp()
MESSAGE = '你想聊聊构图吗？'
OPEN_QUESTION = dict(supported=True,claims=[])


class ProactiveScheduleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'offline.sqlite'
        self.store = Store(self.path)
        self.addCleanup(lambda: self.store.close())
        self.settings = dict(WOT_PROACTIVE='1', WOT_PROACTIVE_SIGMA_HOURS='2',
                             WOT_PROACTIVE_QUIET='22:00-08:00', WOT_PROACTIVE_MAX='1',
                             WOT_PROACTIVE_COOLDOWN_HOURS='6')
        self.client = Mock()
        self.answers=iter([dict(tools=[],query=''),dict(message=MESSAGE,sources=[]),OPEN_QUESTION])
        self.client.checked.side_effect = self.reply

    def reply(self, channel, messages, validate, stage, **kwargs):
        return validate(json.dumps(next(self.answers), ensure_ascii=False)),{}

    def say(self, at=START, key='r1', finished=True):
        stamp = datetime.fromtimestamp(at, timezone.utc).isoformat()
        with patch('v3.src.backend.store.now', return_value=stamp):
            req = self.store.reserve_request('session',key,'我在准备毕业作品，想试试新构图。')
            self.store.claim_request(key)
            if finished:
                self.store.add_answer('session','可以接着聊。',[],[],req['user_message_id'], request_id=key)
        return req

    def tick(self, at, store=None, client=None):
        return proactive.tick(store or self.store,client or self.client,self.settings,
                              now=at,gauss=lambda mean, sigma: mean)

    def scheduled(self):
        return self.store.db.execute('SELECT * FROM proactive_schedule WHERE id=1').fetchone()

    def events(self):
        return self.store.db.execute('''SELECT p.source,m.role,m.id,m.text,m.session FROM proactive_events p
            JOIN messages m ON p.message_id=m.id ORDER BY m.id''').fetchall()

    def test_truncated_distribution_resamples_and_uses_configured_sigma(self):
        samples=iter([.10,.19,.5])
        seen=[]
        def sample(mean,sigma):
            seen.append((mean,sigma))
            return next(samples)*mean
        self.settings['WOT_PROACTIVE_SIGMA_HOURS']='3'
        self.assertEqual(proactive.sample_delay(self.settings,gauss=sample),2.5*HOUR)
        self.assertEqual(len(seen),3)
        self.assertAlmostEqual(seen[0][1]/seen[0][0],3/5)

    def test_new_input_cancels_old_due_and_schedule_survives_restart(self):
        self.say()
        self.tick(START)
        old=self.scheduled()['due']
        self.assertAlmostEqual(old,START+5*HOUR,delta=1)
        self.say(at=START+2*HOUR,key='r2')
        self.tick(START+2*HOUR)
        new=self.scheduled()['due']
        self.assertAlmostEqual(new,old+2*HOUR,delta=1)
        anchor=self.scheduled()['anchor']
        self.store.close()
        self.store=Store(self.path)
        self.tick(old)
        self.assertEqual(self.scheduled()['due'],new)
        self.assertEqual(self.events(),[])
        self.client.checked.assert_not_called()
        self.tick(new+1)
        rows=self.events()
        self.assertEqual([(r['role'],r['session'],r['text']) for r in rows],[('assistant','session',MESSAGE)])
        self.assertTrue(rows[0]['source'])
        history=transcript.page(self.store.db,'session')[0]
        self.assertTrue(any(row['s']==MESSAGE and not row['me'] for row in history))
        self.tick(new+2)
        self.tick(new+24*HOUR)
        self.assertEqual(self.scheduled()['anchor'],anchor)
        self.assertEqual(len(self.events()),1)
        self.assertEqual(self.client.checked.call_count,3)

    def test_privacy_refresh_does_not_reset_unanswered_message_limit(self):
        self.say()
        self.tick(START)
        due=self.scheduled()['due']
        self.assertTrue(self.tick(due+1))
        with self.store.db:
            self.store.bump(privacy=True,keep_display=True)
        self.tick(due+2)
        self.tick(due+24*HOUR)
        self.assertEqual(self.scheduled()['sent'],1)
        self.assertEqual(len(self.events()),1)
        self.assertEqual(self.client.checked.call_count,3)

    def test_quiet_hours_across_midnight_and_inflight_requests(self):
        evening=START+9*HOUR
        req=self.say(at=evening,finished=False)
        self.tick(evening)
        self.tick(evening+5*HOUR)
        self.tick(evening+13*HOUR)
        self.client.checked.assert_not_called()
        self.tick(evening+15*HOUR)
        self.client.checked.assert_not_called()
        self.store.add_answer('session','这轮已处理',[],[],req['user_message_id'],request_id='r1')
        self.tick(evening+16*HOUR)
        self.assertEqual(len(self.events()),1)

    def test_quiet_window_alone_suppresses_an_otherwise_due_message(self):
        evening=START+9*HOUR
        self.say(at=evening)
        self.tick(evening)
        self.tick(evening+5*HOUR)
        self.tick(evening+13*HOUR)
        self.client.checked.assert_not_called()
        self.tick(evening+15*HOUR)
        self.assertEqual(len(self.events()),1)

    def test_two_schedulers_and_input_arriving_during_generation(self):
        self.say()
        self.tick(START)
        due=self.scheduled()['due']+1
        entered,finish=Event(),Event()
        responses=iter([dict(tools=[],query=''),dict(message=MESSAGE,sources=[])])
        def hold_generation(channel,messages,validate,stage,**kwargs):
            result=next(responses)
            if 'message' in result:
                entered.set()
                if not finish.wait(6): raise RuntimeError('test did not release model')
            return validate(json.dumps(result,ensure_ascii=False)),{}
        self.client.checked.side_effect=hold_generation
        rival=Mock()
        with closing(self.store.fork()) as worker, ThreadPoolExecutor(1) as pool:
            first=pool.submit(self.tick,due,worker)
            try:
                self.assertTrue(entered.wait(4),'first scheduler did not reach generation')
                self.tick(due,client=rival)
                rival.checked.assert_not_called()
                self.say(at=due+1,key='r2')
            finally:
                finish.set()
            first.result(timeout=8)
        self.assertFalse(self.events(),'an old lease published after the user returned')
        self.tick(due+2)
        self.assertGreater(self.scheduled()['due'],due+HOUR)

    def test_failed_user_request_still_resets_idle_timer_without_exposing_unusable_text(self):
        self.say()
        self.tick(START)
        self.say(at=START+HOUR,key='r2',finished=False)
        self.store.fail_request('r2')
        self.tick(START+HOUR)
        self.assertAlmostEqual(self.scheduled()['due'],START+6*HOUR,delta=1)
        self.tick(START+5*HOUR)
        self.client.checked.assert_not_called()

    def test_flag_off_creates_no_message_even_after_due(self):
        self.say()
        self.tick(START)
        self.settings['WOT_PROACTIVE']='0'
        self.tick(START+8*HOUR)
        self.client.checked.assert_not_called()
        self.assertEqual(self.events(),[])

    def test_invalid_configuration_disables_only_proactive_conversation(self):
        invalid=dict(self.settings,WOT_PROACTIVE_SIGMA_HOURS='invalid')
        with tempfile.TemporaryDirectory() as runtime, patch('v3.src.backend.models.config',return_value=invalid):
            with closing(SecretaryService(runtime)) as service:
                self.assertIsNone(service._proactive)
                request=service._store.reserve_request('s','r','今天继续测试')
                self.assertEqual(request['status'],'queued')

    def test_same_timestamp_uses_submission_order_and_clarification_resets_again(self):
        self.say(key='z-earlier')
        self.tick(START)
        first=self.scheduled()['anchor']
        req=self.say(key='a-later',finished=False)
        self.store.enable_experience('a-later',req['epoch'],{})
        self.tick(START)
        second=self.scheduled()['anchor']
        self.assertNotEqual(second,first)
        later=datetime.fromtimestamp(START+HOUR,timezone.utc).isoformat()
        with patch('v3.src.backend.store.now',return_value=later):
            self.store.add_clarification('session','a-later','补充一句','detail')
        self.tick(START+HOUR)
        self.assertNotEqual(self.scheduled()['anchor'],second)
        self.assertAlmostEqual(self.scheduled()['due'],START+6*HOUR,delta=1)

    def test_user_write_transaction_replaces_schedule_even_before_next_tick(self):
        self.settings['WOT_PROACTIVE_SIGMA_HOURS']='0'
        with closing(proactive.Worker(self.store,self.client,self.settings)):
            self.say(key='one')
            with closing(self.store.fork()) as reader:
                due=reader.db.execute('SELECT due FROM proactive_schedule WHERE id=1').fetchone()[0]
                self.assertEqual(due,START+5*HOUR)
            req=self.say(at=START+HOUR,key='two',finished=False)
            self.store.enable_experience('two',req['epoch'],{})
            self.assertEqual(self.scheduled()['due'],START+6*HOUR)
            stamp=datetime.fromtimestamp(START+2*HOUR,timezone.utc).isoformat()
            with patch('v3.src.backend.store.now',return_value=stamp):
                self.store.add_clarification('session','two','一条新补充','extra')
            self.assertEqual(self.scheduled()['due'],START+7*HOUR)
            self.client.checked.assert_not_called()

    def test_invalid_sources_retry_and_recover_after_expired_lease(self):
        self.say()
        self.tick(START)
        due=self.scheduled()['due']
        self.answers=iter([dict(tools=[],query=''),dict(message=MESSAGE,sources=['D99999']),
                           dict(tools=[],query=''),dict(message=MESSAGE,sources=[]),OPEN_QUESTION])
        self.tick(due)
        self.assertEqual(self.events(),[])
        retry=self.scheduled()['due']
        self.assertGreater(retry,due)
        with self.store.db:
            self.store.db.execute("UPDATE proactive_schedule SET lease='crashed-worker',lease_until=? WHERE id=1",
                                  (retry+600,))
        self.store.close()
        self.store=Store(self.path)
        self.tick(retry)
        self.assertEqual(self.client.checked.call_count,2)
        self.tick(retry+601)
        self.assertEqual(len(self.events()),1)
        self.tick(retry+602)
        self.assertEqual(self.client.checked.call_count,5)

    def test_optional_lookup_is_scoped_to_chosen_tools_and_cooldown(self):
        req=self.say()
        self.settings.update(WOT_PROACTIVE_MAX='2',WOT_PROACTIVE_COOLDOWN_HOURS='7',WOT_PROACTIVE_QUIET='off')
        with self.store.db:
            self.store.db.execute("INSERT INTO tasks(session,title,due,repeat) VALUES('session','带上画笔',?,'once')",
                                  ('2030-01-03T12:00:00+08:00',))
        ref='D'+str(req['user_message_id'])
        self.answers=iter([dict(tools=['tasks']),dict(message='画笔准备起来了吗？',sources=['T1']),
                           dict(supported=True,claims=[dict(ref='T1',quote='带上画笔')]),
                           dict(tools=[]),dict(message='上次你提到毕业作品，要聊聊构图吗？',sources=[ref]),
                           dict(supported=True,claims=[dict(ref=ref,quote='我在准备毕业作品')])])
        self.tick(START)
        due=self.scheduled()['due']
        with patch('v3.src.backend.retrieval.Index.search',side_effect=AssertionError('unrequested lookup')) as lookup:
            self.tick(due)
            self.assertEqual(len(self.events()),1)
            prompts=[json.loads(call.args[1][-1]['content']) for call in self.client.checked.call_args_list]
            self.assertIn('带上画笔',prompts[1]['sources']['T1'])
            self.tick(due+6*HOUR)
            self.assertEqual(self.client.checked.call_count,3)
            self.tick(due+7*HOUR+1)
            self.assertEqual(len(self.events()),2)
            lookup.assert_not_called()

    def test_unsubstantiated_personal_claim_and_fabricated_quote_are_never_delivered(self):
        self.settings['WOT_PROACTIVE_QUIET']='off'
        req=self.say()
        self.tick(START)
        ref='D'+str(req['user_message_id'])
        for review in [dict(supported=False,claims=[]),
                       dict(supported=True,claims=[dict(ref=ref,quote='你明天要布展')]),
                       dict(supported=True,claims=[])]:
            with self.subTest(review=review):
                self.answers=iter([dict(tools=[]),dict(message='你明天布展做好准备了吗？',sources=[ref]),review])
                calls=self.client.checked.call_count
                self.tick(self.scheduled()['due'])
                self.assertEqual(self.client.checked.call_count-calls,3)
                self.assertEqual(self.events(),[])

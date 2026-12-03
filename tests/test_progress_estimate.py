"""Offline coverage for duration estimates, model isolation and engine milestones."""
import json
import sqlite3
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from v3.src.backend.progress_estimate import TurnProgress, history_profile, refresh_portable_profiles


SETTINGS = {'MANAGER_MODEL': 'planner', 'ANSWER_MODEL': 'writer'}


class TurnProgressTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.executescript("""
            ATTACH ':memory:' AS logs;
            CREATE TABLE logs.turns (id INTEGER PRIMARY KEY, metrics TEXT);
            CREATE TABLE logs.turn_context (turn_id INTEGER PRIMARY KEY, trace TEXT);
        """)
        patcher = patch('v3.src.backend.progress_estimate.time.monotonic', return_value=0)
        self.clock = patcher.start()
        self.addCleanup(patcher.stop)

    def add(self, metrics, trace=None):
        rid = self.db.execute('INSERT INTO logs.turns(metrics) VALUES(?)', (json.dumps(metrics),)).lastrowid
        if trace is not None:
            self.db.execute('INSERT INTO logs.turn_context VALUES(?,?)', (rid, json.dumps(trace)))

    def sample(self):
        trace = dict(stage_times=[
            dict(stage='意图助手 · 拆解请求', ms=20000),
            dict(stage='上下文模块 · 整理证据与操作回执', ms=5000),
            dict(stage='回答助手 · 生成回复', ms=30000),
        ], model_calls=[
            dict(channel='MANAGER', stage='意图拆解', http_ms=18000, messages=[dict(content='机密' * 100)]),
            dict(channel='ANSWER', http_ms=30000, messages=[dict(content='机密' * 100)]),
            dict(channel='PREVIEW', http_ms=90000, messages=[dict(content='机密')]),
        ])
        return history_profile(SETTINGS, '机密' * 50, trace, 57000)

    def test_packaged_samples_seed_a_new_machine_until_a_local_turn_finishes(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'timing-samples.json'
            settings=dict(SETTINGS,WOT_TIMING_SAMPLES=str(path))
            self.add({'progress_profile':dict(self.sample(),unrelated_text='不能导出')})
            refresh_portable_profiles(self.db,path)
            self.db.execute('DELETE FROM logs.turns')
            refresh_portable_profiles(self.db,path)
            self.assertNotIn('unrelated_text',path.read_text(encoding='utf-8'))
            cold=TurnProgress.from_history(self.db,settings,'测试')
            self.assertEqual(cold.snapshot('running')['eta_basis'],'参考试用样本')
            self.assertGreater(cold.snapshot('running')['eta_seconds'],0)
            self.assertIsNone(TurnProgress.from_history(self.db,dict(settings,ANSWER_MODEL='new'),'测试').snapshot('running')['eta_seconds'])
            self.add({'progress_profile':dict(self.sample(),input_chars=25)})
            refresh_portable_profiles(self.db,path)
            self.assertEqual(len(json.loads(path.read_text(encoding='utf-8'))),2)
            self.assertFalse(TurnProgress.from_history(self.db,settings,'测试').portable)

    def test_size_adjustment_affects_http_time_only_and_preserves_privacy(self):
        profile = self.sample()
        self.assertNotIn('机密', json.dumps(profile, ensure_ascii=False))
        self.assertEqual(sum(profile['http_ms']), 48000)
        self.assertEqual(sum(profile['prompt_chars']), 400)
        self.assertEqual(sum(profile['wall_ms']), 57000)
        self.add({'progress_profile': profile})
        small = TurnProgress.from_history(self.db, SETTINGS, '一' * 100)
        large = TurnProgress.from_history(self.db, SETTINGS, '二' * 300)
        self.assertEqual(small.snapshot('running')['eta_seconds'], 60)
        self.assertEqual(large.snapshot('running')['eta_seconds'], 105)
        self.assertIn('粗估', large.snapshot('running')['eta_basis'])
        # Polling and transitions do not access the database after loading samples.
        self.db.close()
        small.advance('回答助手 · 生成回复')
        self.clock.return_value = 12
        snap = small.snapshot('running')
        self.assertEqual(snap['eta_seconds'], 20)
        self.assertEqual(snap['stage_index'], 6)
        self.assertNotEqual(snap['time_fraction'], snap['stage_index'] / snap['stage_total'])
        self.clock.return_value = 60
        self.assertIsNone(small.snapshot('running')['eta_seconds'])
        self.assertIn('超过', small.snapshot('running')['eta_basis'])
        self.assertEqual(small.snapshot('running')['time_fraction'], snap['time_fraction'])

    def test_off_model_or_invalid_profile_does_not_supply_estimate(self):
        self.add({'progress_profile': self.sample(), 'total_ms': 40000}, {'input': '往事'})
        self.add({'progress_profile': dict(self.sample(), wall_ms=['nan'])})
        self.db.execute("INSERT INTO logs.turns(metrics) VALUES('broken json')")
        tracker = TurnProgress.from_history(self.db, dict(SETTINGS, ANSWER_MODEL='other'), '问题')
        self.assertIsNone(tracker.snapshot('running')['eta_seconds'])
        self.assertIsNone(tracker.snapshot('running')['time_fraction'])

    def test_unlabelled_legacy_samples_report_rough_estimate_and_exclude_failures(self):
        self.add({'total_ms': 20000}, {'input': '机密'})
        self.add({'total_ms': 2000000, 'answer_mode': 'error'}, {'input': '机密'})
        tracker = TurnProgress.from_history(self.db, SETTINGS, '写作')
        snap = tracker.snapshot('running')
        self.assertEqual(snap['eta_seconds'], 20)
        self.assertEqual(snap['eta_basis'], '本机历史粗估，旧记录未标模型')
        self.clock.return_value = 200
        self.assertIsNone(tracker.snapshot('running')['eta_seconds'])

    def test_stages_only_advance_and_only_success_finishes(self):
        tracker = TurnProgress.from_history(self.db, SETTINGS, '内容')
        self.assertEqual(tracker.snapshot('queued')['stage_index'], 0)
        nodes = [('意图助手 · 拆解请求', 1), ('检索模块 · 准备管理候选', 2),
                 ('管理助手 · 还原原意并核对操作与查询', 3), ('记忆与事务模块 · 提交本轮操作', 4),
                 ('等待前一条消息的写入结果', 4), ('检索模块 · 并行执行 2 项独立查询', 4),
                 ('管理助手 · 核验来源 1/4', 5), ('检索模块 · 读取下一页', 5),
                 ('管理助手 · 跨批复核待定证据', 5), ('回答助手 · 生成回复', 6),
                 ('记录模块 · 保存回复与召回摘要', 7)]
        for label, index in nodes:
            tracker.advance(label)
            self.assertEqual(tracker.snapshot('running')['stage_index'], index)
        error = tracker.snapshot('failed')
        self.assertLess(error['stage_index'], error['stage_total'])
        self.assertIsNone(error['eta_seconds'])
        done = tracker.snapshot('completed')
        self.assertEqual((done['stage_index'], done['eta_seconds'], done['time_fraction']), (8, 0, 1))

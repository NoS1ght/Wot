"""Estimate elapsed-time progress separately from the milestones reached by the engine."""
import json
import math
import time
import logging
from pathlib import Path
from statistics import median

# Indices describe milestones entered. Finishing the save callback is still in flight.
_COMPLETE = 8
_STAGE_PREFIXES = (
    ('意图助手 ·', 1),
    ('检索模块 · 准备管理候选', 2),
    ('管理助手 · 还原原意', 3),
    ('记忆与事务模块 ·', 4),
    ('事务模块 ·', 4),
    ('检索模块 ·', 4),
    ('管理助手 · 判断是否需要补查', 4),
    ('管理助手 · 从原文提取事实', 4),
    ('管理助手 · 核验当事人的承诺', 4),
    ('上下文模块 ·', 5),
    ('管理助手 · 筛选证据', 5),
    ('管理助手 · 跨批复核', 5),
    ('管理助手 · 核验来源', 5),
    ('管理助手 · 核对最终证据组', 5),
    ('管理助手 · 复核有分歧', 5),
    ('管理助手 · 提取本轮', 5),
    ('管理助手 · 区分回答依据', 5),
    ('回答助手 ·', 6),
    ('记录模块 ·', 7),
)


def _node(label):
    return next((index for prefix, index in _STAGE_PREFIXES if label.startswith(prefix)), 0)


def _model_pair(settings):
    return [str(settings.get(key) or '').strip() for key in ('MANAGER_MODEL', 'ANSWER_MODEL')]


def _positive(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def history_profile(settings, text, trace, total_ms):
    """Persist only model names, wall times and counts, including HTTP prompt lengths."""
    wall = [0.0] * _COMPLETE
    node = 0
    for step in trace.get('stage_times', ()):
        node = max(node, _node(step['stage']))
        if _positive(step.get('ms')):
            wall[node] += step['ms']
    # Engine records a stage when entering the next one; its total includes the save tail.
    wall[-1] += max(0.0, total_ms - sum(wall))

    http = [0.0] * _COMPLETE
    chars = [0] * _COMPLETE
    counts = [0] * _COMPLETE
    for call in trace.get('model_calls', ()):
        if not _positive(call.get('http_ms')):
            continue
        channel = call.get('channel')
        if channel == 'ANSWER':
            node = 6
        elif channel in ('EVIDENCE','LOCAL_RELEVANCE'):
            node = 5
        elif channel == 'MANAGER':
            stage = call.get('stage', '')
            node = {'意图拆解': 1, '补查决策': 4, '原文抽取': 4, '承诺核验': 4}.get(stage, 3)
        else:
            # Preview runs concurrently and is not on the final answer's critical path.
            continue
        http[node] += call['http_ms']
        chars[node] += sum(len(m['content']) for m in call.get('messages', ()) if isinstance(m.get('content'), str))
        counts[node] += 1
    return dict(models=_model_pair(settings), input_chars=len(text), wall_ms=wall,
                http_ms=http, prompt_chars=chars, calls=counts)


def _duration_sample(profile, size):
    fields = [profile.get(k) for k in ('wall_ms', 'http_ms', 'prompt_chars', 'calls')]
    if any(not isinstance(field, list) or len(field) != _COMPLETE for field in fields):
        return None
    if any(value != 0 and not _positive(value) for field in fields for value in field):
        return None
    old_size = profile.get('input_chars')
    if not _positive(old_size) or not any(fields[0]):
        return None
    seconds = []
    for wall, http, chars, calls in zip(*fields):
        # Only the prompt's user-input portion changes here. Cap extrapolation when
        # most service time is output generation or simultaneous HTTP calls overlap.
        ratio = 1 + (size - old_size) * calls / chars if chars else 1
        scale = min(2.0, max(0.5, ratio))
        seconds.append((wall + min(wall, http) * (scale - 1)) / 1000)
    return abs(math.log(max(1, size) / old_size)), seconds


_FIELDS=('models','input_chars','wall_ms','http_ms','prompt_chars','calls')


def _profiles(values):
    for value in values:
        if not isinstance(value,dict):
            continue
        pair=value.get('models')
        if (not isinstance(pair,list) or len(pair)!=2 or not all(isinstance(x,str) and x for x in pair)
                or not _positive(value.get('input_chars')) or not _duration_sample(value,value['input_chars'])):
            continue
        yield {field:value[field] for field in _FIELDS}


def _portable_profiles(path):
    if path:
        try:
            rows=json.loads(Path(path).read_text(encoding='utf-8'))
            if isinstance(rows,list):
                return list(_profiles(rows[:48]))
        except (ValueError,OSError):
            pass
    return []


def local_profiles(db):
    rows=db.execute("""SELECT CASE WHEN json_valid(metrics) THEN json_extract(metrics,'$.progress_profile') END
                       FROM logs.turns ORDER BY id DESC LIMIT 48""")
    for (raw,) in rows:
        if isinstance(raw,str):
            try:
                yield from _profiles([json.loads(raw)])
            except ValueError:
                continue


def refresh_portable_profiles(db,path):
    if not path:
        return
    try:
        previous=_portable_profiles(path)
        profiles=[]
        for profile in [*local_profiles(db),*previous]:
            if profile not in profiles:
                profiles.append(profile)
        profiles=profiles[:48]
        if profiles!=previous:
            dest=Path(path)
            temp=dest.with_suffix('.json.tmp')
            temp.write_text(json.dumps(profiles,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
            temp.replace(dest)
    except OSError:
        logging.getLogger(__name__).warning('试用估时样本文件写入失败')


class TurnProgress:
    def __init__(self, samples=(), legacy=(), portable=False):
        self.samples = samples
        self.legacy = legacy
        self.portable = portable
        self.index = 0
        self.time_fraction = None
        self.started = self.entered = time.monotonic()

    @classmethod
    def from_history(cls, db, settings, text):
        size = len(text)
        pair = _model_pair(settings)
        samples = []
        # SQLite projects only aggregate fields. The primary-key limit also bounds
        # work if all recent data came from another model or predates profiling.
        for portable in (False,True):
            profiles=_portable_profiles(settings.get('WOT_TIMING_SAMPLES')) if portable else local_profiles(db)
            samples=[_duration_sample(p,size) for p in profiles if p['models']==pair]
            if samples:
                samples.sort(key=lambda item: item[0])
                return cls(samples=[durations for _,durations in samples[:8]],portable=portable)

        # Legacy traces lack model IDs. Select only scalar lengths and wall times,
        # and exclude failures and any profiles known to use a different model.
        rows = db.execute("""
            SELECT json_extract(t.metrics,'$.total_ms'),
                   length(json_extract(CASE WHEN json_valid(c.trace) THEN c.trace END,'$.input'))
            FROM (SELECT id, metrics FROM logs.turns ORDER BY id DESC LIMIT 12) t
            LEFT JOIN logs.turn_context c ON c.turn_id=t.id
            WHERE CASE WHEN json_valid(t.metrics) THEN
                json_type(t.metrics,'$.progress_profile') IS NULL AND
                coalesce(json_extract(t.metrics,'$.answer_mode'),'') != 'error' END
        """)
        legacy = [(abs(math.log(max(1, size) / chars)), ms / 1000)
                  for ms, chars in rows if _positive(ms) and _positive(chars)]
        legacy.sort(key=lambda item: item[0])
        return cls(legacy=[seconds for _, seconds in legacy[:5]])

    def advance(self, stage):
        index = _node(stage)
        if index > self.index:
            self.index = index
            self.entered = time.monotonic()

    def snapshot(self, status):
        result = dict(stage_index=self.index, stage_total=_COMPLETE, eta_seconds=None,
                      time_fraction=self.time_fraction, eta_basis='历史样本不足，暂无法估时')
        if status in ('done', 'completed'):
            return dict(result, stage_index=_COMPLETE, eta_seconds=0, time_fraction=1.0, eta_basis='已完成')
        if status in ('error', 'failed', 'cancelled', 'canceled'):
            return dict(result, eta_basis='已停止')
        if status == 'queued':
            return dict(result, eta_basis='等待开始处理')
        now = time.monotonic()
        elapsed = max(0, now - self.started)
        if self.samples:
            spent = max(0, now - self.entered)
            if self.index == 0:
                remaining = median(map(sum, self.samples)) - elapsed
            else:
                # Once an optional stage is actually entered, compare paths that ran it.
                paths = [s for s in self.samples if s[self.index] > 0]
                if not paths:
                    return dict(result, eta_basis='同模型缺少当前阶段的耗时样本')
                current = [s[self.index] for s in paths if s[self.index] > spent]
                if not current:
                    return dict(result, eta_basis='当前阶段已超过同模型历史耗时')
                remaining = median(current) - spent + median(sum(s[self.index + 1:]) for s in paths)
            basis = f'同模型 {len(self.samples)} 轮历史粗估' if len(self.samples) < 3 else '同模型历史阶段、请求耗时和输入长度估算'
            if self.portable:
                basis='参考试用样本'
        elif self.legacy:
            remaining = median(self.legacy) - elapsed
            basis = '本机历史粗估，旧记录未标模型'
        else:
            return result
        if remaining <= 0:
            return dict(result, eta_basis=basis + '，已超过历史耗时')
        # Whole 5s buckets below a minute, then increasingly coarse estimates.
        step = 5 if remaining < 60 else 15 if remaining < 300 else 60
        eta = math.ceil(remaining / step) * step
        fraction = min(0.99, elapsed / (elapsed + remaining))
        self.time_fraction = max(self.time_fraction or 0, fraction)
        return dict(result, eta_seconds=eta, time_fraction=self.time_fraction, eta_basis=basis)

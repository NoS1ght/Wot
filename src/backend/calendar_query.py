"""日期按北京时间的日历边界查询，保留原句中的精度和不确定性。"""
import re
from datetime import date, timedelta

KINDS = {'deadline','submission','exam','reminder','event','unknown'}
CERTAINTIES = {'confirmed','tentative','unknown'}

def calendar_window(text, today):
    today = date.fromisoformat(today)
    if re.search(r'最近一周|未来(?:一周|[7七]天)|接下来(?:一周|[7七]天)',text):
        first = today
    elif re.search(r'本周|这周|这个星期|下周',text):
        first = today - timedelta(days=today.weekday())
        if '下周' in text:
            first += timedelta(days=7)
    else:
        return None
    return first.isoformat(),(first+timedelta(days=6)).isoformat()

def requested_kind(text):
    if re.search(r'截止|到期',text):
        return 'deadline'
    if '考试' in text:
        return 'exam'
    return None

def calendar_question(text):
    return bool(re.search(r'什么|哪些|有啥|有什么|有没有|哪几|查看|列出|盘点',text))

def legacy_time(text):
    if re.search(r'提交|交作业',text):
        kind='submission'
    elif '截止' in text:
        kind='deadline'
    elif '考试' in text:
        kind='exam'
    elif re.search(r'提醒时间|提醒我',text):
        kind='reminder'
    else:
        kind='event'
    if re.search(r'暂定|预计截止',text):
        certainty='tentative'
    elif re.search(r'截止(?:时间|日期)?待确认|没有已知截止|时间未定',text):
        certainty='unknown'
    else:
        certainty='confirmed'
    return kind,certainty


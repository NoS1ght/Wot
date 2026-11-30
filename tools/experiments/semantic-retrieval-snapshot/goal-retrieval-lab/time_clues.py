"""Derive soft search-time clues from explicit calendar anchors. These are never hard filters on event time."""
import re,json,calendar
from pathlib import Path
from datetime import date,timedelta
from dateutil import parser
import numpy as np
L=Path(__file__).resolve().parent;R=Path('D:/LoCoMo-v3/runs/qwen-round2-unseen-p06l2y1l')
def anchor(q):
    word='(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
    pat=rf'\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+{word},?\s+20\d{{2}}|{word}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+20\d{{2}}|{word},?\s+20\d{{2}}|20\d{{2}}-\d{{2}}-\d{{2}})\b'
    arr=list(re.finditer(pat,q,re.I))
    if len(arr)!=1:return None
    m=arr[0];value=m.group();day=parser.parse(value,default=parser.parse('2000-01-01')).date()
    monthonly=bool(re.fullmatch(rf'{word},?\s+20\d{{2}}',value,re.I))
    hi=date(day.year,day.month,calendar.monthrange(day.year,day.month)[1]) if monthonly else day
    return day,hi
def rd(p):return json.loads(p.read_text(encoding='utf8'))
def same_date(day,lo,hi):
    return min(abs((day-lo).days),abs((day-hi).days)) if day<lo or day>hi else 0
out={}
for path in (L/'question-perspectives-50/perspectives.json',R/'perspectives/perspectives.json'):
 for k,q in rd(path)['cases'].items():
    limits=anchor(q['question'])
    if not limits:continue
    docs=rd(L/'qwen-index'/(k.split('/')[0]+'.docs.json'));lo,hi=limits
    out[k]=dict(lo=str(lo),hi=str(hi),scores={d['id']:float(np.exp(-same_date(date.fromisoformat(d['date'][:10]),lo,hi)/14.)) for d in docs})
print('explicit dates',len(out))
(L/'typed-evidence'/'query-time-clues.json').write_text(json.dumps(out),encoding='utf8')


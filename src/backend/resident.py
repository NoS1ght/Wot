"""Explicit conversational identities, bound to the current revision and a permitted source span."""
import json
import re


SLOTS = {('assistant','name'),('user','name'),('user','address_as')}
QUALIFIERS = ('time','condition','scope')
TABLE = """CREATE TABLE IF NOT EXISTS resident_identities(
    subject TEXT NOT NULL, relation TEXT NOT NULL, message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    revision_id INTEGER REFERENCES memories(id) ON DELETE SET NULL, source_id INTEGER REFERENCES source_links(id) ON DELETE SET NULL,
    basis_start INTEGER, basis_end INTEGER, value_start INTEGER, value_end INTEGER, priority INTEGER NOT NULL,
    PRIMARY KEY(subject,relation))"""
EXAMPLE = re.compile(
    r'假如|假设|如果|举例|例句|例如|比如|角色扮演|扮演|剧本|台词|翻译|转述|转告|引用|模拟|'
    r'二选一|还没决定|未决定|不确定|'
    r'临时|暂时|暂且|这次|这轮|本轮|今天(?!起|开始)|今晚|仅在|只在|本次|这(?:个会话|段对话|场游戏|一?局)|'
    r'(?:说(?:过)?|问(?:道)?|写道)\s*[:：，,“「\n]|'
    r'\b(?:suppose|pretend|imagine|example|roleplay|temporarily|today|tonight|quoted|quoting|'
    r'said|if|for now|this (?:chat|session|time|game))\b', re.I)
QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|"[^"]*"|`[^`]*`',re.S)
INTRO = r'(?:(?:请记住|记住|记一下|记好)[，,：:\s]*)?(?:(?:以后|今后|从今以后|从现在起|从现在开始|从今天起|从今天开始)[，,\s]*)?'
NAME = r'(?P<name>.+?)'
RULES = [
    ('assistant','name',0,r'(?:你的(?:名字|名称|昵称)(?:是|叫|改为|改成)|(?:我(?:要|想|决定)?给你)(?:取名|起名|命名)(?:为|叫)?|你(?:以后|今后)?(?:就)?(?:改名(?:为|叫)|叫作|叫做|叫))\s*'+NAME),
    ('assistant','name',0,r'(?:请你|你(?:以后|今后)?)(?:用|以)\s*'+NAME+r'\s*自称'),
    ('user','address_as',0,r'(?:(?:请你?|麻烦你|希望你|我希望你|你(?:以后|就|可以)?)\s*)?(?:叫我|喊我|称呼我(?:为)?|称我为)\s*'+NAME),
    ('user','address_as',0,r'(?:请你?|你(?:以后|今后)?)?(?:以|用)\s*'+NAME+r'(?:的身份)?称呼我'),
    ('user','name',1,r'(?:我的(?:姓名|名字|本名)(?:是|叫|改为|改成)|我(?:的本名是|叫))\s*'+NAME),
    ('assistant','name',0,r'(?:your name is|i (?:will call|name) you)\s+'+NAME),
    ('user','name',1,r'my name is\s+'+NAME),
    ('user','address_as',0,r'(?:(?:please|from now on)[,\s]+)?(?:call me|address me as)\s+'+NAME),
]
RULES = [(s,r,p,re.compile(INTRO+pat,re.I)) for s,r,p,pat in RULES]
WRAPPERS = {'“':'”','「':'」','『':'』','‘':'’','"':'"',"'":"'",'`':'`'}
NOT_NAME = re.compile(r'什么|怎么|而是|不是|或者|或是|的话|不要|过来|帮我|给我|去找|外卖|'
                      r'[吗呢]|(?:一下|来|过来|帮忙)$|\b(?:what|who|or|someone|maybe|not)\b',re.I)
NAME_RELATIONS = {'name','preferred_name','nickname','address_as','called','称呼','名字','姓名','名称','昵称','自称','命名','助手名字','助手名称'}
ROLES = {'assistant':{'assistant','ai assistant','助手','你','助理','ai助手','对话助手'},
         'user':{'user','用户','我','本人','用户本人'}}
ADDRESS_RELATIONS = {'address_as','preferred_name','nickname','称呼','昵称'}
ROLE_TERMS = {'assistant':r'你|您|助手|助理|\b(?:you|your|assistant)\b',
              'user':r'我|本人|咱|\b(?:i|my|mine|me|myself)\b'}
INDIRECT = re.compile(r'朋友|同事|同学|别人|室友|家人|孩子|宠物|猫咪|小猫|小狗|[我你]的(?:猫|狗|项目|作品|团队)|'
                      r'他说|她说|他们|她们|听说|转告|留言|'
                      r'\b(?:friend|colleague|roommate|they|them|he|she|partner|pet|cat|dog|daughter|son)\b|'
                      r'\b(?:my|your|our) (?:project|team|book|album)\b',re.I)
UNRESOLVED = re.compile(r'[?？]|要不要|不是|不要|不能|别叫|不想|并非|不再|也许|可能|[或]|'
                        r'\b(?:not|never|either|or|might|maybe)\b',re.I)


def _assignments(raw, quote):
    if not quote or EXAMPLE.search(raw):
        return
    quoted=[m.span() for m in QUOTED.finditer(raw)]
    base=raw.find(quote)
    if base<0 or raw.find(quote,base+1)>=0:
        return
    for clause in re.finditer(r'[^。！？!?；;，,\n]+(?:[。！？!?；;，,]+|$)',raw):
        whole=clause.group().strip()
        if whole.endswith(('?','？')):
            continue
        sentence=whole.rstrip('。.!！；;，,').strip()
        start=raw.index(sentence,clause.start(),clause.end()) if sentence else -1
        if start<base or start+len(sentence)>base+len(quote) or any(a<=start<b for a,b in quoted):
            continue
        lead=re.split(r'[。！？!?；;\n]',raw[:start])[-1]
        if INDIRECT.search(lead) or UNRESOLVED.search(sentence):
            continue
        for subject,relation,priority,rule in RULES:
            matched=rule.fullmatch(sentence)
            if not matched:continue
            name=matched['name'].strip()
            if name[:1] in WRAPPERS and name[-1:]==WRAPPERS[name[0]]:
                name=name[1:-1].strip()
            else:
                name=re.sub(r'(?:就好(?:了)?|就行(?:了)?|吧)$','',name).strip()
            if (not name or len(name)>80 or not re.fullmatch(r"[\w·.’'\-]+(?: [\w·.’'\-]+){0,5}", name)
                    or NOT_NAME.search(name) or name in {'他','她','它','我','你','谁','别人'}):
                break
            pos=sentence.find(name,matched.start('name'))
            yield dict(subject=subject,relation=relation,object=name,quote=sentence,
                       begin=start-base,end=start-base+len(sentence),value_start=start-base+pos,
                       value_end=start-base+pos+len(name),priority=priority,weak=bool(re.fullmatch(r'[我你]叫.+',sentence)))
            break


def nomination(value):
    if not isinstance(value,dict) or set(value)!={'subject','relation','object','quote'}:
        return None
    if not all(isinstance(v,str) and v.strip() for v in value.values()):
        return None
    return value if (value['subject'],value['relation']) in SLOTS else None


def _grounded(row, found, facts, proposed):
    obj=found['object']
    identities=[f for f in facts if str(f.get('relation','')).strip().casefold() in NAME_RELATIONS]
    if identities:
        relevant=[f for f in identities if str(f.get('subject','')).strip().casefold() in ROLES[found['subject']]
                  and f.get('object')==obj]
        return bool(relevant) and all(not any(f.get(k) for k in QUALIFIERS) and not f.get('negated')
                                      and f.get('certainty') in (None,'confirmed') for f in relevant)
    if any(f.get('negated') or any(f.get(k) for k in QUALIFIERS) or f.get('certainty') not in (None,'confirmed') for f in facts):
        return False
    exact_marker=proposed and all(proposed[k]==found[k] for k in ('subject','relation','object')) and found['quote'] in proposed['quote']
    summary=row['text']
    hint=(not found['weak'] and found['quote'] in summary) or re.search(
        r'起名|取名|名字|命名|称呼|姓名|昵称|自称|名为|\b(?:name|called|addressed)\b',summary,re.I)
    return bool(exact_marker or (obj in summary and hint))


def _nominated(row, marker, facts):
    """The manager can nominate paraphrases; require a corroborating core fact grounded in this clause."""
    if not marker or EXAMPLE.search(row['raw']):
        return None
    basis,obj=marker['quote'],marker['object']
    quote,raw=row['quote'],row['raw']
    begin=quote.find(basis)
    pos=basis.find(obj)
    raw_begin=raw.find(basis)
    if (begin<0 or pos<0 or raw_begin<0 or raw.find(basis,raw_begin+1)>=0 or basis.find(obj,pos+1)>=0
            or not obj.strip() or len(obj)>80 or UNRESOLVED.search(basis) or NOT_NAME.search(obj)):
        return None
    if any(a<=raw_begin<b for a,b in (m.span() for m in QUOTED.finditer(raw))):
        return None
    around=basis[:pos]+' '+basis[pos+len(obj):]
    lead=re.split(r'[。！？!?；;\n]',raw[:raw_begin])[-1]
    if (INDIRECT.search(around) or INDIRECT.search(lead)
            or not re.search(ROLE_TERMS[marker['subject']],around,re.I)):
        return None
    matches=[]
    for f in facts:
        role=str(f.get('subject','')).casefold().strip()
        rel=str(f.get('relation','')).casefold().strip()
        witness=f.get('quote')
        if rel not in NAME_RELATIONS or not isinstance(witness,str) or not witness or witness not in basis:
            continue
        if role not in ROLES[marker['subject']] or f.get('object')!=obj:
            return None
        if marker['subject']=='user' and ((rel in ADDRESS_RELATIONS)!=(marker['relation']=='address_as')):
            continue
        if f.get('negated') or any(f.get(k) for k in QUALIFIERS) or f.get('certainty') not in (None,'confirmed'):
            return None
        matches.append(f)
    if not matches:
        return None
    return dict(**marker,begin=begin,end=begin+len(basis),value_start=begin+pos,value_end=begin+pos+len(obj),
                priority=int(marker['subject']=='user' and marker['relation']=='name'))


def _mark(db,row,found):
    key=(found['subject'],found['relation'])
    old=db.execute("""SELECT h.message_id,h.revision_id,s.quote,h.value_start,h.value_end
        FROM resident_identities h LEFT JOIN source_ranges s ON s.source_id=h.source_id
        WHERE h.subject=? AND h.relation=?""",key).fetchone()
    msg=row['message_id']
    if old and old['message_id']>msg:
        return
    values=(row['revision_id'],row['source_id'],found['begin'],found['end'],found['value_start'],found['value_end'])
    if old and old['message_id']==msg:
        if old['quote'] is not None and old['quote'][old['value_start']:old['value_end']]==found['object']:
            return
        values=(None,)*6  # An ambiguous assignment in one message has no current value.
    db.execute('INSERT OR REPLACE INTO resident_identities VALUES(?,?,?,?,?,?,?,?,?,?)',(*key,msg,*values,found['priority']))


def register(db, revision, message, quote, *, proposed=None, raw=None, submitted=None):
    row=db.execute("""SELECT m.id AS revision_id,m.text,s.source_id,s.message_id,s.quote,
        CASE WHEN x.usable OR ? THEN x.text END AS raw
        FROM memories m JOIN source_ranges s ON s.memory_id=m.id JOIN messages x ON x.id=s.message_id
        WHERE m.id=? AND m.kind='semantic' AND m.state='fact' AND m.active AND x.role='user'
        AND s.message_id=? AND s.quote=? AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))""",
        (raw is not None,revision,message,quote)).fetchone()
    if row and row['raw'] is not None:
        _consider(db,row,nomination(proposed),submitted)


def _consider(db,row,proposed=None,submitted=None):
    # Inspect surrounding text only to reject reported or scoped speech. Only an approved source span may be cited.
    findings=list(_assignments(row['raw'],row['quote']))
    if not findings and not proposed and not ('legacy_identity' in row.keys() and row['legacy_identity']):return
    facts=[dict(subject=s,relation=r,object=o,quote=q,message_id=msg,**json.loads(limits)) for s,r,o,q,msg,limits in db.execute(
        """SELECT f.subject,f.relation,f.object,q.quote,q.message_id,f.qualifiers FROM fact_entries f
           JOIN quoted_ranges q ON q.id=f.ref_id WHERE f.revision_id=? AND f.origin='core'""",(row['revision_id'],))]
    supplied=[f for f in (submitted or []) if isinstance(f,dict)]
    unverified={f['object'] for f in supplied if isinstance(f.get('object'),str) and f.get('verified',True) is not True}
    for found in findings:
        if found['object'] not in unverified and _grounded(row,found,facts,proposed):
            _mark(db,row,found)
    local=[f for f in facts if f['message_id']==row['message_id']]
    if supplied and proposed:
        from .representations import fact_key
        stored_keys={fact_key(f) for f in facts}
        # A DEDUP keeps the canonical fact once. Its current grounded restatement can
        # still establish a new nomination at the newly attached source.
        local.extend(f for f in supplied if f.get('verified',True) is True and fact_key(f) in stored_keys
                     and isinstance(f.get('quote'),str) and f['quote'] and f['quote'] in row['quote'])
    markers=[proposed] if proposed else []
    if 'legacy_identity' in row.keys() and row['legacy_identity']:
        for f in local:
            rel=f['relation'].casefold().strip()
            if rel not in NAME_RELATIONS:continue
            for role,aliases in ROLES.items():
                if f['subject'].strip().casefold() in aliases:
                    markers.append(dict(subject=role,
                        relation='address_as' if role=='user' and rel in ADDRESS_RELATIONS else 'name',
                        object=f['object'],quote=f['quote']))
    for marker in markers:
        extra=_nominated(row,marker,local)
        if extra and extra['object'] not in unverified and not any((f['subject'],f['relation'])==(extra['subject'],extra['relation'])
                             and f['object']!=extra['object'] for f in findings):
            _mark(db,row,extra)


def install(db):
    if db.execute("SELECT 1 FROM meta WHERE key='resident_backfill_v1'").fetchone():
        return
    with db:
        db.execute('BEGIN IMMEDIATE')
        db.execute(TABLE)
        if db.execute("SELECT 1 FROM meta WHERE key='resident_backfill_v1'").fetchone():return
        rels=sorted(NAME_RELATIONS)
        args=','.join('?' for _ in rels)
        for row in db.execute(f"""SELECT m.id AS revision_id,m.text,s.source_id,s.message_id,s.quote,x.text AS raw,
            EXISTS(SELECT 1 FROM fact_entries f WHERE f.revision_id=m.id AND f.origin='core'
              AND lower(trim(f.relation)) IN ({args})) AS legacy_identity FROM memories m
            JOIN source_ranges s ON s.memory_id=m.id JOIN messages x ON x.id=s.message_id
            WHERE m.active AND m.kind='semantic' AND m.state='fact' AND x.usable AND x.role='user'
            AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now')) ORDER BY s.message_id,s.source_id""",rels):
            _consider(db,row)
        db.execute("INSERT INTO meta VALUES('resident_backfill_v1',1)")


def assistant_name(db):
    row=db.execute("""SELECT s.quote,h.value_start,h.value_end FROM resident_identities h
        JOIN memories m ON m.id=h.revision_id AND m.active
        JOIN source_ranges s ON s.source_id=h.source_id AND s.message_id=h.message_id AND s.memory_id=m.id
        WHERE h.subject='assistant' AND h.relation='name'
        AND (m.expires_at IS NULL OR julianday(m.expires_at)>julianday('now'))""").fetchone()
    return row[0][row[1]:row[2]] if row else ''


def context(db, settings, exclude_ids):
    from .evidence import request_tokenizer
    try:
        budget=max(0,int(settings.get('MEMORY_RESIDENT_TOKENS',256)))
    except (TypeError,ValueError):
        budget=256
    tokenizer=request_tokenizer(settings.get('ANSWER_MODEL',''),settings.get('ANSWER_TOKENIZER_PATH'))
    def cost(items):
        wire=json.dumps(items,ensure_ascii=False,separators=(',',':'))
        return len(tokenizer.encode(wire,add_special_tokens=False).ids) if tokenizer else len(wire.encode('utf-8'))
    excluded=set(exclude_ids or ())
    rows=db.execute("""SELECT h.*,s.quote,v.memory_id,v.version FROM resident_identities h
        JOIN memories m ON m.id=h.revision_id AND m.active
        JOIN readable_revisions allow ON allow.id=m.id JOIN memory_versions v ON v.revision_id=m.id
        JOIN source_ranges s ON s.source_id=h.source_id AND s.memory_id=m.id AND s.message_id=h.message_id
        ORDER BY h.priority,h.message_id DESC,h.subject,h.relation""")
    items=[];tokens=omitted=0
    for row in rows:
        if row['revision_id'] in excluded:continue
        quote=row['quote']
        item=dict(version_id=row['revision_id'],memory_id=row['memory_id'],label=f"M{row['memory_id']}",
                  subject=row['subject'],relation=row['relation'],object=quote[row['value_start']:row['value_end']],
                  source={'message_id':row['message_id'],'quote':quote[row['basis_start']:row['basis_end']]})
        size=cost([*items,item])
        if size<=budget:
            items.append(item);tokens=size
        else:
            omitted+=1
    return dict(items=items,tokens=tokens,budget=budget,budget_omitted=omitted,
                token_counter='local_tokenizer' if tokenizer else 'utf8_upper_bound')

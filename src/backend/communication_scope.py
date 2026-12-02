"""Source checks for promoting a conversational instruction to a lasting preference."""
import re


ONE_TURN = re.compile(
    r'(?:仅限?|只限?|只要|就|限于)(?:这一次|这次|本次|这回|这条回复|这条回答|这轮|本轮)'
    r'|(?:这一次|这次|本次|这回|这条回复|这条回答|这轮|本轮)(?:先|请|就|要|把|用|说|写|回答|回复|给我|简单|简短|详细|[，,：:\s]|$)'
    r'|(?:仅限|只限|仅在|只在)(?:当前|这|本)(?:一?次|条|轮|段|个会话)'
    r'|\b(?:just this once|this time only|for (?:this|the current) (?:answer|reply|turn)|just for now)\b', re.I)
USAGE = re.compile(
    r'(?:以后|今后|每当|每次|平时|一般|通常|习惯|从现在起|约定|暗号|代称|简称|惯用|固定说法)'
    r'|当我(?:说|提|用)|我(?:用|把).+(?:代指|指代|称为|叫作)'
    r'|\b(?:when(?:ever)? I|from now on|usually|shorthand|by convention)\b', re.I)
DEFINITION = re.compile(
    r'意思是|表示|代表|代指|指代|指的是|通常指|一般指|就是|就指|是指|理解为|称为|叫作|简称|代称|'
    r'\b(?:mean[s]?|refer(?:s)? to|stand[s]? for|shorthand for|call)\b', re.I)
DENIED = re.compile(
    r'(?:没有|没|并无|无|不含|不带|不暗含)(?:什么|任何|额外的?|特殊的?|特别的?|别的|其他|固定的?|隐含的?)*(?:意思|含义|意义)'
    r'|(?:不代表|不是指|不是说|并非指|不要理解为)|\b(?:does not mean|don.t mean|no special meaning)\b', re.I)


def local_clause(quote, source, *, breaks=r'[。！？!?；;\n]'):
    """Keep scope markers next to an excerpt even if a model omits them from its quote."""
    start=source.find(quote) if quote else -1
    if start<0:
        return ''
    prefix=re.split(breaks,source[:start])[-1]
    suffix=re.split(breaks,source[start+len(quote):])[0]
    return prefix+quote+suffix


def confirmed_interpretation(fact, source):
    if fact.get('relation')!='interpretation':
        return True
    quote=fact.get('quote','')
    value=fact.get('object','')
    if not isinstance(quote,str) or not isinstance(value,str) or not value.strip():
        return False
    clause=local_clause(quote,source)
    if (not clause or DENIED.search(clause) or not USAGE.search(quote) or ONE_TURN.search(clause)
            or re.search(r'(?:他|她|对方|同事|朋友)(?:们)?(?:通常|平常|经常|一般)?(?:会)?(?:说|指|讲|用)|\b(?:she|he|they) (?:usually )?(?:says?|means?)\b',clause,re.I)):
        return False
    # A model's paraphrase needs two separate literal anchors. Literal definitions in
    # existing records can be checked directly without altering their stored schema.
    if DEFINITION.search(quote) and value in quote:
        return True
    wording,meaning=(fact.get(k) for k in ('expression_quote','meaning_quote'))
    if not (wording and meaning):
        spans=fact.get('usage_spans',[])
        if isinstance(spans,list) and len(spans)==2 and all(isinstance(p,list) and len(p)==2 and
                all(type(i) is int for i in p) and 0<=p[0]<p[1]<=len(quote) for p in spans):
            wording,meaning=(quote[a:b] for a,b in spans)
    return all(isinstance(s,str) and s.strip() and s in quote and s in value for s in (wording,meaning)) and wording!=meaning


def turn_only_reason(op, source):
    quote=op.get('quote')
    if op.get('action') not in ('ADD','UPDATE') or not isinstance(quote,str) or not quote or quote not in source:
        return None
    if op.get('style') or str(op.get('slot','')).startswith('style.'):
        scoped=local_clause(quote,source,breaks=r'[，,。！？!?；;\n]')
        if ONE_TURN.search(scoped) or re.search(r'(?:仅限|只限)(?:本次|这次|本轮)$',local_clause(quote,source)):
            return 'temporary_style'
    facts=op.get('facts')
    if isinstance(facts,list) and facts and all(isinstance(f,dict) and f.get('relation')=='interpretation'
            and isinstance(f.get('quote'),str) and f['quote'] and f['quote'] in quote
            and not confirmed_interpretation(f,source) for f in facts):
        return 'unconfirmed_interpretation'
    return None

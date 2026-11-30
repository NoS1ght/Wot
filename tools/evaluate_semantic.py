"""Evaluate the IDs actually in each answer request, using a common ID namespace.

python -m v3.tools.evaluate_semantic --reference ref.json --run wire.json [--judgments blind.json]
Each file contains {"cases": {"question key": {...}}}. Reference rows carry
gold_ids (null/[] = unannotated unless no_evidence is explicitly true); run
rows carry sent_ids ([] = empty wire). Known negatives are reported separately.
Optional blind rows contain relevant_ids / irrelevant_ids; absence means unjudged.
A reference may declare eligible_ids. Independent recall is reported only when
every eligible ID has an independent judgment and at least one is relevant.
Direct lookup uses reference-side exact_request {entity, field, qualifiers?}
or exact_requests for multiple unique fields of the same entity and scope,
independent source_facts and a unique grounded value. The cohort is frozen
from this reference alone. An exact hit also needs a matching run-side proof
for a sent ID; misses and invalid attribution stay in the exact cohort.
Each fact/hit carries id, entity, field, value, source_id and optional qualifiers.
Reference facts also carry an exact quote contained in reference.sources[source_id].
Final P is per question, final R is averaged over labeled questions. Read precision
from gold as annotation precision, independently from the blind precision interval.
"""
import argparse
import json
from pathlib import Path
from statistics import mean


def _cases(data, name):
    if not isinstance(data, dict) or not isinstance(data.get('cases'), dict):
        raise ValueError(f'{name} requires a cases object')
    rows = data['cases']
    if any(not isinstance(row, dict) for row in rows.values()):
        raise ValueError(f'{name} case rows must be objects')
    return rows


def _id(value):
    if type(value) is int or isinstance(value, str) and value.strip():
        return str(value)
    raise ValueError(f'Invalid evidence ID: {value!r}')


def _ids(values, name, *, allow_duplicates=False):
    if not isinstance(values, list):
        raise ValueError(f'{name} requires an array of evidence IDs')
    ids = [_id(value) for value in values]
    if not allow_duplicates and len(ids) != len(set(ids)):
        raise ValueError(f'{name} has duplicate evidence IDs')
    return set(ids)


def _fact_key(fact):
    if not isinstance(fact, dict):
        return None
    if not all(isinstance(fact.get(k), str) and fact[k].strip() for k in ('entity', 'field')):
        return None
    value = fact.get('value')
    if value is None or isinstance(value, (list, dict)):
        return None
    if isinstance(value, str) and value.strip().casefold() in {
            '', '?', 'unknown', 'unspecified', 'tbd', 'unclear', '未知', '不详', '未定', '待确认'}:
        return None
    for identifier in ('id', 'source_id'):
        v = fact.get(identifier)
        if type(v) is not int and not (isinstance(v, str) and v.strip()):
            return None
    if not isinstance(fact.get('qualifiers', {}), dict):
        return None
    return (_id(fact['id']), _id(fact['source_id']), fact['entity'], fact['field'],
            json.dumps(value, ensure_ascii=False), json.dumps(fact.get('qualifiers', {}), sort_keys=True))


def _field_reference(reference, request):
    if reference.get('no_evidence') or not isinstance(request, dict):
        return set()
    if set(request) - {'entity', 'field', 'qualifiers'}:
        return set()
    if not all(isinstance(request.get(k), str) and request[k].strip() for k in ('entity', 'field')):
        return set()
    scope = request.get('qualifiers', {})
    sources = reference.get('sources', {})
    if not isinstance(scope, dict) or not isinstance(sources, dict):
        return set()
    matching = set()
    for fact in reference.get('source_facts', []):
        if (not isinstance(fact, dict) or fact.get('entity') != request['entity']
                or fact.get('field') != request['field'] or fact.get('qualifiers', {}) != scope):
            continue
        key = _fact_key(fact)
        # An unresolved alternative for this very field prevents a unique direct lookup.
        if key is None or fact.get('ambiguous') or fact.get('needs_inference'):
            return set()
        raw, quote = sources.get(key[1]), fact.get('quote')
        if not isinstance(raw, str) or not isinstance(quote, str) or not quote.strip() or quote not in raw:
            return set()
        matching.add(key)
    return matching if len({key[4] for key in matching}) == 1 else set()


def _exact_reference(reference):
    """Freeze a direct lookup's entire set of required fields, before reading any run."""
    requests = reference.get('exact_requests')
    if requests is None:
        requests = [reference.get('exact_request')]
    elif 'exact_request' in reference:
        return {}
    if not isinstance(requests, list) or not requests:
        return {}
    expected = {}
    for request in requests:
        facts = _field_reference(reference, request)
        if not facts:
            return {}
        entity, field, scope = request['entity'], request['field'], request.get('qualifiers', {})
        if field in expected or entity != requests[0]['entity'] or scope != requests[0].get('qualifiers', {}):
            return {}
        expected[field] = facts
    return expected


def _exact_outcome(expected, run, sent):
    if not expected:
        return None, [], {}
    fields = {}
    proofs = []
    claimed = [(_fact_key(hit), hit) for hit in run.get('exact_hits', [])]
    for field, facts in expected.items():
        if not any(key[0] in sent for key in facts):
            fields[field] = 'exact_miss'
            continue
        field_proofs = [hit for key, hit in claimed if key in facts and key[0] in sent]
        proofs.extend(field_proofs)
        fields[field] = 'exact_hit' if field_proofs else 'provenance_mismatch'
    for status in ('exact_miss', 'provenance_mismatch'):
        if status in fields.values():
            return status, proofs, fields
    return 'exact_hit', proofs, fields


def _precision_gate(low, high):
    if low is None:
        return 'unscored'
    if low >= .4:
        return 'pass'
    return 'fail' if high < .4 else 'unknown'


def _measure(key, reference, run, judgments, expected):
    if 'gold_ids' not in reference:
        raise ValueError(f'{key}: missing gold_ids; declare null/[] when unannotated')
    if 'sent_ids' not in run:
        raise ValueError(f'{key}: missing actual sent_ids')
    sent = _ids(run['sent_ids'], f'{key}.sent_ids')
    raw_gold = reference['gold_ids'] if reference['gold_ids'] is not None else []
    gold = _ids(raw_gold, f'{key}.gold_ids', allow_duplicates=True)
    relevant = _ids(judgments.get('relevant_ids', []), f'{key}.relevant_ids')
    irrelevant = _ids(judgments.get('irrelevant_ids', []), f'{key}.irrelevant_ids')
    if relevant & irrelevant:
        raise ValueError(f'{key}: conflicting independent judgments')
    no_evidence = reference.get('no_evidence', False)
    if type(no_evidence) is not bool or no_evidence and (gold or relevant):
        raise ValueError(f'{key}: no_evidence conflicts with gold or independent relevant labels')
    eligible = None
    if 'eligible_ids' in reference:
        eligible = _ids(reference['eligible_ids'], f'{key}.eligible_ids')
        if not (sent | relevant | irrelevant) <= eligible:
            raise ValueError(f'{key}: sent or judged ID outside the declared eligible universe')
    full_audit = eligible is not None and eligible == (relevant | irrelevant)
    independent_recall = len(sent & relevant) / len(relevant) if full_audit and relevant else None
    hits = sent & gold
    precision = len(hits) / max(1, len(sent)) if gold else None
    recall = len(hits) / len(gold) if gold else None
    judged_hits, judged_misses = len(sent & relevant), len(sent & irrelevant)
    unknown = len(sent) - judged_hits - judged_misses
    # The empty answer gets no precision credit on a labeled, answerable question.
    low = judged_hits / len(sent) if sent else (0. if gold else None)
    high = (judged_hits + unknown) / len(sent) if sent else low
    exact_status, proofs, field_statuses = _exact_outcome(expected, run, sent)
    return dict(key=key, question=reference.get('question'), no_evidence=no_evidence, route='exact' if expected else 'semantic',
                exact_status=exact_status, exact_proofs=proofs, exact_fields=field_statuses,
                exact_requested=bool(reference.get('exact_request') or reference.get('exact_requests')),
                sent_count=len(sent), gold_count=len(gold), duplicate_gold_ids=len(raw_gold)-len(gold),
                hit_count=len(hits), missed_gold_ids=sorted(gold-sent), labeled_precision=precision,
                gold_recall=recall, labeled_precision_gate=_precision_gate(precision, precision),
                eligible_count=len(eligible) if eligible is not None else None,
                full_universe_judged=full_audit, independent_recall=independent_recall,
                independent_relevant_total=len(relevant) if full_audit else None,
                missed_independent_ids=sorted(relevant-sent) if full_audit else None,
                judged_relevant=judged_hits, judged_irrelevant=judged_misses, unjudged=unknown,
                reviewed_precision=(judged_hits / (judged_hits + judged_misses)
                                    if judged_hits + judged_misses else None),
                independent_precision_bounds=[low, high],
                independent_precision_gate=_precision_gate(low, high),
                label_disagreements=sorted(gold & irrelevant))


def _aggregate(rows):
    labeled = [r for r in rows if r['gold_count']]
    n_gold = sum(r['gold_count'] for r in labeled)
    hits = sum(r['hit_count'] for r in labeled)
    n_selected = sum(r['sent_count'] for r in labeled)
    counts = [r['sent_count'] for r in rows]
    relevant = sum(r['judged_relevant'] for r in rows)
    judged = relevant + sum(r['judged_irrelevant'] for r in rows)
    total = sum(counts)
    independently_recalled = [r for r in rows if r['independent_recall'] is not None]
    return dict(questions=len(rows), labeled_questions=len(labeled), gold_count=n_gold,
                hits=hits, sent_count=sum(counts), mean_sent=mean(counts) if counts else None,
                macro_gold_recall=mean(r['gold_recall'] for r in labeled) if labeled else None,
                micro_gold_recall=hits/n_gold if n_gold else None,
                micro_labeled_precision=hits/max(1, n_selected) if labeled else None,
                macro_labeled_precision=mean(r['labeled_precision'] for r in labeled) if labeled else None,
                full_universe_judged_questions=sum(r['full_universe_judged'] for r in rows),
                independent_recall_questions=len(independently_recalled),
                macro_independent_recall=(mean(r['independent_recall'] for r in independently_recalled)
                                          if independently_recalled else None),
                judged_selected=judged, unjudged_selected=total-judged,
                micro_independent_precision_on_judged=(relevant/judged if judged else None),
                micro_independent_precision_bounds=([relevant/total, (relevant+total-judged)/total]
                                                    if total else [None, None]),
                empty_sent=[r['key'] for r in rows if not r['sent_count']],
                no_gold=[r['key'] for r in rows if not r['gold_count'] and not r['no_evidence']],
                known_no_evidence=[r['key'] for r in rows if r['no_evidence']],
                known_no_evidence_with_results=[r['key'] for r in rows if r['no_evidence'] and r['sent_count']])


def _gate(rows, counts, field):
    targets = [r for r in rows if not r['no_evidence']]
    failed = [r['key'] for r in targets if r[field] == 'fail']
    unknown = [r['key'] for r in targets if r[field] in ('unknown', 'unscored')]
    # Bounds can prove a threshold even on a partial sample, but they do not
    # constitute a complete per-question independent precision audit.
    incomplete = ([r['key'] for r in targets if not r['gold_count'] or r['unjudged']]
                  if field == 'independent_precision_gate' else [])
    precision_status = 'fail' if failed else ('inconclusive' if unknown or incomplete or not targets else 'pass')
    macro, size = counts['macro_gold_recall'], counts['mean_sent']
    negative_failures = counts['known_no_evidence_with_results']
    if failed or negative_failures or macro is not None and macro < .95 or size is not None and size > 50:
        status = 'fail'
    elif macro is None or size is None or precision_status != 'pass':
        status = 'inconclusive'
    else:
        status = 'pass'
    return dict(status=status, precision_status=precision_status, failed_precision=failed, unknown_precision=unknown,
                incomplete_independent_audit=incomplete, known_negative_failures=negative_failures,
                macro_recall_at_least_95pct=(macro >= .95 if macro is not None else None),
                average_at_most_50=(size <= 50 if size is not None else None))


def evaluate(reference, run, judgments=None):
    refs = _cases(reference, 'reference')
    exact_reference = {key: _exact_reference(ref) for key, ref in refs.items()}
    runs = _cases(run, 'run')
    if not refs or refs.keys() != runs.keys():
        raise ValueError(f'Question sets differ or empty; missing={sorted(refs.keys()-runs.keys())}, '
                         f'extra={sorted(runs.keys()-refs.keys())}')
    labels = _cases(judgments, 'judgments') if judgments is not None else {}
    if labels.keys() - refs.keys():
        raise ValueError('Judgments contain unknown questions')
    rows = [_measure(k, ref, runs[k], labels.get(k, {}), exact_reference[k]) for k, ref in refs.items()]
    semantic = [r for r in rows if r['route'] == 'semantic']
    counts = _aggregate(semantic)
    exact_rows = [r for r in rows if r['route'] == 'exact']
    exact = _aggregate(exact_rows)
    for status in ('exact_hit', 'exact_miss', 'provenance_mismatch'):
        exact[status] = [r['key'] for r in exact_rows if r['exact_status'] == status]
    return dict(semantic=counts, exact=exact,
                all_questions=_aggregate(rows), annotation_gate=_gate(semantic, counts, 'labeled_precision_gate'),
                independent_gate=_gate(semantic, counts, 'independent_precision_gate'), cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'run', 'judgments', 'output'):
        parser.add_argument('--' + name, type=Path, required=name in ('reference', 'run'))
    args = parser.parse_args()
    def load(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    result = evaluate(load(args.reference), load(args.run), load(args.judgments) if args.judgments else None)
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(serialized + '\n', encoding='utf-8')
    else:
        print(serialized)


if __name__ == '__main__':
    main()


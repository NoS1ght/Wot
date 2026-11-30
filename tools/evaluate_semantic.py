"""Evaluate the IDs actually in each answer request, using a common ID namespace.

python -m v3.tools.evaluate_semantic --reference ref.json --run wire.json [--judgments blind.json]
Each file contains {"cases": {"question key": {...}}}. Reference rows carry
gold_ids (null/[] = unannotated unless no_evidence is explicitly true); run
rows carry sent_ids ([] = empty wire). Known negatives are reported separately.
Set execution_complete=false when a provider/budget prevented finishing the run.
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

Optional wire layers: answer_evidence and supporting_context must both be ID
arrays in exactly the sent_ids namespace (not packet objects). They partition
sent_ids without duplicates. Blind relevant_ids/irrelevant_ids judge usefulness
of the union; separate answer_relevant_ids/answer_irrelevant_ids judge whether
a source actually supports an answer or a necessary inference. An omitted ID
remains unjudged in that rubric. answer_available=false can declare a question
without a provable answer but with useful context. Older unlayered runs retain
all legacy scores and do not receive invented layer measurements.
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


def _layer_measure(key, reference, run, judgments, sent, gold, useful, not_useful, eligible):
    if 'fixed_sent_ids' in reference and sent != _ids(reference['fixed_sent_ids'], f'{key}.fixed_sent_ids'):
        raise ValueError(f'{key}: sent_ids changed from the frozen input union')
    flags = [name in run for name in ('answer_evidence', 'supporting_context')]
    if not any(flags):
        return None
    if not all(flags):
        raise ValueError(f'{key}: supply both answer_evidence and supporting_context')
    core = _ids(run['answer_evidence'], f'{key}.answer_evidence')
    support = _ids(run['supporting_context'], f'{key}.supporting_context')
    if core & support or core | support != sent:
        raise ValueError(f'{key}: layers must be disjoint and their union must equal actual sent_ids')
    proof = _ids(judgments.get('answer_relevant_ids', []), f'{key}.answer_relevant_ids')
    nonproof = _ids(judgments.get('answer_irrelevant_ids', []), f'{key}.answer_irrelevant_ids')
    if proof & nonproof or eligible is not None and not (proof | nonproof) <= eligible:
        raise ValueError(f'{key}: conflicting or out-of-universe answer-evidence judgments')
    available = reference.get('answer_available')
    if 'answer_available' in reference and type(available) is not bool:
        raise ValueError(f'{key}: answer_available must be a boolean')
    if reference.get('no_evidence'):
        if available is True or proof:
            raise ValueError(f'{key}: no_evidence conflicts with available answer evidence')
        available = False
    elif available is False and proof:
        raise ValueError(f'{key}: answer_available=false conflicts with positive proof labels')
    elif available is None and (gold or proof):
        available = True
    proven = core & proof
    unknown = core - proof - nonproof
    bounds = ([len(proven) / len(core), (len(proven) + len(unknown)) / len(core)]
              if core else [None, None])
    if available is False:
        core_status = 'spurious_core' if core else 'no_answer'
    elif not core and available is True:
        core_status = 'empty_core'
    elif core and not unknown and not proven:
        core_status = 'no_proven_core'
    elif available is None or unknown:
        core_status = 'unverified'
    else:
        core_status = 'reviewed'
    return dict(answer_available=available, answer_evidence=[_id(v) for v in run['answer_evidence']],
                supporting_context=[_id(v) for v in run['supporting_context']],
                strict_hits=sorted(proven), strict_misses=sorted(core & nonproof), unjudged_core=sorted(unknown),
                strict_precision_numerator=len(proven), strict_precision_denominator=len(core),
                strict_precision=(bounds[0] if core and not unknown else None), strict_precision_bounds=bounds,
                core_status=core_status, useful_context_count=len(support & useful),
                unjudged_context_count=len(support - useful - not_useful),
                strict_vs_usefulness_disagreements=sorted(proof & not_useful))


def _measure(key, reference, run, judgments, expected):
    if 'gold_ids' not in reference:
        raise ValueError(f'{key}: missing gold_ids; declare null/[] when unannotated')
    if 'sent_ids' not in run:
        raise ValueError(f'{key}: missing actual sent_ids')
    sent = _ids(run['sent_ids'], f'{key}.sent_ids')
    execution_complete = run.get('execution_complete', True)
    if type(execution_complete) is not bool:
        raise ValueError(f'{key}: execution_complete must be a boolean')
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
        if not (gold | sent | relevant | irrelevant) <= eligible:
            raise ValueError(f'{key}: sent or judged ID outside the declared eligible universe')
    full_audit = eligible is not None and eligible == (relevant | irrelevant)
    independent_recall = len(sent & relevant) / len(relevant) if full_audit and relevant else None
    hits = sent & gold
    precision = len(hits) / max(1, len(sent)) if gold else None
    recall = len(hits) / len(gold) if gold else None
    judged_hits, judged_misses = len(sent & relevant), len(sent & irrelevant)
    unknown = len(sent) - judged_hits - judged_misses
    # The empty answer gets no precision credit on a labeled, answerable question.
    low = judged_hits / len(sent) if sent else (0. if gold or relevant else None)
    high = (judged_hits + unknown) / len(sent) if sent else low
    exact_status, proofs, field_statuses = _exact_outcome(expected, run, sent)
    layers = _layer_measure(key, reference, run, judgments, sent, gold, relevant, irrelevant, eligible)
    if layers is not None:
        union_precision = low if not unknown else None
        layers.update(union_gold_recall=recall, union_gold_hits=len(hits), union_gold_total=len(gold),
                      union_usefulness_precision=union_precision,
                      union_usefulness_numerator=judged_hits, union_usefulness_denominator=len(sent),
                      union_usefulness_bounds=[low, high])
    return dict(key=key, layers=layers, question=reference.get('question'), no_evidence=no_evidence, route='exact' if expected else 'semantic',
                exact_status=exact_status, exact_proofs=proofs, exact_fields=field_statuses,
                execution_complete=execution_complete,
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


def _gate(rows, counts, field, *, exhaustive=False):
    targets = [r for r in rows if not r['no_evidence']]
    audit_negatives = [r for r in rows if r['full_universe_judged'] and r['independent_relevant_total']==0]
    if exhaustive:
        targets = [r for r in targets if r['independent_relevant_total'] != 0]
    failed = [r['key'] for r in targets if r[field] == 'fail']
    unknown = [r['key'] for r in targets if r[field] in ('unknown', 'unscored')]
    # Bounds can prove a threshold even on a partial sample, but they do not
    # constitute a complete per-question independent precision audit.
    incomplete = ([r['key'] for r in targets if (not exhaustive and not r['gold_count']) or r['unjudged']]
                  if field == 'independent_precision_gate' else [])
    precision_status = 'fail' if failed else ('inconclusive' if unknown or incomplete or not targets else 'pass')
    unfinished = [r['key'] for r in rows if not r['execution_complete']]
    missing_universe = [r['key'] for r in rows if not r['full_universe_judged']] if exhaustive else []
    macro = counts['macro_independent_recall'] if exhaustive else counts['macro_gold_recall']
    size = counts['mean_sent']
    negative_failures = list(counts['known_no_evidence_with_results'])
    if exhaustive:
        negative_failures = list(dict.fromkeys(negative_failures + [r['key'] for r in audit_negatives if r['sent_count']]))
    if failed or negative_failures or macro is not None and macro < .95 or size is not None and size > 50:
        status = 'fail'
    elif macro is None or size is None or precision_status != 'pass' or unfinished or missing_universe:
        status = 'inconclusive'
    else:
        status = 'pass'
    return dict(status=status, precision_status=precision_status, failed_precision=failed, unknown_precision=unknown,
                incomplete_independent_audit=incomplete, known_negative_failures=negative_failures,
                recall_basis='independent_full_universe' if exhaustive else 'benchmark_gold',
                incomplete_runs=unfinished, missing_independent_universe=missing_universe,
                macro_recall_at_least_95pct=(macro >= .95 if macro is not None else None),
                average_at_most_50=(size <= 50 if size is not None else None))


def _layer_summary(rows, counts):
    """A pass refers to registered gates, not to an unstated minimum strict precision."""
    missing = [r['key'] for r in rows if r['layers'] is None]
    with_layers = [r for r in rows if r['layers'] is not None]
    no_answer = [r['key'] for r in with_layers if r['layers']['answer_available'] is False]
    core_fail = [r['key'] for r in with_layers if r['layers']['core_status'] in
                 ('spurious_core', 'empty_core', 'no_proven_core')]
    core_unknown = [r['key'] for r in with_layers if r['layers']['core_status'] == 'unverified']
    # Explicitly unanswerable cases are audited separately; a false positive
    # core (or any sent evidence on a known fully negative case) still fails.
    positive = [r for r in with_layers if not r['no_evidence'] and
                (r['layers']['answer_available'] is not False or r['sent_count'])]
    low_use = [r['key'] for r in positive if r['independent_precision_gate'] == 'fail']
    unknown_use = [r['key'] for r in positive if r['unjudged']
                   or r['independent_precision_gate'] in ('unknown', 'unscored')]
    missing_reference = [r['key'] for r in with_layers if not r['gold_count']
                         and r['layers']['answer_available'] is not False]
    core_n = sum(len(r['layers']['answer_evidence']) for r in with_layers)
    core_hit = sum(len(r['layers']['strict_hits']) for r in with_layers)
    core_unjudged = sum(len(r['layers']['unjudged_core']) for r in with_layers)
    core_questions = [r['layers'] for r in with_layers if r['layers']['answer_evidence']]
    # Union P uses actual reader IDs, even when legacy runs have no assigned tiers.
    # Empty known-answer selections get P=0 for macro P; empty no-answer rows have no P.
    union_questions = [r for r in rows if r['independent_precision_bounds'][0] is not None]
    macro_bounds = ([mean(r['independent_precision_bounds'][i] for r in union_questions) for i in (0,1)]
                    if union_questions else [None,None])
    recall = counts['macro_gold_recall']
    unfinished = [r['key'] for r in rows if not r['execution_complete']]
    if not with_layers:
        status = 'unavailable'
    elif core_fail or low_use or counts['known_no_evidence_with_results'] or recall is not None and recall < .95:
        status = 'fail'
    elif missing or core_unknown or unknown_use or missing_reference or unfinished or recall is None:
        status = 'inconclusive'
    else:
        status = 'pass'
    return dict(status=status, strict_precision_threshold=None, missing_layers=missing, incomplete_runs=unfinished,
                unscored_answer_reference=missing_reference,
                no_answer=no_answer, known_negative_failures=counts['known_no_evidence_with_results'],
                core_failures=core_fail, core_unverified=core_unknown,
                failed_union_usefulness=low_use, unverified_union_usefulness=unknown_use,
                union_macro_gold_recall=recall, union_recall_labeled_questions=counts['labeled_questions'],
                union_usefulness_precision=(counts['micro_independent_precision_on_judged']
                                            if not counts['unjudged_selected'] else None),
                union_usefulness_precision_bounds=counts['micro_independent_precision_bounds'],
                union_usefulness_judged_relevant=sum(r['judged_relevant'] for r in rows),
                union_usefulness_denominator=counts['sent_count'],
                macro_union_usefulness_precision=macro_bounds[0] if not counts['unjudged_selected'] else None,
                macro_union_usefulness_precision_bounds=macro_bounds, macro_union_questions=len(union_questions),
                core_count=core_n, core_judged_hits=core_hit, unjudged_core_count=core_unjudged,
                macro_strict_core_precision=(mean(c['strict_precision'] for c in core_questions)
                                             if core_questions and not core_unjudged and not missing else None),
                macro_core_nonempty_questions=len(core_questions),
                micro_strict_core_precision=(core_hit/core_n if core_n and not core_unjudged and not missing else None),
                micro_strict_core_precision_bounds=([core_hit/core_n, (core_hit+core_unjudged)/core_n]
                                                   if core_n else [None, None]))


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
                layered_semantic=_layer_summary(semantic, counts), layered_exact=_layer_summary(exact_rows, exact),
                all_questions=_aggregate(rows), annotation_gate=_gate(semantic, counts, 'labeled_precision_gate'),
                independent_gate=_gate(semantic, counts, 'independent_precision_gate'),
                exhaustive_gate=_gate(semantic, counts, 'independent_precision_gate',exhaustive=True), cases=rows)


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


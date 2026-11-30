"""Question-level acceptance tests for evidence actually sent to the reader."""
import unittest

from v3.tools.evaluate_semantic import evaluate


def cases(**rows):
    return {'cases': rows}


class SemanticMetricsTests(unittest.TestCase):
    def test_one_bad_question_fails_despite_good_average(self):
        result = evaluate(cases(a={'gold_ids': [1]}, b={'gold_ids': [2]}),
                          cases(a={'sent_ids': [1]}, b={'sent_ids': [2, 3, 4]}))
        self.assertGreater(result['semantic']['macro_labeled_precision'], .4)
        self.assertEqual(result['annotation_gate']['status'], 'fail')
        self.assertEqual(result['annotation_gate']['failed_precision'], ['b'])
        self.assertEqual(result['semantic']['macro_gold_recall'], 1)

    def test_empty_selection_and_missing_question(self):
        result = evaluate(cases(a={'gold_ids': [1]}), cases(a={'sent_ids': []}))
        self.assertEqual(result['semantic']['empty_sent'], ['a'])
        self.assertEqual(result['cases'][0]['gold_recall'], 0)
        self.assertEqual(result['annotation_gate']['status'], 'fail')
        with self.assertRaisesRegex(ValueError, 'missing'):
            evaluate(cases(a={'gold_ids': []}, b={'gold_ids': []}), cases(a={'sent_ids': []}))
        with self.assertRaisesRegex(ValueError, 'sent_ids'):
            evaluate(cases(a={'gold_ids': []}), cases(a={'selected': [1]}))

    def test_duplicate_wire_rejected_and_repeated_reference_counted_once(self):
        reference = cases(a={'gold_ids': [1, 1]})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluate(reference, cases(a={'sent_ids': [1, '1']}))
        result = evaluate(reference, cases(a={'sent_ids': [1]}))
        self.assertEqual(result['semantic']['hits'], 1)
        self.assertEqual(result['cases'][0]['duplicate_gold_ids'], 1)
        self.assertEqual(result['independent_gate']['status'], 'inconclusive')

    def test_unannotated_is_unscored_and_counts_towards_size(self):
        result = evaluate(cases(a={'gold_ids': [7]}, b={'gold_ids': None}),
                          cases(a={'sent_ids': [7]}, b={'sent_ids': list(range(102))}))
        self.assertEqual(result['semantic']['no_gold'], ['b'])
        self.assertEqual(result['semantic']['macro_gold_recall'], 1.)
        self.assertIsNone(result['cases'][1]['labeled_precision'])
        self.assertEqual(result['semantic']['mean_sent'], 51.5)
        self.assertFalse(result['annotation_gate']['average_at_most_50'])
        unscored = evaluate(cases(x={'gold_ids': []}), cases(x={'sent_ids': []}))
        self.assertIsNone(unscored['semantic']['micro_gold_recall'])
        self.assertEqual(unscored['annotation_gate']['status'], 'inconclusive')

    def test_explicit_known_negative_is_separate_from_unannotated(self):
        result = evaluate(cases(negative={'gold_ids': [], 'no_evidence': True}, unlabeled={'gold_ids': []}),
                          cases(negative={'sent_ids': [1]}, unlabeled={'sent_ids': []}))
        self.assertEqual(result['semantic']['no_gold'], ['unlabeled'])
        self.assertEqual(result['semantic']['known_no_evidence_with_results'], ['negative'])
        self.assertEqual(result['semantic']['mean_sent'], .5)
        self.assertEqual(result['annotation_gate']['known_negative_failures'], ['negative'])
        self.assertEqual(result['annotation_gate']['status'], 'fail')
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            evaluate(cases(x={'gold_ids': [1], 'no_evidence': True}), cases(x={'sent_ids': [1]}))

    def test_macro_recall_is_not_micro_recall_and_records_misses(self):
        result = evaluate(cases(big={'gold_ids': list(range(20))}, small={'gold_ids': [9]}),
                          cases(big={'sent_ids': list(range(20))}, small={'sent_ids': []}))
        self.assertGreater(result['semantic']['micro_gold_recall'], .95)
        self.assertEqual(result['semantic']['macro_gold_recall'], .5)
        self.assertEqual(result['cases'][1]['missed_gold_ids'], ['9'])
        self.assertFalse(result['annotation_gate']['macro_recall_at_least_95pct'])

    def test_exact_cohort_is_fixed_before_scoring_each_run(self):
        fact = dict(id=7, entity='课程', field='deadline', value='2026-12-04', source_id='s',
                    qualifiers={'status': 'tentative'})
        ref = dict(question='课程截止何时？', gold_ids=[7],
                   exact_request=dict(entity='课程', field='deadline', qualifiers={'status': 'tentative'}),
                   source_facts=[dict(fact, quote='暂定12月4日')], sources={'s': '截止暂定12月4日'})
        runs = [(dict(sent_ids=[7], exact_hits=[fact]), 'exact_hit'),
                (dict(sent_ids=[], exact_hits=[fact]), 'exact_miss'),
                (dict(sent_ids=[8], exact_hits=[dict(fact, id=8)]), 'exact_miss'),
                (dict(sent_ids=[7]), 'provenance_mismatch')]
        for change in ({'entity':'另一门课'}, {'field':'created_at'}, {'value':'2026-12-05'},
                       {'qualifiers':{}}, {'source_id':'other'}, {'id':8}, {'id':''}):
            runs.append((dict(sent_ids=[7], exact_hits=[dict(fact, **change)]), 'provenance_mismatch'))
        for run, status in runs:
            with self.subTest(run=run):
                result = evaluate(cases(a=ref), cases(a=run))
                self.assertEqual(result['exact']['questions'], 1)
                self.assertEqual(result['exact'][status], ['a'])
                self.assertEqual(result['cases'][0]['exact_status'], status)
                self.assertEqual(result['semantic']['questions'], 0)

    def test_date_words_inference_unverifiable_or_ambiguous_facts_stay_semantic(self):
        fact = dict(id=7, entity='学校', field='deadline', value='周五', source_id='x', quote='暂定周五')
        ref = dict(question='学校哪天截止？', gold_ids=[7],
                   exact_request=dict(entity='学校', field='deadline'),
                   source_facts=[fact], sources={'x':'暂定周五'})
        for changes in ({'sources':{}}, {'sources':{'x':'开学日期'}}, {'source_facts':[]},
                        {'source_facts':[dict(fact, value='未知')]},
                        {'source_facts':[dict(fact, needs_inference=True)]},
                        {'source_facts':[dict(fact, ambiguous=True)]},
                        {'exact_request':dict(ref['exact_request'], needs_inference=True)},
                        {'source_facts':[fact, dict(fact, value='周六')]}):
            result = evaluate(cases(a=dict(ref, **changes)), cases(a=dict(sent_ids=[7], exact_hits=[fact])))
            self.assertEqual(result['semantic']['questions'], 1)
            self.assertIsNone(result['cases'][0]['exact_status'])

    def test_all_fields_of_a_compound_exact_lookup_are_required(self):
        subject = '碰头会'
        time = dict(id=1, entity=subject, field='开始', value='上午九点', source_id='a', quote='上午九点')
        place = dict(id=2, entity=subject, field='地点', value='北楼', source_id='b', quote='北楼')
        request = [dict(entity=subject, field=k) for k in ('开始', '地点')]
        ref = {'gold_ids':[1, 2], 'exact_requests':request, 'source_facts':[time, place],
               'sources':{'a':'碰头会在上午九点', 'b':'这次在北楼'}}
        for ids, proofs, result in [([1], [time], 'exact_miss'),
                                   ([1,2], [time], 'provenance_mismatch'),
                                   ([1,2], [time,place], 'exact_hit')]:
            score = evaluate(cases(q=ref), cases(q=dict(sent_ids=ids, exact_hits=proofs)))
            self.assertEqual(score['exact'][result], ['q'])
            self.assertEqual(score['cases'][0]['exact_fields']['开始'], 'exact_hit')
        for changes in [dict(source_facts=[time]), dict(exact_requests=[request[0],request[0]]),
                        dict(exact_requests=[request[0],dict(request[1],entity='阅读会')],
                             source_facts=[time,dict(place,entity='阅读会')])]:
            score = evaluate(cases(q=dict(ref, **changes)), cases(q=dict(sent_ids=[1,2], exact_hits=[time,place])))
            self.assertEqual(score['cases'][0]['route'], 'semantic')

    def test_partial_or_unannotated_cannot_certify_independent_precision(self):
        run = cases(a={'sent_ids':[1,2]})
        partial = evaluate(cases(a={'gold_ids':[1]}), run, cases(a={'relevant_ids':[1]}))
        self.assertEqual(partial['cases'][0]['independent_precision_bounds'], [.5, 1.])
        self.assertEqual(partial['independent_gate']['precision_status'], 'inconclusive')
        self.assertEqual(partial['independent_gate']['incomplete_independent_audit'], ['a'])
        mixed = evaluate(cases(a={'gold_ids':[1]}, b={'gold_ids':[]}),
                         cases(a={'sent_ids':[1]}, b={'sent_ids':[2]}),
                         cases(a={'relevant_ids':[1]}, b={'relevant_ids':[2]}))
        self.assertEqual(mixed['independent_gate']['status'], 'inconclusive')
        self.assertEqual(mixed['independent_gate']['incomplete_independent_audit'], ['b'])

    def test_independent_recall_requires_explicit_fully_reviewed_universe(self):
        run = cases(q={'sent_ids':[1]})
        labels = cases(q={'relevant_ids':[1, 2], 'irrelevant_ids':[3]})
        for ref in ({'gold_ids':[1]}, {'gold_ids':[1], 'eligible_ids':[1, 2, 3, 4]}):
            result = evaluate(cases(q=ref), run, labels)
            self.assertIsNone(result['semantic']['macro_independent_recall'])
        result = evaluate(cases(q={'gold_ids':[1], 'eligible_ids':[1, 2, 3]}), run, labels)
        self.assertEqual(result['semantic']['macro_gold_recall'], 1)
        self.assertEqual(result['semantic']['macro_independent_recall'], .5)
        self.assertEqual(result['cases'][0]['missed_independent_ids'], ['2'])
        self.assertEqual(result['independent_gate']['status'], 'pass')
        with self.assertRaisesRegex(ValueError, 'universe'):
            evaluate(cases(q={'gold_ids':[1], 'eligible_ids':[1, 2]}), run, labels)

    def test_blind_judgments_preserve_unknowns_and_gold(self):
        ref = cases(a={'gold_ids':[1]})
        run = cases(a={'sent_ids':[1, 2, 3, 4, 5]})
        partial = evaluate(ref, run, cases(a={'relevant_ids':[2], 'irrelevant_ids':[1]}))
        row = partial['cases'][0]
        self.assertEqual(row['label_disagreements'], ['1'])
        self.assertEqual(row['gold_recall'], 1)
        self.assertEqual(row['independent_precision_bounds'], [.2, .8])
        self.assertEqual(partial['independent_gate']['status'], 'inconclusive')
        complete = evaluate(ref, run, cases(a={'relevant_ids':[2, 3], 'irrelevant_ids':[1, 4, 5]}))
        self.assertEqual(complete['independent_gate']['status'], 'pass')
        self.assertEqual(complete['annotation_gate']['status'], 'fail')
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            evaluate(ref, run, cases(a={'relevant_ids':[1], 'irrelevant_ids':[1]}))


if __name__ == '__main__':
    unittest.main()


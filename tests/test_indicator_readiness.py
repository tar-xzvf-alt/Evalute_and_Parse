import unittest

from src.indicator_readiness import pair_diagnostics, threshold_scenarios, validate_source
from src.publication_indicators import source_indicators


def source(group, classes, year=2020, region='R'):
    rows = [{'id': f'{group}:{i}', 'include': True, 'assessment': c, 'topics': [1]}
            for i, c in enumerate(classes)]
    return {**source_indicators(rows)[0], 'region': region, 'year': year, 'group_id': group,
            'retained_fraction': .8}


class ReadinessTests(unittest.TestCase):
    def test_pair_equal_vs_pooled(self):
        a = source(1, ['negative'])
        b = source(2, ['positive'] * 9)
        p = pair_diagnostics([b, a], [1, 2])
        self.assertEqual(p['source1_group_id'], 1)
        self.assertEqual(p['negative_equal_sources'], .5)
        self.assertEqual(p['negative_pooled_counts_diagnostic'], .1)
        self.assertEqual(p['equal_minus_pooled_pp'], 40)
        self.assertEqual(p['negative_gap_pp'], 100)
        self.assertEqual(p['assessment_total_variation_pp'], 100)

    def test_one_label_effect_fixed_denominator(self):
        p = pair_diagnostics([source(1, ['positive'] * 20), source(2, ['negative'] * 40)], [1, 2])
        self.assertEqual(p['one_label_change_in_smaller_source_pp'], 5)
        self.assertEqual(p['one_label_change_in_regional_mean_pp'], 2.5)

    def test_unassessable_changes_signed_support(self):
        a = source(1, ['unassessable'] * 9 + ['negative'])
        b = source(2, ['negative'] * 10)
        p = pair_diagnostics([a, b], [1, 2])
        self.assertEqual(p['minimum_source_R_topic'], 10)
        self.assertEqual(p['minimum_source_signed_denominator'], 1)
        self.assertAlmostEqual(p['conditional_minus_primary_pp'], 45)
        scenarios = threshold_scenarios([p], [a, b], thresholds=[5], years=[2020])
        self.assertEqual(scenarios[0]['regional_pairs_passing'], 1)
        self.assertEqual(scenarios[1]['regional_pairs_passing'], 0)

    def test_missing_source_not_averaged(self):
        a = source(1, ['negative'])
        p = pair_diagnostics([a], [1, 2])
        self.assertFalse(p['sources_complete'])
        self.assertIsNone(p['negative_gap_pp'])
        self.assertIsNone(p['negative_equal_sources'])
        self.assertIsNone(p['minimum_source_R_topic'])

    def test_zero_topic_and_all_unassessable(self):
        a = source(1, [])
        b = source(2, ['unassessable'])
        p = pair_diagnostics([a, b], [1, 2])
        self.assertIsNone(p['negative_equal_sources'])
        self.assertIsNone(p['conditional_negative_equal_sources'])
        scenarios = threshold_scenarios([p], [a, b], thresholds=[0], years=[2020])
        self.assertTrue(all(r['regional_pairs_passing'] == 0 for r in scenarios))

    def test_threshold_is_inclusive_and_requires_both_sources(self):
        a, b = source(1, ['negative'] * 30), source(2, ['positive'] * 29)
        p = pair_diagnostics([a, b], [1, 2])
        result = threshold_scenarios([p], [a, b], thresholds=[20, 29, 30], years=[2020])
        primary = [r for r in result if r['denominator'] == 'R_topic']
        self.assertEqual([r['regional_pairs_passing'] for r in primary], [1, 1, 0])
        self.assertEqual(primary[2]['source_cells_passing'], 1)

    def test_complete_window_requires_all_years(self):
        sources = [source(g, ['negative'] * n, year=y)
                   for y, n in [(2020, 10), (2021, 4)] for g in [1, 2]]
        pairs = [pair_diagnostics([r for r in sources if r['year'] == y], [1, 2])
                 for y in [2020, 2021]]
        result = threshold_scenarios(pairs, sources, thresholds=[5], years=[2020, 2021])
        self.assertEqual(result[0]['regional_pairs_passing'], 1)
        self.assertEqual(result[0]['regions_with_complete_year_window'], 0)

    def test_same_context_required(self):
        with self.assertRaises(ValueError):
            pair_diagnostics([source(1, ['negative']), source(2, ['positive'], year=2021)], [1, 2])

    def test_invalid_counts_or_shares_rejected(self):
        a = source(1, ['negative'])
        for change in [{'R_topic': -1}, {'n_positive': 1}, {'signed_denominator': 0},
                       {'q_negative': .1}, {'q_negative': float('nan')}, {'c_negative': .1}]:
            with self.assertRaises(ValueError):
                validate_source({**a, **change})

    def test_invalid_sources_or_thresholds(self):
        a = source(1, ['negative'])
        with self.assertRaises(ValueError):
            pair_diagnostics([a, a], [1, 2])
        with self.assertRaises(ValueError):
            pair_diagnostics([a], [1])
        with self.assertRaises(ValueError):
            threshold_scenarios([], [], thresholds=[-1])


if __name__ == '__main__':
    unittest.main()

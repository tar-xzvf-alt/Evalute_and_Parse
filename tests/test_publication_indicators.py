import unittest

from src.publication_indicators import regional_indicators, source_indicators


def row(i, assessment=None, topics=None, include=True, **extra):
    return {'id': str(i), 'include': include, 'assessment': assessment,
            'topics': topics or [], **extra}


class PublicationIndicatorTests(unittest.TestCase):
    def test_four_shares_and_sensitivity(self):
        rows = [row(1, 'positive', [1]), row(2, 'negative', [1]),
                row(3, 'mixed', [1]), row(4, 'unassessable', [1]),
                row(5, include=False)]
        all_topics = source_indicators(rows)[0]
        self.assertEqual((all_topics['N'], all_topics['R']), (5, 4))
        self.assertEqual(all_topics['include_share'], .8)
        for key in ['q_positive', 'q_negative', 'q_mixed', 'q_unassessable']:
            self.assertEqual(all_topics[key], .25)
        self.assertEqual(all_topics['c_negative'], 1 / 3)

    def test_union_does_not_double_count(self):
        rows = [row(1, 'negative', [1, 2]), row(2, 'positive', [2])]
        values = {r['topic_set']: r for r in source_indicators(rows)}
        self.assertEqual(values['wage_1_or_2']['R_topic'], 2)
        self.assertEqual(values['1']['R_topic'], 1)
        self.assertEqual(values['2']['R_topic'], 2)

    def test_empty_topic_set_kept_in_relevant(self):
        values = {r['topic_set']: r for r in source_indicators([row(1, 'negative')])}
        self.assertEqual(values['all']['R'], 1)
        self.assertEqual(values['all']['empty_topics_included'], 1)
        self.assertEqual(values['1']['topic_share'], 0)
        self.assertIsNone(values['1']['q_negative'])

    def test_zero_denominators_are_not_zero_shares(self):
        result = source_indicators([])[0]
        for field in ['log_N', 'include_share', 'topic_share', 'q_negative', 'c_negative']:
            self.assertIsNone(result[field])
        result = source_indicators([row(1, include=False)])[0]
        self.assertEqual(result['include_share'], 0)
        self.assertIsNone(result['topic_share'])
        self.assertIsNone(result['q_negative'])

    def test_all_unassessable(self):
        result = source_indicators([row(1, 'unassessable', [1])])[0]
        self.assertEqual(result['q_negative'], 0)
        self.assertEqual(result['q_unassessable'], 1)
        self.assertIsNone(result['c_negative'])

    def test_equal_sources_not_pooled(self):
        a = source_indicators([row(1, 'negative', [1])])[0]
        b = source_indicators([row(i, 'positive', [1]) for i in range(9)])[0]
        result = regional_indicators([{**a, 'group_id': 1}, {**b, 'group_id': 2}], [1, 2])
        self.assertEqual(result['q_negative'], .5)
        self.assertEqual(result['sum_N'], 10)

    def test_missing_source_and_undefined_source(self):
        a = {**source_indicators([row(1, 'negative', [1])])[0], 'group_id': 1}
        result = regional_indicators([a], [1, 2])
        self.assertFalse(result['sources_complete'])
        self.assertIsNone(result['q_negative'])
        b = {**source_indicators([row(2, include=False)])[0], 'group_id': 2}
        result = regional_indicators([a, b], [1, 2])
        self.assertTrue(result['sources_complete'])
        self.assertIsNone(result['q_negative'])

    def test_bad_rows_rejected(self):
        for rows in [[row(1, 'positive', [1]), row(1, 'negative', [1])],
                     [row(1, 'wrong', [1])], [row(1, 'positive', [9])],
                     [row(1, 'positive', [1, 1])], [row(1, 'positive', [1], include=False)]]:
            with self.assertRaises(ValueError):
                source_indicators(rows)

    def test_sensitivity_identity(self):
        rows = [row(1, 'negative', [1]), row(2, 'negative', [1]),
                row(3, 'positive', [1]), row(4, 'mixed', [1]),
                row(5, 'unassessable', [1])]
        r = source_indicators(rows)[0]
        self.assertAlmostEqual(r['q_negative'], (1 - r['q_unassessable']) * r['c_negative'])

    def test_truncation_counts(self):
        r = source_indicators([row(1, 'positive', [1], truncated=True),
                               row(2, include=False, truncated=True)])[0]
        self.assertEqual(r['truncated_all'], 2)
        self.assertEqual(r['truncated_included'], 1)


if __name__ == '__main__':
    unittest.main()

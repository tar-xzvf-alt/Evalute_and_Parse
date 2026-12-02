from pathlib import Path
from tempfile import TemporaryDirectory
import json
from types import SimpleNamespace
import unittest

from scripts.annotate_rubert_corpus import process
from src.news_trends import annual_rows, load_news, load_news_panels, load_statistics, match_counts, region_key


class TrendsTests(unittest.TestCase):
    def setUp(self):
        self.region = 'Саратовская область'
        self.key = region_key(self.region)
        self.indicator = 'unemployment_rate_15plus_mot'
        self.stats, self.news = {}, {}

    def values(self, year, stat, count, negative, sources=(11, 12), note=''):
        self.stats[self.key, year, self.indicator] = {
            'value': stat, 'unit': '%', 'status': 'verified', 'revision_note': note,
        }
        self.news[self.key, year, '1'] = {
            'sources_complete': 'True', 'source_ids': sources, 'sum_R_topic': count,
            'topic_share': '.2', 'q_negative': negative,
            'q_positive': None, 'q_mixed': None, 'q_unassessable': None,
        }

    def result(self, first, last, lag=0):
        return annual_rows(self.stats, self.news, self.region, self.indicator, '1', first, last, lag=lag)

    def test_marks_only_cells_moving_in_same_direction(self):
        self.values(2021, '4.5', '50', '.3')
        self.values(2022, '5.0', '60', '.2')
        self.values(2023, '4.0', '40', '.1')
        self.assertEqual([r['matches'] for r in self.result(2021, 2023)],
                         [{}, {'sum_R_topic': '↑↑'}, {'sum_R_topic': '↓↓', 'q_negative': '↓↓'}])

    def test_never_bridges_missing_or_incomparable_years(self):
        self.values(2020, '5', '80', '.5', note='without_VPN2020_reweighting')
        self.values(2021, '4', '70', '.4')
        self.values(2023, '3', '60', '.3')
        self.values(2024, '2', '50', '.2', sources=(11, 13))
        rows = self.result(2020, 2024)
        self.assertEqual([r['matches'] for r in rows], [{}] * 5)
        self.assertIsNone(rows[2]['values']['stat'])
        self.assertIn('Нет сводки RuBERT', rows[2]['notes'])

    def test_changes_below_display_precision_are_not_highlighted(self):
        self.values(2021, '4.10', '50', '.200001')
        self.values(2022, '4.20', '50', '.200002')
        self.assertEqual(self.result(2021, 2022)[1]['matches'], {})

    def test_keeps_news_visible_without_rosstat_or_second_source(self):
        self.values(2021, '4', '50', '.2', sources=(11,))
        self.values(2022, '5', '60', '.3', sources=(11,))
        for record in self.news.values():
            record['target_source_count'] = '2'
        rows = self.result(2021, 2022)
        self.assertEqual(match_counts(rows, 'sum_R_topic'), (0, 0))
        self.assertIn('Источников: 1 из 2 по плану', rows[1]['notes'])
        self.stats.clear()
        rows = self.result(2021, 2022)
        self.assertEqual(rows[1]['values']['sum_R_topic'], 60)
        self.assertIsNone(rows[1]['values']['stat'])
        self.assertIn('Нет проверенного значения Росстата', rows[1]['notes'])

    def test_accepted_wall_gap_is_visible_without_excluding_source(self):
        self.values(2020, '4', '50', '.2')
        self.values(2021, '5', '60', '.3')
        self.news[self.key, 2020, '1']['accepted_missing_wall_positions'] = '1'
        rows = self.result(2020, 2021)
        self.assertIn('Недоступных позиций VK: 1; источник учтён', rows[0]['notes'])
        self.assertNotIn('Неполный набор источников; счётчик частичный', rows[0]['notes'])
        self.assertEqual(match_counts(rows, 'sum_R_topic'), (1, 1))

    def test_combines_news_panels_without_silently_overwriting_rows(self):
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / f'{i}.csv' for i in range(2)]
            for path, region in zip(paths, ('Псковская область', 'Саратовская область')):
                path.write_text('region,year,topic_set,sources_complete,source_ids,minimum_source_R_topic,'
                                'sum_R_topic,topic_share,q_negative,q_positive,q_mixed,q_unassessable\n'
                                f'{region},2024,all,True,[11],5,5,1,.2,.2,.2,.4\n', encoding='utf-8')
            self.assertEqual(len(load_news_panels(paths)), 2)
            with self.assertRaisesRegex(ValueError, 'Пересечение'):
                load_news_panels([paths[0], paths[0]])

    def test_lags_align_transitions_and_keep_both_series_inside_intervals(self):
        for year, stat, count in [(2020, '3', '10'), (2021, '2', '30'),
                                  (2022, '4', '40'), (2023, '4', '20'),
                                  (2024, '5', '25'), (2025, '6', '30')]:
            self.values(year, stat, count, '.2')
        for lag, expected in [(0, (2, 4)), (1, (1, 3)), (2, (1, 2))]:
            with self.subTest(lag=lag):
                rows = self.result(2020, 2024, lag)
                self.assertEqual(match_counts(rows, 'sum_R_topic'), expected)
                self.assertEqual(match_counts(rows, 'q_negative'), (0, expected[1]))
                self.assertEqual(match_counts(rows, 'q_positive'), (0, 0))
                self.assertEqual(rows[1]['stat_year'], 2021 + lag)
                self.assertEqual(rows[0]['matches'], {})
                if lag:
                    self.assertIsNone(rows[-1]['values']['stat'])
                    self.assertIn('Год Росстата вне интервала', rows[-1]['notes'])
        aligned = self.result(2020, 2024, 1)[1]
        self.assertEqual(aligned['stat_delta'], 2)
        self.assertEqual(aligned['matches']['sum_R_topic'], '↑↑')

    def test_lag_does_not_bridge_a_gap_in_shifted_statistics(self):
        for year, stat, count in [(2020, '2', '10'), (2021, '3', '20'),
                                  (2022, '4', '30'), (2023, '5', '40')]:
            self.values(year, stat, count, '.2')
        del self.stats[self.key, 2022, self.indicator]
        rows = self.result(2020, 2023, lag=1)
        self.assertEqual(match_counts(rows, 'sum_R_topic'), (0, 0))
        self.assertIsNone(rows[2]['stat_delta'])

    def test_lag_checks_the_aligned_sources_and_statistical_versions(self):
        self.values(2020, '5', '10', '.2')
        self.values(2021, '6', '20', '.2', sources=(11, 13))
        self.values(2022, '7', '30', '.2', sources=(11, 13),
                    note='without_VPN2020_reweighting')
        self.values(2023, '8', '40', '.2', sources=(11, 13))
        self.assertEqual(match_counts(self.result(2020, 2023, 1), 'sum_R_topic'), (0, 0))

    def test_loads_statistics_using_observation_year(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'rosstat.csv'
            path.write_text('region_name,observation_year,edition_year,indicator,value,status,revision_note,unit\n'
                            f'{self.region},2024,2025,{self.indicator},2.5,verified,,%\n', encoding='utf-8')
            stats, names = load_statistics(path)
            self.assertIn((self.key, 2024, self.indicator), stats)
            self.assertEqual(names[self.key], self.region)


class AnnotationTests(unittest.TestCase):
    def test_worker_preserves_identity_and_produces_openable_annual_summary(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            input_file = root / 'raw.jsonl'
            rows = [dict(group_id=11, post_id=pid, date=1704067200 + pid, text=text)
                    for pid, text in enumerate(['Один', ' один ', 'Другой', ''], 1)]
            original = '\n'.join(json.dumps(r) for r in rows)
            input_file.write_text(original, encoding='utf-8')
            args = SimpleNamespace(output=root / 'out', input=[input_file],
                                   region='Тест', device='cpu', batch_size=2, model_a=None, model_b=None)

            def model(task, batch):
                if task == 'A':
                    return [dict(include=r['post_id'] != 3, truncated=False) for r in batch]
                self.assertTrue(all(r['post_id'] in (1, 2) for r in batch))
                return [dict(assessment='negative', topics=[1]) for _ in batch]

            self.assertEqual(process(args, lambda *_: (model, {})), 0)
            state = json.loads((args.output / 'status.json').read_text())
            self.assertEqual((state['processed'], state['included'], state['empty']), (4, 2, 1))
            news = load_news(args.output / 'region_year_indicators.csv')
            self.assertEqual(news[('тест', 2024, '1')]['sum_R_topic'], '1')
            preds = [json.loads(line) for line in (args.output / 'predictions.jsonl').read_text().splitlines()]
            self.assertEqual([p['id'] for p in preds], [f'VK:11:{i}' for i in range(1, 5)])
            self.assertEqual(preds[-1]['status'], 'empty_text')
            self.assertEqual(input_file.read_text(), original)

    def test_cancellation_does_not_publish_completed_results(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'input.jsonl'
            path.write_text('{"group_id":1,"post_id":1,"date":1704067200,"text":"a"}\n')
            args = SimpleNamespace(output=root / 'out', input=[path], region='Тест', device='cpu',
                                   batch_size=1, model_a=None, model_b=None)

            def request_cancel(*_):
                (args.output / 'cancel.request').touch()
                return None, {}

            self.assertEqual(process(args, request_cancel), 1)
            self.assertEqual(json.loads((args.output / 'status.json').read_text())['status'], 'cancelled')
            self.assertFalse((args.output / 'region_year_indicators.csv').exists())

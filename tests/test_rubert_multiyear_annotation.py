"""Offline tests: no VK calls, LLM calls, credentials, or real corpora."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scripts import run_rubert_multiyear_annotation as runner
from src.rubert_dataset import group_texts


def included(identifier='one'):
    return {'id': identifier, 'include': True, 'territory': 'regional', 'basis': 'text',
            'assessment': 'positive', 'topics': [5], 'exclude': None, 'reason': 'Открыта дорога.'}


def events(items, suffix=''):
    return [{'type': 'text', 'part': {'text': json.dumps({'items': items}) + suffix}},
            {'type': 'step_finish', 'part': {'reason': 'stop'}}]


class MultiyearPreparationTests(unittest.TestCase):
    def test_preparation_freezes_50000_and_protects_old_holdouts_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / 'data/raw/pfo/training2019'; old.mkdir(parents=True)
            run = root / 'data/raw/pfo/new_run'; run.mkdir()
            agent = root / '.opencode/agents/vk-labeler.md'
            agent.parent.mkdir(parents=True); agent.write_text('synthetic prompt')
            sources = []; previous = []; train = []; validation = []; test = []; control = []
            for year in range(2019, 2025):
                for gid in range(1, 9):
                    rows = []
                    stamp = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
                    for index in range(1750 if year == 2019 else 1000):
                        row = {'group_id': gid, 'post_id': year * 10000 + index,
                               'date': stamp + index, 'text': f'Тестовая публикация {year} {gid} {index}'}
                        rows.append(row)
                        if year == 2019:
                            sample = {**row, 'id': f'old:{gid}:{index}', 'source_region': f'Регион{(gid - 1) // 2}',
                                      'include': True, 'assessment': 'positive', 'topics': [5],
                                      'provenance': {'run': 'synthetic', 'batch': 1}}
                            if index < 1250:
                                previous.append(sample)
                                if index < 990:
                                    train.append(sample)
                                elif index < 1120:
                                    validation.append(sample)
                                else:
                                    test.append(sample)
                            elif index == 1250:
                                control.append(sample)
                    path = run / f'raw_{gid}_{year}.jsonl'; runner.write_jsonl(path, rows)
                    sources.append({'group_id': gid, 'name': f'Источник{gid}', 'year': year,
                                    'region': f'Регион{(gid - 1) // 2}', 'raw_count': len(rows), 'nonempty': len(rows),
                                    'raw_file': str(path.relative_to(root)), 'raw_sha256': runner.sha(path)})
            baseline = old / 'rubert_baseline_v1_seed20261107'; baseline.mkdir()
            for split, rows in [('train', train), ('validation', validation), ('test', test)]:
                runner.write_jsonl(baseline / (split + '.jsonl'), rows)
            control_dir = old / 'rubert_control1000_seed20261112'; control_dir.mkdir()
            runner.write_jsonl(control_dir / 'selection.jsonl', control)
            for name, file, rows in [
                    ('starter4000_seed20261106', 'selection4000.jsonl', previous[:4000]),
                    ('night6000_seed20261107', 'selection.jsonl', previous[4000:])]:
                folder = old / name; (folder / 'labeling_luna_low_028r2').mkdir(parents=True)
                runner.write_jsonl(folder / file, rows)
                runner.write_jsonl(folder / 'labeling_luna_low_028r2/predictions.jsonl',
                                   [{'batch': 1, **included(r['id'])} for r in rows])
            for relative in ['data/raw/omsk/pilot2019/annotation-pilot-200.jsonl',
                             'data/raw/omsk/pilot2019/annotation-development/benchmark1000_luna_low_028r2/selection.jsonl']:
                path = root / relative; path.parent.mkdir(parents=True, exist_ok=True)
                runner.write_jsonl(path, [{'text': 'Омский тест, другая территория'}])
            runner.write_json(run / 'experiment_plan.json', {
                'target_total_labeled_publications': 50000, 'label_model': runner.MODEL,
                'labeling_authorized': True, 'paid_api_fallback_allowed': False,
                'group_ids': list(range(1, 9)),
                'frozen_input_sha256': {'.opencode/agents/vk-labeler.md': runner.sha(agent)}})
            collection = {'sources_2019_reused': [s for s in sources if s['year'] == 2019],
                          'audited_new_sources': [s for s in sources if s['year'] != 2019]}
            with patch.object(runner, 'ROOT', root):
                output, frozen = runner.prepare(run, collection)
            self.assertEqual(frozen['selected'], 50000)
            self.assertEqual(frozen['splits'], {'train': 40000, 'validation': 5000, 'test': 5000})
            self.assertEqual(frozen['reused_accepted_train_labels'], 7920)
            self.assertEqual(frozen['new_llm_inputs'], 42080)
            selection = runner.read_jsonl(output / 'selection50000.jsonl')
            protected = {runner.raw_id(r) for r in validation + test + control}
            self.assertFalse(protected & {r['id'] for r in selection})
            new = runner.read_jsonl(output / 'new_annotation_selection.jsonl')
            self.assertFalse({runner.raw_id(r) for r in previous} & {r['id'] for r in new})
            self.assertEqual(set(Counter(r['source_region'] for r in selection).values()), {12500})
            groups = {}
            for row in selection:
                self.assertEqual(groups.setdefault(row['near_group_id'], row['split']), row['split'])
            for batch in (output / 'batches').glob('*.json'):
                for row in json.loads(batch.read_text())['posts']:
                    self.assertEqual(set(row), {'id', 'group_id', 'post_id', 'date', 'source_region', 'text'})

    def test_exact_collapse_keeps_full_component_partition(self):
        words = [f'слово{i}' for i in range(90)]
        a = ' '.join(words)
        b = ' '.join(words[:40] + ['замена'] + words[41:])
        c = ' '.join(words[:65] + ['другая'] + words[66:])
        rows = [{'id': 'a', 'text': a}, {'id': 'b', 'text': b}, {'id': 'c', 'text': c},
                {'id': 'exact', 'text': a.upper()}, {'id': 'short', 'text': 'кратко'},
                {'id': 'short2', 'text': 'КРАТКО'}, {'id': 'other', 'text': 'совсем другое'}]
        old, _ = group_texts(rows)
        new, _, exact = runner.group_full_corpus(rows)
        for first in old:
            for second in old:
                self.assertEqual(old[first] == old[second], new[first] == new[second])
        self.assertEqual(exact['a'], exact['exact'])
        self.assertEqual(set(new), {r['id'] for r in rows})

    def test_month_sample_uses_proportional_quotas_without_repeats(self):
        rows = [{'id': f'r{i}', 'month_utc': 1 if i < 80 else 2} for i in range(100)]
        first = runner.month_sample(rows, 25, 'fixed')
        self.assertEqual(first, runner.month_sample(list(reversed(rows)), 25, 'fixed'))
        self.assertEqual(Counter(r['month_utc'] for r in first), {1: 20, 2: 5})
        self.assertEqual(len({r['id'] for r in first}), 25)

    def test_month_sample_refuses_unfilled_stratum(self):
        with self.assertRaises(ValueError):
            runner.month_sample([], 1, 'seed')
        self.assertEqual(runner.month_sample([], 0, 'seed'), [])

    def test_capacity_redistribution_does_not_drop_a_source_or_change_total(self):
        self.assertEqual(runner.capacity_allocation({1: 80, 2: 200}, {1: 100, 2: 100}), {1: 80, 2: 120})
        self.assertEqual(runner.capacity_allocation({1: 300, 2: 300}, {1: 100, 2: 100}), {1: 100, 2: 100})
        with self.assertRaises(ValueError):
            runner.capacity_allocation({1: 80, 2: 90}, {1: 100, 2: 100})

    def test_wait_observes_atomic_completion_event_without_polling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'collection_status.json'
            runner.write_json(path, {'status': 'running'})
            libc = MagicMock()
            libc.inotify_init1.return_value = 12345
            libc.inotify_add_watch.return_value = 1

            def notification(fd, size):
                runner.write_json(path, {'status': 'complete_locally_verified'})
                name = path.name.encode() + b'\0'
                return struct.pack('iIII', 1, 0x80, 0, len(name)) + name

            with patch.object(runner.ctypes, 'CDLL', return_value=libc), \
                    patch.object(runner.os, 'read', side_effect=notification) as read, \
                    patch.object(runner.os, 'close') as close:
                result = runner.wait_for_collection(path)
            self.assertEqual(result['status'], 'complete_locally_verified')
            self.assertEqual(read.call_count, 1)
            close.assert_called_once_with(12345)

    def test_wait_refuses_failed_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'status.json'
            runner.write_json(path, {'status': 'stopped_collection_error'})
            with self.assertRaises(ValueError):
                runner.wait_for_collection(path)


class AnnotationParsingTests(unittest.TestCase):
    def test_valid_response_and_known_transport_suffix(self):
        label = included()
        parsed, suffix = runner.parse_response(events([label], '\n</final>'), ['one'])
        self.assertEqual(parsed, [label])
        self.assertEqual(suffix, '\n</final>')
        runner.validate_label(parsed[0])

    def test_ids_order_and_free_text_are_not_silently_repaired(self):
        with self.assertRaises(ValueError):
            runner.parse_response(events([included('two')]), ['one'])
        with self.assertRaises(ValueError):
            runner.parse_response(events([included()], 'explanation'), ['one'])

    def test_tools_and_multiple_steps_are_rejected(self):
        for extra in [{'type': 'tool_use'}, {'type': 'step_finish', 'part': {'reason': 'stop'}}]:
            with self.assertRaises(ValueError):
                runner.parse_response(events([included()]) + [extra], ['one'])

    def test_invalid_or_empty_topics_not_promoted(self):
        for topics in [[], [True], [9], [5, 5]]:
            with self.assertRaises(ValueError):
                runner.validate_label({**included(), 'topics': topics})

    def test_provider_error_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory); (output / 'batches').mkdir()
            selection = [{'id': 'one'}]
            runner.write_jsonl(output / 'selection50000.jsonl', selection)
            runner.write_jsonl(output / 'new_annotation_selection.jsonl', selection)
            runner.write_jsonl(output / 'reused_labels.jsonl', [])
            runner.write_json(output / 'batches/0001.json', {'posts': selection})
            agent = runner.ROOT / '.opencode/agents/vk-labeler.md'
            frozen = {'agent_sha256': runner.sha(agent), 'new_llm_inputs': 1,
                      'selection_sha256': runner.sha(output / 'selection50000.jsonl'),
                      'new_selection_sha256': runner.sha(output / 'new_annotation_selection.jsonl'),
                      'reused_labels_sha256': runner.sha(output / 'reused_labels.jsonl'),
                      'batch_sha256': {'0001.json': runner.sha(output / 'batches/0001.json')}}

            def failed_process(*args, **kwargs):
                kwargs['stdout'].write(json.dumps({'type': 'error'}) + '\n')
                kwargs['stdout'].flush()
                process = MagicMock(); process.wait.return_value = 1
                return process

            with patch.object(runner, 'oauth_only', return_value=True), \
                    patch.object(runner.subprocess, 'Popen', side_effect=failed_process) as popen:
                status = runner.annotate(output, frozen)
            self.assertEqual(popen.call_count, 1)
            self.assertEqual(status['status'], 'stopped_provider_error')
            self.assertEqual(status['submitted'], 1)
            self.assertEqual(status['valid'], 0)
            self.assertFalse(status['paid_api_used'])
            self.assertEqual(status['automatic_retries'], 0)

    def test_final_dataset_preserves_splits_and_marks_missing_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory); (output / 'luna_low_028r2').mkdir()
            rows = [{'id': identifier, 'split': split, 'label_origin': origin,
                     'year': 2020, 'source_region': 'Регион'}
                    for identifier, split, origin in [
                        ('old', 'train', 'reused_original_accepted_train'),
                        ('new', 'test', 'pending_new_luna'),
                        ('missing', 'validation', 'pending_new_luna')]]
            runner.write_jsonl(output / 'selection50000.jsonl', rows)
            runner.write_jsonl(output / 'reused_labels.jsonl', [
                {'id': 'old', 'original_id': 'original-old', 'provenance': {'batch': 1}, 'label': included('old')}])
            runner.write_jsonl(output / 'luna_low_028r2/predictions.jsonl', [{'batch': 1, **included('new')}])
            frozen = {'selected': 3, 'selection_sha256': runner.sha(output / 'selection50000.jsonl'),
                      'reused_labels_sha256': runner.sha(output / 'reused_labels.jsonl')}
            result = runner.finalize_dataset(output, frozen, {'status': 'completed_with_missing_labels'})
            self.assertEqual(result['accepted'], 2)
            self.assertEqual(result['support']['train']['A'], 1)
            self.assertEqual(result['support']['test']['A'], 1)
            self.assertEqual(result['support']['validation']['A'], 0)
            self.assertEqual(json.loads((output / 'missing_label_ids.json').read_text()), ['missing'])
            self.assertFalse(result['training_started'])


if __name__ == '__main__':
    unittest.main()

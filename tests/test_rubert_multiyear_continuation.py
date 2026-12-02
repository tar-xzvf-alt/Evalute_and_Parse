"""Offline continuation/merge/deployment checks; never invoke providers or SSH."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from scripts import finish_rubert_multiyear as finish
from scripts import run_rubert_multiyear_annotation as annotation


def label(identifier, topics=None):
    return {'id': identifier, 'include': True, 'territory': 'regional', 'basis': 'text',
            'assessment': 'positive', 'topics': topics or [5], 'exclude': None, 'reason': 'Открыта дорога.'}


class ContinuationTests(unittest.TestCase):
    def fixture(self, root):
        sample = root / 'sample50k'; (sample / 'batches').mkdir(parents=True)
        original = sample / 'luna_low_028r2'; (original / 'batches/0003').mkdir(parents=True)
        rows = [{'id': f'VK:1:{i}', 'group_id': 1, 'post_id': i, 'date': 1600000000,
                 'year': 2020, 'source_region': 'Регион', 'text': f'Текст{i}', 'near_group_id': f'g{i}',
                 'split': split, 'label_origin': 'pending_new_luna' if i < 7 else 'reused_original_accepted_train'}
                for i, split in enumerate(['train', 'validation', 'test', 'test', 'train', 'validation', 'train'], 1)]
        annotation.write_jsonl(sample / 'selection50000.jsonl', rows)
        annotation.write_jsonl(sample / 'new_annotation_selection.jsonl', rows[:6])
        annotation.write_jsonl(sample / 'reused_labels.jsonl', [{
            'id': 'VK:1:7', 'original_id': 'old7', 'provenance': {'batch': 1},
            'label': label('VK:1:7', [1, 2, 3, 4])}])
        for n, items in enumerate([rows[:2], rows[2:3], rows[3:4], rows[4:6]], 1):
            annotation.write_json(sample / 'batches' / f'{n:04}.json', {'posts': items})
        annotation.write_jsonl(original / 'predictions.jsonl', [
            {'batch': 1, **label('VK:1:1', [5, 6, 7, 8])}, {'batch': 1, **label('VK:1:2')}])
        annotation.write_json(original / 'run_manifest.json', {
            'status': 'stopped_provider_error', 'valid': 2, 'submitted': 4,
            'requests': [{'batch': 1, 'ids': ['VK:1:1', 'VK:1:2'], 'status': 'valid_output'},
                         {'batch': 2, 'ids': ['VK:1:3'], 'status': 'invalid_model_output_no_retry'},
                         {'batch': 3, 'ids': ['VK:1:4'], 'status': 'provider_or_cli_error'}]})
        annotation.write_jsonl(original / 'batches/0003/events.jsonl', [
            {'type': 'error', 'error': {'type': 'provider.transport', 'message': 'connection lost'}}])
        (sample / 'dataset').mkdir(); annotation.write_json(sample / 'dataset/manifest.json', {'old_partial': True})
        annotation.write_json(sample / 'selection_manifest.json', {
            'selected': 7, 'model': annotation.MODEL, 'agent_sha256': 'synthetic',
            'selection_sha256': annotation.sha(sample / 'selection50000.jsonl'),
            'new_selection_sha256': annotation.sha(sample / 'new_annotation_selection.jsonl'),
            'reused_labels_sha256': annotation.sha(sample / 'reused_labels.jsonl'),
            'batch_sha256': {p.name: annotation.sha(p) for p in (sample / 'batches').glob('*.json')}})
        old = root / 'data/raw/pfo/training2019'
        paths = ['rubert_baseline_v1_seed20261107/validation.jsonl',
                 'rubert_baseline_v1_seed20261107/test.jsonl',
                 'rubert_control1000_seed20261112/selection.jsonl']
        mapping = {r['id']: r['near_group_id'] for r in rows}
        for n, relative in enumerate(paths, 1):
            path = old / relative; path.parent.mkdir(parents=True, exist_ok=True)
            annotation.write_jsonl(path, [{'group_id': 99, 'post_id': n}])
            mapping[f'VK:99:{n}'] = f'protected{n}'
        annotation.write_json(sample / 'full_corpus_group_membership.json', mapping)
        return sample

    def test_only_unsubmitted_and_explicit_transport_batch_are_sent(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = self.fixture(Path(directory)); destination = sample / 'continuation_v1'
            frozen = finish.prepare_continuation(sample, destination, 3)
            self.assertEqual(frozen['previously_unsubmitted_inputs'], 2)
            self.assertEqual(frozen['explicit_transport_retry_inputs'], 1)
            self.assertEqual(frozen['new_llm_inputs'], 3)
            self.assertEqual(frozen['accepted_labels_retried'], 0)
            self.assertEqual(frozen['schema_rejected_inputs_retried'], 0)
            rows = annotation.read_jsonl(destination / 'new_annotation_selection.jsonl')
            self.assertEqual({r['id'] for r in rows}, {'VK:1:4', 'VK:1:5', 'VK:1:6'})
            with self.assertRaises(AssertionError):
                finish.prepare_continuation(sample, destination, 3)

    def test_accepted_or_schema_batch_cannot_be_authorized_as_transport_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = self.fixture(Path(directory))
            for n in [1, 2]:
                with self.assertRaises(AssertionError):
                    finish.prepare_continuation(sample, sample / f'bad{n}', n)

    def test_finish_event_for_partial_followup_does_not_mean_full_batch_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = self.fixture(Path(directory))
            events = [
                {'type': 'step_start', 'part': {'messageID': 'first'}},
                {'type': 'text', 'part': {'messageID': 'first', 'text': '{"items":['}},
                {'type': 'error', 'error': {'type': 'provider.transport'}},
                {'type': 'step_start', 'part': {'messageID': 'followup'}},
                {'type': 'text', 'part': {'messageID': 'followup',
                                         'text': json.dumps({'items': [label('unrelated-subset-id')]})}},
                {'type': 'step_finish', 'part': {'messageID': 'followup', 'reason': 'stop'}}]
            annotation.write_jsonl(sample / 'luna_low_028r2/batches/0003/events.jsonl', events)
            self.assertFalse(finish.has_complete_valid_response(events, ['VK:1:4']))
            frozen = finish.prepare_continuation(sample, sample / 'continuation_v1', 3)
            self.assertEqual(frozen['explicit_transport_retry_inputs'], 1)

    def test_full_valid_answer_with_transport_error_is_not_resent(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = self.fixture(Path(directory))
            events = [{'type': 'error', 'error': {'type': 'provider.transport'}},
                      {'type': 'text', 'part': {'messageID': 'complete',
                                               'text': json.dumps({'items': [label('VK:1:4')]})}},
                      {'type': 'step_finish', 'part': {'messageID': 'complete', 'reason': 'stop'}}]
            annotation.write_jsonl(sample / 'luna_low_028r2/batches/0003/events.jsonl', events)
            with self.assertRaises(AssertionError):
                finish.prepare_continuation(sample, sample / 'continuation_v1', 3)

    def test_merge_preserves_old_files_splits_and_label_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); sample = self.fixture(root); destination = sample / 'continuation_v1'
            frozen = finish.prepare_continuation(sample, destination, 3)
            original_hash = annotation.sha(sample / 'luna_low_028r2/predictions.jsonl')
            (destination / 'luna_low_028r2').mkdir()
            annotation.write_jsonl(destination / 'luna_low_028r2/predictions.jsonl', [
                {'batch': 1, **label('VK:1:4')}, {'batch': 2, **label('VK:1:5', [1, 3])},
                {'batch': 2, **label('VK:1:6')}])
            with patch.object(finish, 'ROOT', root):
                dataset, manifest = finish.merge_dataset(sample, destination, frozen)
            self.assertEqual(manifest['accepted'], 6)
            self.assertEqual(manifest['missing'], 1)
            self.assertEqual(manifest['support']['train']['A'], 3)
            self.assertEqual(annotation.sha(sample / 'luna_low_028r2/predictions.jsonl'), original_hash)
            self.assertTrue(json.loads((sample / 'dataset/manifest.json').read_text())['old_partial'])
            test = annotation.read_jsonl(dataset / 'test.jsonl')
            self.assertEqual([r['id'] for r in test], ['VK:1:4'])
            self.assertEqual(test[0]['provenance']['kind'], 'explicit_continuation_luna_low_028r2')
            self.assertEqual(json.loads((destination / 'missing_label_ids.json').read_text()), ['VK:1:3'])

    def test_merge_rejects_duplicate_accepted_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); sample = self.fixture(root); destination = sample / 'continuation_v1'
            frozen = finish.prepare_continuation(sample, destination, 3)
            (destination / 'luna_low_028r2').mkdir()
            annotation.write_jsonl(destination / 'luna_low_028r2/predictions.jsonl', [{'batch': 1, **label('VK:1:1')}])
            with patch.object(finish, 'ROOT', root), self.assertRaises(AssertionError):
                finish.merge_dataset(sample, destination, frozen)

    def test_training_allowlist_and_embedded_remote_scripts_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory); dataset = destination / 'dataset'; dataset.mkdir()
            annotation.write_json(dataset / 'manifest.json', {'synthetic': True})
            code = {}
            for name in finish.MODEL_FILES:
                path = destination / 'source_snapshot' / name; path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('# synthetic source\n'); code[name] = annotation.sha(path)
            scripts = []

            def fake_remote(script, **kwargs):
                compile(script, '<remote>', 'exec')
                scripts.append(script)
                return {'status': 'deployed_and_verified'} if len(scripts) == 1 else {'status': 'completed'}

            def fake_wait(command, **kwargs):
                script = kwargs['input'].decode()
                self.assertIn('--tasks A B --balance-topics', script)
                self.assertIn('S4U', script)
                self.assertIn('WaitOne', script)
                self.assertNotIn('Start-Sleep', script)
                return Mock(returncode=0)

            with patch.object(finish, 'remote_python', side_effect=fake_remote), \
                    patch.object(finish.subprocess, 'run', side_effect=fake_wait), \
                    patch.object(finish.subprocess, 'check_output', return_value='synthetic-commit\n'):
                result = finish.launch_training(destination, dataset, code)
            self.assertEqual(result['status'], 'waiter_finished')
            self.assertFalse(result['test_evaluation_in_training'])
            with zipfile.ZipFile(destination / 'training_deployment.zip') as archive:
                self.assertEqual(set(archive.namelist()), set(finish.MODEL_FILES) | {'dataset/manifest.json'})


if __name__ == '__main__':
    unittest.main()

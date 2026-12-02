"""Run the staged CFO research sample entirely on the Windows inference PC."""
from argparse import Namespace
from datetime import datetime, timezone
import csv
import ctypes
import json
from pathlib import Path
import subprocess
import sys

from prepare_rubert_region_extension import prepare, ROOT
from annotate_rubert_corpus import THRESHOLDS, WEIGHTS, digest
from src.publication_indicators import TOPIC_SETS


def sha(path):
    return digest(path, lambda: None)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise OSError('Cannot request Windows system-awake state')
    output = ROOT / 'results'
    output.mkdir()
    plan = read(ROOT / 'plan.json')
    sample_size = plan.get('source_years', 180)
    state = {'status': 'checking', 'started_utc': datetime.now(timezone.utc).isoformat(),
             'sample_source_years': sample_size, 'coverage_gaps': plan.get('coverage_gaps', []), 'jobs': []}
    state_path = output / 'queue.json'

    def save():
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(state_path)

    save()
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable in the scheduled task')
        state['gpu'] = torch.cuda.get_device_name(0)
        train = ROOT / 'train.jsonl'
        inventory = ROOT / 'inventory.json'
        records = read(inventory)['source_year_inventory']
        slots = {(r['region'], r['group_id'], r['year']) for r in records}
        def region_cells(job):
            return {tuple(cell) for cell in job.get('source_year_cells', [
                (gid, year) for gid in job['group_ids'] for year in range(2020, 2025)])}

        planned = {(job['region'], gid, y) for job in plan['regions'] for gid, y in region_cells(job)}
        if (len(records) != sample_size or len(planned) != sample_size or slots != planned
                or sha(train) != plan['train_sha256']):
            raise ValueError('Staged roster or frozen training split differs')
        for r in records:
            if sha(ROOT / r['raw_file']) != r['raw_sha256']:
                raise ValueError(f'Raw copy checksum differs: {r["original_raw_file"]}')
        checkpoints = Path('D:/RuBERT/outputs/multiyear50k_20261108_080740')
        models = {a: checkpoints / f'model_{a}/checkpoint_epoch_3' for a in ('A', 'B')}
        if any(sha(path / 'model.safetensors') != WEIGHTS[a] for a, path in models.items()):
            raise ValueError('Frozen checkpoint checksum differs')
        state.update(status='running', raw_copies_verified=sample_size,
                     jobs=[dict(r, status='pending') for r in plan['regions']])
        save()
        for job in state['jobs']:
            folder = output / job['slug']
            job['status'] = 'preparing'
            save()
            prepare(Namespace(inventory=inventory, region=job['region'], train=train, output=folder,
                              allow_supplements=True, expected_sources=len(job['group_ids']),
                              expected_cells=region_cells(job)))
            prep = read(folder / 'preparation.json')
            job.update(status='running', inputs=prep['retained'])
            save()
            res = folder / 'inference'
            with (folder / 'worker.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/annotate_rubert_corpus.py'),
                                '--input', str(folder / 'inputs.jsonl'), '--output', str(res),
                                '--model-a', str(models['A']), '--model-b', str(models['B']),
                                '--device', 'cuda', '--batch-size', '2'], check=True, stdout=log,
                               stderr=subprocess.STDOUT)
            result = read(res / 'status.json')
            if (result['status'], result['device'], result['processed'], result['topic_thresholds']) != (
                    'completed', 'cuda', prep['retained'], THRESHOLDS):
                raise ValueError('Unexpected inference status')
            if list(result['input_sha256'].values()) != [prep['inputs_sha256']]:
                raise ValueError('Inference used a different input')
            for name, checksum in result['output_sha256'].items():
                if sha(res / name) != checksum:
                    raise ValueError(f'Output checksum differs: {name}')
            included = 0
            with (folder / 'inputs.jsonl').open(encoding='utf-8') as inputs, (
                    res / 'predictions.jsonl').open(encoding='utf-8') as predictions:
                for left, right in zip(inputs, predictions, strict=True):
                    row, pred = json.loads(left), json.loads(right)
                    if (any(row[k] != pred[k] for k in ('id', 'group_id', 'post_id', 'year', 'source_region'))
                            or pred['A']['include'] != (pred['B'] is not None)):
                        raise ValueError('Prediction identity or A/B coverage differs')
                    included += pred['B'] is not None
            with (res / 'region_year_indicators.csv').open(encoding='utf-8', newline='') as stream:
                table = list(csv.DictReader(stream))
            by_year = {year: {gid for gid, y in region_cells(job) if y == year}
                       for year in range(2020, 2025)}
            grid = {(y, t) for y, gids in by_year.items() if gids for t in TOPIC_SETS}
            if (included != result['included'] or len(table) != len(grid)
                    or {(int(row['year']), row['topic_set']) for row in table}
                    != grid
                    or not all(row['region'] == job['region']
                               and set(json.loads(row['source_ids'])) == by_year[int(row['year'])]
                               and row['sources_complete'] == str(
                                   by_year[int(row['year'])] == set(job['group_ids']))
                               for row in table)):
                raise ValueError('Unexpected regional summary')
            job.update(status='verified', included=included, regional_rows=len(table))
            save()
        if any(sha(ROOT / r['raw_file']) != r['raw_sha256'] for r in records):
            raise ValueError('Raw copies changed during inference')
        state.update(status='completed', raw_copies_unchanged=True,
                     inputs=sum(j['inputs'] for j in state['jobs']),
                     included=sum(j['included'] for j in state['jobs']),
                     regional_rows=sum(j['regional_rows'] for j in state['jobs']))
    except Exception as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()

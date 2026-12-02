"""Verify and run a staged, offline coverage-completion inference job."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys

from annotate_rubert_corpus import WEIGHTS, THRESHOLDS, digest


def main(folder):
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise OSError('Windows did not accept the awake request')
    try:
        plan = json.loads((folder / 'plan.json').read_text(encoding='utf-8'))
        data = folder / 'inputs.jsonl'
        if digest(data, lambda: None) != plan['input_sha256']:
            raise ValueError('Input checksum differs')
        models = Path('D:/RuBERT/outputs/multiyear50k_20261108_080740')
        result = folder / 'results'
        worker = Path(__file__).with_name('annotate_rubert_corpus.py')
        subprocess.run([sys.executable, '-u', str(worker), '--input', str(data),
                        '--output', str(result), '--device', 'cuda', '--batch-size', '2',
                        '--model-a', str(models / 'model_A/checkpoint_epoch_3'),
                        '--model-b', str(models / 'model_B/checkpoint_epoch_3')], check=True)
        status = json.loads((result / 'status.json').read_text(encoding='utf-8'))
        if (status['status'] != 'completed' or status['device'] != 'cuda'
                or status['processed'] != plan['counts']['new_inputs'] or status['empty']
                or status['topic_thresholds'] != THRESHOLDS
                or list(status['input_sha256'].values()) != [plan['input_sha256']]
                or {k: m['files_sha256']['model.safetensors'] for k, m in status['models'].items()} != WEIGHTS):
            raise ValueError('Unexpected inference status')
        for name, checksum in status['output_sha256'].items():
            if digest(result / name, lambda: None) != checksum:
                raise ValueError(f'Output checksum differs: {name}')
        included = 0
        with data.open(encoding='utf-8') as stream, (result / 'predictions.jsonl').open(encoding='utf-8') as labels:
            for left, right in zip(stream, labels, strict=True):
                row, pred = json.loads(left), json.loads(right)
                if (any(row[k] != pred[k] for k in ('id', 'group_id', 'post_id', 'date', 'year', 'source_region'))
                        or type(pred['A']['include']) is not bool
                        or pred['A']['include'] != (pred['B'] is not None)):
                    raise ValueError('Prediction identity or cascade differs')
                included += pred['B'] is not None
        if included != status['included']:
            raise ValueError('Inclusion totals differ')
        with (folder / 'verified.json').open('x', encoding='utf-8') as stream:
            json.dump({'status': 'verified', 'processed': status['processed'], 'included': included,
                       'input_sha256': plan['input_sha256'], 'output_sha256': status['output_sha256']}, stream)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

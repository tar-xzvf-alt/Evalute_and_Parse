"""Offline GPU inference of frozen A/B only; no training, labels or calibration."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def main(args):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path.insert(0, str(args.project))
    import torch
    from transformers import AutoTokenizer
    from src.rubert_model import PublicationModel
    from src.rubert_dataset import ASSESSMENTS

    assert torch.cuda.is_available(), 'No CPU fallback'
    assert not args.output.exists(), 'Never overwrite or restart an existing run'
    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    assert sha(args.input) == args.input_sha256
    models = protocol['models']
    for task in ['A', 'B']:
        c = models[task + '_new']
        assert sha(Path(c['checkpoint']) / 'model.safetensors') == c['weights_sha256']
        metadata = json.loads((Path(c['checkpoint']) / 'publication_model.json').read_text(encoding='utf-8'))
        assert metadata['task'] == task
        assert metadata['metadata']['max_length'] == 512
        assert metadata['metadata']['assessments'] == ASSESSMENTS
    with args.input.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 209265 and len({r['id'] for r in rows}) == len(rows)
    assert not any({'assessment', 'topics', 'include', 'reference', 'proposed'} & set(r) for r in rows)
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    report = {
        'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'input_sha256': sha(args.input), 'protocol_sha256': sha(args.protocol),
        'rows': len(rows), 'models': models, 'topic_thresholds': protocol['thresholds_B'],
        'batch_size': args.batch_size, 'max_length': 512, 'training_performed': False,
        'threshold_fitting': False, 'llm_calls': 0, 'reference_labels_supplied': False,
        'gpu': torch.cuda.get_device_name(0), 'stages': {},
    }
    save(args.output / 'status.json', report)
    chosen = []
    try:
        for task in ['A', 'B']:
            config = models[task + '_new']
            tokenizer = AutoTokenizer.from_pretrained(config['checkpoint'], local_files_only=True, trust_remote_code=False)
            model = PublicationModel.load(config['checkpoint']).eval().to('cuda')
            current = rows if task == 'A' else chosen
            stage_started = time.perf_counter()
            temporary = args.output / (task + '_predictions.partial.jsonl')
            included = 0
            truncated = 0
            with temporary.open('x', encoding='utf-8') as output, torch.inference_mode():
                for offset in range(0, len(current), args.batch_size):
                    batch = current[offset:offset + args.batch_size]
                    encoded = tokenizer([r['source_region'] for r in batch], [r['text'] for r in batch],
                                        padding=True, truncation='only_second', max_length=512, return_tensors='pt')
                    logits = model(**{k: v.to('cuda') for k, v in encoded.items()})
                    assert all(torch.isfinite(v).all() for v in logits.values())
                    if task == 'A':
                        values = logits['inclusion'].softmax(-1).cpu().tolist()
                        lengths = tokenizer([r['source_region'] for r in batch], [r['text'] for r in batch],
                                            truncation=False, padding=False, verbose=False)['input_ids']
                        for row, values_row, tokens in zip(batch, values, lengths):
                            keep = values_row[1] > values_row[0]
                            result = {'id': row['id'], 'include': keep, 'probability_include': values_row[1],
                                      'token_length': len(tokens), 'truncated': len(tokens) > 512}
                            truncated += result['truncated']
                            if keep:
                                chosen.append(row)
                                included += 1
                            output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    else:
                        assessments = logits['assessment'].softmax(-1).cpu().tolist()
                        topics = logits['topics'].sigmoid().cpu().tolist()
                        for row, a, t in zip(batch, assessments, topics):
                            result = {'id': row['id'], 'assessment': ASSESSMENTS[max(range(4), key=lambda i: a[i])],
                                      'assessment_probabilities': a, 'topic_probabilities': t,
                                      'topics': [k for k, p in enumerate(t, 1) if p >= protocol['thresholds_B'][k - 1]]}
                            output.write(json.dumps(result, ensure_ascii=False) + '\n')
                    if offset % 2000 == 0:
                        output.flush()
                        print(json.dumps({'task': task, 'processed': min(offset + args.batch_size, len(current)),
                                          'total': len(current)}), flush=True)
            torch.cuda.synchronize()
            final = args.output / (task + '_predictions.jsonl')
            temporary.replace(final)
            report['stages'][task] = {'rows': len(current), 'seconds': time.perf_counter() - stage_started,
                                      'sha256': sha(final)}
            if task == 'A':
                report.update(A_included=included, truncated=truncated)
            save(args.output / 'status.json', report)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        report.update(status='completed', seconds=time.perf_counter() - started,
                      completed_utc=datetime.now(timezone.utc).isoformat())
        save(args.output / 'status.json', report)
        print(json.dumps(report), flush=True)
    except BaseException:
        report.update(status='failed', error=traceback.format_exc(), seconds=time.perf_counter() - started)
        save(args.output / 'status.json', report)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--input-sha256', required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--event-name')
    args = parser.parse_args()
    assert args.batch_size > 0
    if os.name == 'nt':
        import ctypes
        # Temporary process-scoped sleep inhibition; cleared on exit.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main(args)
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if args.event_name:
            import ctypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.OpenEventW.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_wchar_p]
            kernel.OpenEventW.restype = ctypes.c_void_p
            kernel.SetEvent.argtypes = [ctypes.c_void_p]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenEventW(2, False, args.event_name)
            if handle:
                kernel.SetEvent(handle)
                kernel.CloseHandle(handle)

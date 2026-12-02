"""Offline application of the frozen A/B models to local VK JSONL files."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.publication_indicators import ASSESSMENTS, TOPIC_SETS, regional_indicators, source_indicators

WEIGHTS = {
    'A': '0fdbb34fbc59465d9e3c234b8f1962b83794e205870fb403c0fae8ee72ffa4ee',
    'B': '324a629c25562ee3e1412b07dbea97ad279f521a29830c1d13704b8abc753d92',
}
THRESHOLDS = [.9, .8, .7, .65, .55, .75, .7, .65]


class Cancelled(Exception):
    pass


def digest(path, cancel):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            cancel()
            sha.update(block)
    return sha.hexdigest()


def corpus(paths, fallback, cancel):
    seen, source_regions = set(), {}
    for path in paths:
        with path.open(encoding='utf-8-sig') as stream:
            for line_no, line in enumerate(stream, 1):
                cancel()
                try:
                    row = json.loads(line)
                    gid, pid, date = (row[k] for k in ('group_id', 'post_id', 'date'))
                    if any(type(x) is not int for x in (gid, pid, date)) or min(gid, pid) < 1:
                        raise ValueError('ожидаются числовые ID VK и дата Unix UTC')
                    identity = f'VK:{gid}:{pid}'
                    if identity in seen or row.get('id', identity) != identity:
                        raise ValueError(f'повтор или неверный ID: {identity}')
                    text = row['text']
                    region = (row.get('source_region') or fallback).strip()
                    if not isinstance(text, str) or not region or len(region) > 150:
                        raise ValueError('нужны текст и регион источника (до 150 символов)')
                    if source_regions.setdefault(gid, region) != region:
                        raise ValueError(f'у источника {gid} указаны разные регионы')
                    year = datetime.fromtimestamp(date, timezone.utc).year
                    if row.get('year', year) != year:
                        raise ValueError('год не соответствует UTC-дате')
                    seen.add(identity)
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError) as error:
                    raise ValueError(f'{path.name}, строка {line_no}: {error}') from error
                yield dict(id=identity, group_id=gid, post_id=pid, date=date, year=year,
                           source_region=region, text=text, input_file=str(path), input_line=line_no)


def predictor(checkpoints, device, cancel):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    try:
        import torch
        from transformers import AutoTokenizer
        from src.rubert_model import PublicationModel
    except ImportError as error:
        raise RuntimeError('В выбранном Python нужны PyTorch, Transformers и safetensors') from error
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна; выберите CPU или Python с рабочей CUDA')
    if device == 'cpu':
        threads = int(os.environ.get('PARSEVK_RUBERT_CPU_THREADS', '4'))
        if not 1 <= threads <= 32:
            raise ValueError('PARSEVK_RUBERT_CPU_THREADS: от 1 до 32')
        torch.set_num_threads(min(threads, os.cpu_count() or 1))
    engines, fingerprints = {}, {}
    for task, directory in checkpoints.items():
        cancel()
        weights = digest(directory / 'model.safetensors', cancel)
        if weights != WEIGHTS[task]:
            raise ValueError(f'Веса модели {task} не совпадают с зафиксированным чекпойнтом')
        config = json.loads((directory / 'publication_model.json').read_text(encoding='utf-8'))
        if config['task'] != task or config['metadata']['max_length'] != 512:
            raise ValueError(f'Несовместимый чекпойнт {task}')
        fingerprints[task] = {
            'checkpoint': str(directory),
            'files_sha256': {p.name: (weights if p.name == 'model.safetensors' else digest(p, cancel))
                             for p in sorted(directory.iterdir()) if p.is_file()
                             and (p.suffix in {'.json', '.txt'} or p.name == 'model.safetensors')},
        }
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        engines[task] = tokenizer, PublicationModel.load(directory).eval().to(device)

    @torch.inference_mode()
    def classify(task, batch):
        tokenizer, model = engines[task]
        first, second = [r['source_region'] for r in batch], [r['text'] for r in batch]
        ids = tokenizer(first, second, truncation='only_second', max_length=512,
                        padding=True, return_tensors='pt')
        result = model(**{k: v.to(device) for k, v in ids.items()})
        if not all(torch.isfinite(v).all().item() for v in result.values()):
            raise ValueError('Модель вернула нечисловой результат')
        if task == 'A':
            lengths = tokenizer(first, second, truncation=False, verbose=False)['input_ids']
            return [dict(include=p[1] > p[0], probability_include=p[1], truncated=len(tokens) > 512)
                    for p, tokens in zip(result['inclusion'].softmax(-1).tolist(), lengths)]
        return [dict(assessment=ASSESSMENTS[max(range(4), key=a.__getitem__)],
                     topics=[i for i, (p, cut) in enumerate(zip(t, THRESHOLDS), 1) if p >= cut],
                     assessment_probabilities=a, topic_probabilities=t)
                for a, t in zip(result['assessment'].softmax(-1).tolist(),
                                result['topics'].sigmoid().tolist())]

    return classify, fingerprints


def process(args, load_predictor=predictor):
    output = args.output.resolve()
    output.mkdir()
    state = {'status': 'preparing', 'processed': 0, 'included': 0, 'empty': 0,
             'device': args.device, 'batch_size': args.batch_size, 'topic_thresholds': THRESHOLDS,
             'scope': 'selected_files_observed_sources_not_verified_full_corpus',
             'train_family_exclusion': False, 'region_for_missing_input_metadata': args.region,
             'started_utc': datetime.now(timezone.utc).isoformat()}

    def save():
        temporary = output / 'status.tmp'
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(output / 'status.json')

    def cancel():
        if (output / 'cancel.request').exists():
            raise Cancelled

    save()
    try:
        paths = [p.resolve() for p in args.input]
        if len(set(paths)) != len(paths):
            raise ValueError('Один файл выбран более одного раза')
        state['input_sha256'] = {str(p): digest(p, cancel) for p in paths}
        state['total'] = sum(1 for _ in corpus(paths, args.region, cancel))
        if not state['total']:
            raise ValueError('Корпус пуст')
        save()
        classify, state['models'] = load_predictor({'A': args.model_a, 'B': args.model_b}, args.device, cancel)
        cancel()
        state['status'] = 'running'
        save()
        units, expected = defaultdict(dict), defaultdict(set)
        from itertools import islice
        feed = corpus(paths, args.region, cancel)
        partial = output / 'predictions.partial.jsonl'
        last_update = time.monotonic()
        with partial.open('x', encoding='utf-8') as stream:
            while batch := list(islice(feed, args.batch_size)):
                cancel()
                usable = [r for r in batch if r['text'].strip()]
                a = classify('A', usable) if usable else []
                if len(a) != len(usable):
                    raise ValueError('Неполный пакет модели A')
                chosen = [r for r, decision in zip(usable, a) if decision['include']]
                b = classify('B', chosen) if chosen else []
                if len(b) != len(chosen):
                    raise ValueError('Неполный пакет модели B')
                decisions_a = {r['id']: p for r, p in zip(usable, a)}
                decisions_b = {r['id']: p for r, p in zip(chosen, b)}
                for row in batch:
                    key = row['id']
                    region, gid, year = (row[k] for k in ('source_region', 'group_id', 'year'))
                    expected[region].add(gid)
                    record = {k: v for k, v in row.items() if k != 'text'}
                    pa, pb = decisions_a.get(key), decisions_b.get(key)
                    record.update(status='empty_text' if pa is None else 'annotated', A=pa, B=pb)
                    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    if pa is not None:
                        normalized = ' '.join(row['text'].casefold().split())
                        h = hashlib.sha256(normalized.encode()).digest()
                        rank = row['date'], row['post_id']
                        selected = units[region, year, gid]
                        if h not in selected or rank < selected[h][0]:
                            selected[h] = rank, {'id': key, 'include': pa['include'],
                                                 'truncated': pa['truncated'],
                                                 'assessment': pb['assessment'] if pb else None,
                                                 'topics': pb['topics'] if pb else []}
                state['processed'] += len(batch)
                state['included'] += len(chosen)
                state['empty'] += len(batch) - len(usable)
                if time.monotonic() - last_update >= 0.5:
                    stream.flush()
                    save()
                    last_update = time.monotonic()
        cancel()
        state['status'] = 'aggregating'
        save()
        source_rows = defaultdict(list)
        for (region, year, gid), group in sorted(units.items()):
            cancel()
            for row in source_indicators([value for _, value in group.values()]):
                source_rows[region, year, row['topic_set']].append(dict(row, group_id=gid))
        values = []
        for (region, year, topic), rows in sorted(source_rows.items()):
            cancel()
            values.append(dict(regional_indicators(rows, expected[region]),
                               region=region, year=year, topic_set=topic))
        if not values:
            raise ValueError('В корпусе нет непустых текстов')
        if state['processed'] != state['total']:
            raise ValueError('Число обработанных строк не совпало с проверенным входом')
        table = output / 'region_year_indicators.partial.csv'
        with table.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
        if any(digest(Path(path), cancel) != sha for path, sha in state['input_sha256'].items()):
            raise ValueError('Входной файл изменился во время обработки')
        state['output_sha256'] = {'predictions.jsonl': digest(partial, cancel),
                                  'region_year_indicators.csv': digest(table, cancel)}
        state['regional_rows'] = len(values)
        cancel()
        partial.rename(output / 'predictions.jsonl')
        table.rename(output / 'region_year_indicators.csv')
        state['status'] = 'completed'
    except (Cancelled, KeyboardInterrupt):
        state['status'] = 'cancelled'
    except Exception as error:
        state.update(status='failed', error=str(error))
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
    return 0 if state['status'] == 'completed' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-a', type=Path, required=True)
    parser.add_argument('--model-b', type=Path, required=True)
    parser.add_argument('--region', default='')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, choices=range(1, 33), default=2, metavar='1–32')
    sys.exit(process(parser.parse_args()))

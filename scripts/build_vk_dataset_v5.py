"""Extend the verified v4 snapshot with the four later annotated source-years."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_unified_vk_dataset import (ROOT, THRESHOLDS, WEIGHTS, checked, lines, post_key,
                                      provenance, put, read, sha, write)

EXPECTED_ADDITIONS = {(56310843, 2020), (56310843, 2021), (75050750, 2021), (1113595, 2020)}


def additions(inference):
    plan = read(inference / 'plan.json')
    status = read(inference / 'results/status.json')
    audit = read(inference / 'verified.json')
    local = read(inference / 'local_verification.json')
    checksum = plan['input_sha256']
    if (status['status'] != 'completed' or audit['status'] != 'verified'
            or local['status'] != 'verified_locally'
            or audit['output_sha256'] != status['output_sha256']
            or audit['output_sha256'] != local['output_sha256']
            or not checksum == audit['input_sha256'] == local['input_sha256']
            or list(status['input_sha256'].values()) != [checksum]
            or status['topic_thresholds'] != THRESHOLDS
            or {k: m['files_sha256']['model.safetensors'] for k, m in status['models'].items()} != WEIGHTS):
        raise ValueError(f'Inference verification differs: {inference}')
    inputs = checked(inference / 'inputs.jsonl', checksum)
    predictions = checked(inference / 'results/predictions.jsonl', audit['output_sha256']['predictions.jsonl'])
    by_source = {}
    included = 0
    identity = ('id', 'group_id', 'post_id', 'date', 'year', 'source_region')
    for row, pred in zip(lines(inputs), lines(predictions), strict=True):
        key = pred['group_id'], pred['year']
        bucket = by_source.setdefault(key, {})
        post = post_key(pred)
        if (any(row[k] != pred[k] for k in identity) or post != pred['id'] or post in bucket
                or type(pred['A']['include']) is not bool or pred['A']['include'] != (pred['B'] is not None)):
            raise ValueError(f'Invalid prediction: {post}')
        bucket[post] = pred
        included += pred['A']['include']
    processed = sum(map(len, by_source.values()))
    if (not processed == audit['processed'] == status['processed'] == plan['counts']['new_inputs']
            or not included == audit['included'] == status['included']):
        raise ValueError(f'Inference counts differ: {inference}')
    for source in plan['sources']:
        preds = by_source.pop((source['group_id'], source['year']))
        yield source, preds
    if by_source:
        raise ValueError(f'Predictions lack a source: {inference}')


def append_source(folder, entry, source, predictions):
    group_id, year, region = (source[k] for k in ('group_id', 'year', 'region'))
    passport = checked(ROOT / source['passport'], source['passport_sha256'])
    doc = read(passport)
    group, = doc['groups']
    raw = checked(ROOT / source['raw'], source['raw_sha256'])
    if (doc['status'] != 'complete' or group['status'] != 'complete'
            or (group['id'], doc['year'], group['raw_file']) != (group_id, year, raw.name)):
        raise ValueError(f'Collection passport differs: {passport}')
    rel = f'raw/vk_{group_id}.jsonl'
    shutil.copyfile(raw, folder / rel)
    months, seen = Counter(), set()
    b_rows = nonempty = 0
    labels = entry['labeled']
    with (folder / labels['path']).open('a', encoding='utf-8', newline='\n') as stream:
        for row in lines(checked(folder / rel, source['raw_sha256'])):
            pid = post_key(row)
            date = datetime.fromtimestamp(row['date'], timezone.utc)
            if pid in seen or row['group_id'] != group_id or date.year != year:
                raise ValueError(f'Invalid source row: {pid}')
            seen.add(pid)
            months[date.month] += 1
            if row['text'].strip():
                pred = predictions.pop(pid)
                if (pred['date'], pred['source_region']) != (row['date'], region):
                    raise ValueError(f'Prediction does not match source row: {pid}')
                nonempty += 1
                b_rows += pred['A']['include']
                put(stream, pred)
    if predictions or (len(seen), nonempty) != (source['records'], source['nonempty']):
        raise ValueError(f'Source counts differ: {raw}')
    layer = 'mixed_city_wall' if group_id == 1113595 else 'december_editorial_addition'
    entry['raw'].append(dict(path=rel, group_id=group_id, name=group['name'], records=len(seen),
                             nonempty=nonempty, sha256=source['raw_sha256'], original_path=source['raw'],
                             original_manifest=provenance(passport), source_url=source['source_url'],
                             collection_status='complete_locally_verified', layer=layer,
                             monthly_counts=[months[m] for m in range(1, 13)]))
    labels['sha256'] = sha(folder / labels['path'])
    labels['a_rows'] += nonempty
    labels['b_rows'] += b_rows
    labels['a_rows_by_source'][str(group_id)] = nonempty
    return Counter(source_years=1, raw_records=len(seen), nonempty=nonempty, a_rows=nonempty, b_rows=b_rows)


def build(previous, inferences, output):
    if output.exists():
        raise FileExistsError(output)
    previous_manifest = previous / 'manifest.json'
    index = read(previous_manifest)
    if index['release'] != 'v4':
        raise ValueError('Expected v4 as the base snapshot')
    jobs = {}
    for inference in inferences:
        for source, predictions in additions(inference):
            key = source['district'], source['region'], source['year']
            if key in jobs:
                raise ValueError(f'Repeated addition: {key}')
            jobs[key] = source, predictions
    gaps = {(g['district'], g['region'], g['year']) for g in index['missing_second_sources']}
    if jobs.keys() != gaps or {(s['group_id'], s['year']) for s, _ in jobs.values()} != EXPECTED_ADDITIONS:
        raise ValueError('Additions must cover the four open source slots')
    with TemporaryDirectory(prefix=output.name + '.partial-', dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        totals = Counter()
        for district, data in index['districts'].items():
            additional = Counter()
            for region, years in data['regions'].items():
                for item in years:
                    rel = Path(item['manifest'])
                    base = checked(previous / rel, item['sha256'])
                    entry = read(base)
                    folder = stage / rel.parent
                    shutil.copytree(base.parent, folder)
                    key = district, region, item['year']
                    if key not in jobs:
                        continue
                    source, predictions = jobs[key]
                    if len(entry['raw']) != 1 or source['group_id'] == entry['raw'][0]['group_id']:
                        raise ValueError(f'Not a distinct second source: {key}')
                    checked(folder / entry['labeled']['path'], entry['labeled']['sha256'])
                    additional.update(append_source(folder, entry, source, predictions))
                    (stage / rel).unlink()
                    write(stage / rel, entry)
                    item['sha256'] = sha(stage / rel)
            counts = Counter(data['counts']) + additional
            data['counts'] = dict(counts)
            totals.update(counts)
        if totals['source_years'] != 850:
            raise ValueError('Unexpected source-year count')
        index.update(release='v5', previous_dataset=provenance(previous_manifest), missing_second_sources=[],
                     mixed_city_wall_source_years=[dict(district='yufo', region='Республика Адыгея',
                                                        year=2020, group_id=1113595)],
                     supplementary_inference=[{name: provenance(inference / name) for name in (
                         'plan.json', 'verified.json', 'local_verification.json', 'results/status.json',
                         'results/predictions.jsonl')} for inference in inferences])
        write(stage / 'manifest.json', index)
        stage.rename(output)
    print(dict(totals), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--inference', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.previous.resolve(), [p.resolve() for p in args.inference], args.output.resolve())

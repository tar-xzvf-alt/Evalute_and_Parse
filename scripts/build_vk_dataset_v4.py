"""Publish the full-post A/B corpus without changing the prior snapshot."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import shutil
import tempfile
from pathlib import Path

from build_unified_vk_dataset import ROOT, RAW, THRESHOLDS, WEIGHTS, checked, lines, post_key, provenance, put, read, sha, write
from prepare_vk_unlabelled import PASSES


def build(previous, inference, output):
    if output.exists():
        raise FileExistsError(output)
    old_index_path = previous / 'manifest.json'
    index = read(old_index_path)
    plan = read(inference / 'plan.json')
    status = read(inference / 'status.json')
    audit = read(inference / 'verified.json')
    checked(old_index_path, plan['dataset_sha256'])
    predictions = checked(inference / 'predictions.jsonl', audit['output_sha256']['predictions.jsonl'])
    if (status['status'] != 'completed' or audit['status'] != 'verified'
            or status['processed'] != audit['processed'] or status['included'] != audit['included']
            or plan['counts']['new_inputs'] != audit['processed']
            or audit['output_sha256'] != status['output_sha256']
            or list(status['input_sha256'].values()) != [plan['input_sha256']]
            or audit['input_sha256'] != plan['input_sha256'] or status['topic_thresholds'] != THRESHOLDS
            or {k: m['files_sha256']['model.safetensors'] for k, m in status['models'].items()} != WEIGHTS):
        raise ValueError('Windows inference provenance differs')
    pending = defaultdict(dict)
    for row in lines(predictions):
        bucket = pending[row['group_id'], row['year']]
        key = post_key(row)
        if key != row['id'] or key in bucket:
            raise ValueError(f'Invalid or repeated new prediction: {key}')
        bucket[key] = row
    stage = Path(tempfile.mkdtemp(prefix=output.name + '.partial-', dir=output.parent))
    entries, slugs, old_folders, source_paths = {}, {}, {}, {}
    for d, data in index['districts'].items():
        for region, years in data['regions'].items():
            for record in years:
                path = checked(previous / record['manifest'], record['sha256'])
                entry = read(path)
                key = d, region, entry['year']
                entries[key] = entry
                old_folders[key] = path.parent
                slugs[d, region] = Path(entry['folder']).parent.name
                for source in entry['raw']:
                    source_paths[key, source['group_id']] = path.parent / source['path']
    added = Counter()
    for suffix, gids in PASSES.items():
        directory = RAW / f'vk_coverage_gaps_20261201{suffix}' / 'collection'
        for job in read(directory / 'queue.json')['jobs']:
            gid = job['group_id']
            if job['status'] != 'complete' or (gids is not None and gid not in gids):
                continue
            d, region, year = (job[k] for k in ('district', 'region', 'year'))
            key = d, region, year
            if (key, gid) in source_paths:
                raise ValueError(f'Duplicate source-year: {key}, {gid}')
            slug = slugs.setdefault((d, region), f'region_{gid}')
            entry = entries.setdefault(key, {'district': d, 'region': region, 'year': year,
                                            'target_source_count': 2, 'folder': f'{d}/{slug}/{year}',
                                            'raw': [], 'labeled': {}})
            path = directory / job['manifest']
            doc = read(checked(path, job['sha256'][path.name]))
            if doc['status'] != 'complete' or doc['year'] != year or doc['groups'][0]['id'] != gid:
                raise ValueError(f'Collection passport differs: {path}')
            filename = doc['groups'][0]['raw_file']
            source_paths[key, gid] = path.parent / filename
            entry['raw'].append({'path': f'raw/vk_{gid}.jsonl', 'group_id': gid, 'name': job['name'],
                                 'records': job['records'], 'nonempty': job['nonempty'],
                                 'sha256': job['sha256'][filename],
                                 'original_path': source_paths[key, gid].relative_to(ROOT).as_posix(),
                                 'original_manifest': provenance(path), 'collection_status': 'complete_locally_verified',
                                 'layer': 'december_coverage'})
            added.update(source_years=1, raw_records=job['records'], nonempty=job['nonempty'])
    if (added['source_years'], added['nonempty']) != (44, plan['additions']['nonempty']):
        raise ValueError('December collection selection differs')
    totals, regions, remaining = defaultdict(Counter), defaultdict(lambda: defaultdict(list)), []
    supplement_count = supplement_b = 0
    for key, entry in sorted(entries.items()):
        d, region, year = key
        folder = stage / entry['folder']
        (folder / 'raw').mkdir(parents=True)
        (folder / 'labeled').mkdir()
        old = entry['labeled']
        pred_path = folder / 'labeled/rubert_ab.jsonl'
        existing = {}
        if old:
            prior_path = checked(old_folders[key] / old['path'], old['sha256'])
            for row in lines(prior_path):
                pid = post_key(row)
                if row['id'] != pid or pid in existing:
                    raise ValueError(f'Invalid previous prediction: {pid}')
                existing[pid] = row
            if len(existing) != old['a_rows']:
                raise ValueError(f'Previous prediction count differs: {key}')
            membership = old.get('unit_membership')
            if membership:
                path = membership['path']
                shutil.copyfile(checked(old_folders[key] / path, membership['sha256']), folder / path)
        a_count = b_count = 0
        by_source = {}
        with pred_path.open('x', encoding='utf-8', newline='\n') as stream:
            for source in entry['raw']:
                gid = source['group_id']
                path = source_paths[key, gid]
                checksum = source['sha256']
                if plan['source_sha256'].get(path.relative_to(ROOT).as_posix()) != checksum:
                    raise ValueError(f'Source differs from inference input plan: {path}')
                raw = folder / source['path']
                shutil.copyfile(path, raw)
                checked(raw, checksum)
                supplement = pending.pop((gid, year), {})
                seen = set()
                months = Counter()
                nonempty = 0
                for row in lines(raw):
                    ident = post_key(row)
                    date = datetime.fromtimestamp(row['date'], timezone.utc)
                    if row['group_id'] != gid or date.year != year or ident in seen:
                        raise ValueError(f'Invalid or repeated raw row: {ident}')
                    seen.add(ident)
                    months[date.month] += 1
                    if not row['text'].strip():
                        continue
                    nonempty += 1
                    prior = existing.pop(ident, None)
                    new = supplement.pop(ident, None)
                    if (prior is None) == (new is None):
                        raise ValueError(f'Missing or repeated prediction: {ident}')
                    pred = prior if prior is not None else new
                    included = pred['A']['include']
                    if (type(included) is not bool or included != (pred['B'] is not None)
                            or (pred['source_region'], pred['year'], pred['date']) != (region, year, row['date'])):
                        raise ValueError(f'Prediction does not match raw row: {ident}')
                    put(stream, pred)
                    a_count += 1
                    b_count += included
                    if new is not None:
                        supplement_count += 1
                        supplement_b += included
                if supplement or (len(seen), nonempty) != (source['records'], source['nonempty']):
                    raise ValueError(f'Source-year accounting differs: {gid}/{year}')
                source['monthly_counts'] = [months[m] for m in range(1, 13)]
                by_source[str(gid)] = nonempty
        if existing:
            raise ValueError(f'Unmatched previous predictions: {key}')
        entry['labeled'] = {**old, 'path': 'labeled/rubert_ab.jsonl', 'sha256': sha(pred_path),
                            'a_rows': a_count, 'b_rows': b_count, 'a_rows_by_source': by_source,
                            'scope': 'all_nonempty_raw_posts'}
        entry['labeled'].pop('unprocessed_group_ids', None)
        if len(entry['raw']) < entry['target_source_count']:
            remaining.append({'district': d, 'region': region, 'year': year,
                              'available_sources': len(entry['raw'])})
        manifest = folder / 'manifest.json'
        write(manifest, entry)
        regions[d][region].append({'year': year, 'manifest': manifest.relative_to(stage).as_posix(),
                                   'sha256': sha(manifest)})
        totals[d].update(source_years=len(entry['raw']), raw_records=sum(r['records'] for r in entry['raw']),
                         nonempty=sum(r['nonempty'] for r in entry['raw']), a_rows=a_count, b_rows=b_count)
    if (pending or (supplement_count, supplement_b) != (audit['processed'], audit['included'])
            or len(entries) != 425 or sum(map(len, regions.values())) != 85 or len(remaining) != 4
            or sum(v['source_years'] for v in totals.values()) != 846
            or sum(v['raw_records'] for v in totals.values()) != plan['counts']['records']
            or sum(v['a_rows'] for v in totals.values()) != plan['counts']['nonempty']):
        raise ValueError('Final coverage differs from verified plan')
    write(stage / 'manifest.json', {**index, 'release': 'v4', 'previous_dataset': provenance(old_index_path),
                                    'december_additions': dict(added), 'missing_second_sources': remaining,
                                    'label_coverage': 'One A prediction per nonempty post; B only when A includes; '
                                                      'training-linked texts can be present.',
                                    'coverage_inference': {name: provenance(inference / name) for name in (
                                        'plan.json', 'status.json', 'verified.json', 'predictions.jsonl')},
                                    'districts': {d: {'regions': r, 'counts': dict(totals[d])}
                                                  for d, r in regions.items()}})
    stage.rename(output)
    print(dict(sum(totals.values(), Counter())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'inference', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    build(args.previous.resolve(), args.inference.resolve(), args.output.resolve())

"""Stage only nonempty posts without an A prediction, from v3 and accepted additions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import re
from pathlib import Path

from build_unified_vk_dataset import ROOT, RAW, checked, lines, post_key, put, read, sha, write

PASSES = {
    '': None,
    '_followup': None,
    '_reserves': {29363831},
    '_editorial': {44271213, 58315641},
}


def cells(dataset):
    for data in read(dataset / 'manifest.json')['districts'].values():
        for years in data['regions'].values():
            for item in years:
                manifest = checked(dataset / item['manifest'], item['sha256'])
                entry = read(manifest)
                labels = entry['labeled']
                predictions = checked(manifest.parent / labels['path'], labels['sha256'])
                yield entry['district'], entry['region'], entry['year'], manifest, entry['raw'], predictions


def stage(dataset, output):
    output.mkdir()
    seen, groups = set(), {}
    source_files = {}
    counts = Counter()
    region_counts = Counter()

    def consume(stream, district, region, year, path, checksum, gid, already, expected):
        prior = groups.setdefault(gid, region)
        if prior != region:
            raise ValueError(f'Conflicting region for {gid}')
        actual = Counter()
        for row in lines(checked(path, checksum)):
            ident = post_key(row)
            if (ident in seen or row['group_id'] != gid
                    or datetime.fromtimestamp(row['date'], timezone.utc).year != year):
                raise ValueError(f'Invalid or repeated record: {ident}')
            seen.add(ident)
            actual['records'] += 1
            if row['text'].strip():
                actual['nonempty'] += 1
                if ident in already:
                    already.remove(ident)
                    actual['already_annotated'] += 1
                else:
                    put(stream, dict(row, id=ident, year=year, source_region=region))
                    actual['new_inputs'] += 1
        if (actual['records'], actual['nonempty']) != expected:
            raise ValueError(f'Unexpected counts: {path}')
        source_files[path.relative_to(ROOT).as_posix()] = checksum
        counts.update(actual)
        region_counts[district, region] += actual['new_inputs']

    path = output / 'inputs.jsonl'
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for district, region, year, manifest, sources, predictions in cells(dataset):
            already = set()
            for pred in lines(predictions):
                ident = post_key(pred)
                if ident != pred['id'] or ident in already or type(pred['A']['include']) is not bool:
                    raise ValueError(f'Invalid existing prediction: {ident}')
                already.add(ident)
            for source in sources:
                consume(stream, district, region, year, manifest.parent / source['path'],
                        source['sha256'], source['group_id'], already, (source['records'], source['nonempty']))
            if already:
                raise ValueError(f'Existing predictions without a nonempty raw row: {manifest}')
        additions = Counter()
        for suffix, gids in PASSES.items():
            root = RAW / f'vk_coverage_gaps_20261201{suffix}' / 'collection'
            queue = read(root / 'queue.json')
            for job in queue['jobs']:
                gid = job['group_id']
                if job['status'] != 'complete' or (gids is not None and gid not in gids):
                    continue
                passport = root / job['manifest']
                result = read(checked(passport, job['sha256'][passport.name]))
                raw = result['groups'][0]['raw_file']
                if result['status'] != 'complete' or not re.fullmatch(r'VK_[\d_]+\.jsonl', raw):
                    raise ValueError(f'Invalid collection passport: {passport}')
                consume(stream, job['district'], job['region'], job['year'],
                        passport.parent / raw, job['sha256'][raw], gid, set(), (job['records'], job['nonempty']))
                additions.update(source_years=1, nonempty=job['nonempty'])
        if (additions['source_years'], additions['nonempty']) != (44, 175395):
            raise ValueError('Accepted December collection differs')
    if counts['new_inputs'] != counts['nonempty'] - counts['already_annotated']:
        raise ValueError('Input accounting differs')
    write(output / 'plan.json', {
        'dataset': dataset.relative_to(ROOT).as_posix(), 'dataset_sha256': sha(dataset / 'manifest.json'),
        'input_sha256': sha(path), 'counts': dict(counts), 'additions': dict(additions),
        'by_region': [{'district': d, 'region': r, 'inputs': n} for (d, r), n in sorted(region_counts.items())],
        'source_sha256': source_files, 'train_family_exclusion': False,
        'scope': 'coverage_completion_not_independent_evaluation',
    })
    print(dict(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    stage(args.dataset.resolve(), args.output.resolve())

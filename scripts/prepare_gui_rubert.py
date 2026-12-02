"""Combine verified annual RuBERT tables without changing their rows or predictions."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.annotate_rubert_corpus import digest, WEIGHTS, THRESHOLDS
from src.news_trends import region_key
from src.publication_indicators import TOPIC_SETS


def sha(path):
    return digest(path, lambda: None)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


TABLE = 'region_year_indicators.csv'


def prepare(pilot, queue_path, output, szfo=False, cfo=False):
    sources = []
    if not (szfo or cfo):
        aggregation = pilot / 'aggregation_v1'
        initial = aggregation / TABLE
        if sha(initial) != read_json(aggregation / 'artifact_hashes.json')[TABLE]:
            raise ValueError('Original pilot table hash differs')
        sources.append((initial, 'pilot_four_regions', None, 2, {}, None))
    queue = read_json(queue_path)
    if queue['status'] != 'completed' or len(queue['jobs']) != (18 if cfo else 11 if szfo else 10):
        raise ValueError('Unexpected or incomplete GPU queue')
    if cfo and (queue['raw_copies_verified'] != 180 or not queue['raw_copies_unchanged']):
        raise ValueError('CFO input copies were not verified')
    accepted_gaps = set()
    for job in queue['jobs']:
        result = (queue_path.parent / job['slug'] / 'inference' if cfo
                  else queue_path.parent / job['id'] / 'result')
        status = read_json(result / 'status.json')
        path = result / TABLE
        if (job['status'] != 'verified' or not (cfo or job['source_hashes_unchanged'])
                or status['status'] != 'completed' or status['device'] != 'cuda'
                or status['processed'] != job['inputs'] or status['included'] != job['included']
                or status['topic_thresholds'] != THRESHOLDS
                or any(status['models'][task]['files_sha256']['model.safetensors'] != h
                       for task, h in WEIGHTS.items())
                or sha(path) != status['output_sha256'][path.name]):
            raise ValueError(f'Unverified or changed result: {job["region"]}')
        count = 1 if szfo and job['region'] == 'Ненецкий автономный округ' else 2
        if szfo and (job['selected_sources'], job['target_sources'],
                     job['two_source_design_complete']) != (count, 2, count == 2):
            raise ValueError(f'Unexpected source design for {job["region"]}')
        gaps = {}
        expected_ids = None
        if cfo:
            expected_ids = set(job['group_ids'])
            prep = read_json(result.parent / 'preparation.json')
            cells = prep['source_years']
            if (prep['region'] != job['region'] or prep['retained'] != job['inputs']
                    or list(status['input_sha256'].values()) != [prep['inputs_sha256']]
                    or len(cells) != 10 or {(r['group_id'], r['year']) for r in cells}
                    != {(gid, year) for gid in expected_ids for year in range(2020, 2025)}):
                raise ValueError(f'Unexpected CFO preparation: {job["region"]}')
            for cell in cells:
                missing = len(cell['unresolved_wall_offsets'])
                if missing:
                    if missing != 1 or cell['source_status'] != 'supplement_only':
                        raise ValueError('Unexpected accepted missing positions')
                    accepted_gaps.add((cell['group_id'], cell['year']))
                    gaps[cell['year']] = gaps.get(cell['year'], 0) + missing
        scope = 'gpu_cfo' if cfo else 'gpu_szfo' if szfo else 'gpu_region_extension'
        sources.append((path, scope, job['region'], count, gaps, expected_ids))
    if cfo and accepted_gaps != {(3212465, 2020), (54576025, 2020)}:
        raise ValueError('CFO gaps do not match the accepted sample')
    fields, combined, keys, seen_regions = None, [], set(), set()
    years_topics = {(year, topic) for year in range(2020, 2025) for topic in TOPIC_SETS}
    for path, scope, expected_region, count, gaps, expected_ids in sources:
        source_hash = sha(path)
        with path.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            if fields is None:
                fields = reader.fieldnames
            elif fields != reader.fieldnames:
                raise ValueError(f'Incompatible table: {path}')
            rows = list(reader)
        regions = {region_key(r['region']) for r in rows}
        if expected_region and regions != {region_key(expected_region)}:
            raise ValueError(f'Unexpected region in {path}')
        if seen_regions & regions:
            raise ValueError(f'Overlapping regional datasets: {path}')
        seen_regions.update(regions)
        for region in regions:
            if {(int(r['year']), r['topic_set']) for r in rows
                    if region_key(r['region']) == region} != years_topics:
                raise ValueError(f'Incomplete year/topic grid in {path}')
        for row in rows:
            key = region_key(row['region']), int(row['year']), row['topic_set']
            ids = set(json.loads(row['source_ids']))
            if (key in keys or row['sources_complete'] != 'True'
                    or int(row['source_count']) != count or int(row['expected_source_count']) != count
                    or len(ids) != count or (expected_ids is not None and ids != expected_ids)):
                raise ValueError(f'Duplicate row or incomplete sources: {key}')
            keys.add(key)
            combined.append({**row, 'dataset_scope': scope, 'source_table_sha256': source_hash,
                             **({'target_source_count': 2} if szfo else {}),
                             **({'accepted_missing_wall_positions': gaps.get(key[1], '')} if cfo else {})})
    if len(seen_regions) != (18 if cfo else 11 if szfo else 14):
        raise ValueError('Unexpected GUI region coverage')
    with output.open('x', encoding='utf-8', newline='') as stream:
        extra = (['target_source_count'] if szfo else
                 ['accepted_missing_wall_positions'] if cfo else [])
        writer = csv.DictWriter(stream, fieldnames=fields + ['dataset_scope', 'source_table_sha256'] + extra)
        writer.writeheader()
        writer.writerows(sorted(combined, key=lambda r: (region_key(r['region']), r['year'], r['topic_set'])))
    return len(seen_regions), len(combined)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    district = parser.add_mutually_exclusive_group(required=True)
    district.add_argument('--pilot', type=Path)
    district.add_argument('--szfo', action='store_true')
    district.add_argument('--cfo', action='store_true')
    for option in ('queue', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    args = parser.parse_args()
    print('Regions / rows:', prepare(args.pilot, args.queue, args.output, szfo=args.szfo, cfo=args.cfo))

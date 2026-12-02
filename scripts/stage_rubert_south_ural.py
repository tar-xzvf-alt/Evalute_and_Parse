"""Build a local inference inventory from the completed Windows collection queues."""
from collections import defaultdict
import shutil

from run_rubert_cfo_windows import ROOT, read, sha
from src.rubert_dataset import write_json

COLLECTION = ROOT.parent.parent / 'ParseVK/south-ural-20261126'
TRAIN = ROOT.parent / 'rubert_cfo_20261123_035306/bundle/train.jsonl'
TRAIN_SHA = '470592f75807a1a1867118ce67c68529965858b73b455a3135c48ac70b477a02'


def main():
    records, regions, gaps, provenance = [], [], [], {}
    for district, expected in (('south', 63), ('ural', 60)):
        directory = COLLECTION / district
        queue_path = directory / 'collection/queue.json'
        plan_path = directory / 'plan.json'
        queue, plan = read(queue_path), read(plan_path)
        if (queue['status'] not in ('completed', 'partial_source_errors')
                or sha(plan_path) != queue['plan_sha256']
                or sum(j['status'] == 'complete' for j in queue['jobs']) != expected):
            raise ValueError(f'Unexpected completed inventory: {district}')
        provenance[district] = {'queue': str(queue_path), 'sha256': sha(queue_path)}
        cells = defaultdict(list)
        for job in queue['jobs']:
            if job['status'] != 'complete':
                gaps.append({k: job[k] for k in ('district', 'region', 'group_id', 'year', 'status')})
                continue
            if not job['annual_floor_1000_met']:
                raise ValueError(f'Source below annual floor: {job["group_id"]}')
            passport = directory / 'collection' / job['manifest']
            if sha(passport) != job['sha256'][passport.name]:
                raise ValueError(f'Collection passport changed: {passport}')
            source = read(passport)['groups'][0]
            path = passport.parent / source['raw_file']
            gid, year = job['group_id'], job['year']
            cells[job['region']].append((gid, year))
            records.append({'region': job['region'], 'district': district, 'group_id': gid,
                            'year': year, 'raw_file': str(path), 'raw_sha256': job['sha256'][path.name],
                            'raw_count': job['records'], 'nonempty': job['nonempty'],
                            'status': 'complete_locally_verified'})
        for index, row in enumerate(plan['regions'], 1):
            region = row['region']
            available = sorted(cells[region])
            if len(row['selected']) < 2:
                gaps.append({'district': district, 'region': region,
                             'selected_sources': len(row['selected']), 'target_sources': 2})
            if available:
                regions.append({'district': district, 'region': region, 'slug': f'{district}_{index:02}',
                                'group_ids': sorted({gid for gid, _ in available}),
                                'source_year_cells': available, 'target_sources': 2})
    if sha(TRAIN) != TRAIN_SHA:
        raise ValueError('Frozen training set changed')
    shutil.copyfile(TRAIN, ROOT / 'train.jsonl')
    write_json(ROOT / 'inventory.json', {'source_year_inventory': records})
    write_json(ROOT / 'plan.json', {'regions': regions, 'train_sha256': TRAIN_SHA,
                                  'source_years': len(records), 'coverage_gaps': gaps,
                                  'collection_provenance': provenance})


if __name__ == '__main__':
    main()

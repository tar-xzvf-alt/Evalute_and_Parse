"""Export the frozen 2020–2024 VK sample and its existing RuBERT predictions."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.annotate_rubert_corpus import THRESHOLDS, WEIGHTS, digest

RAW = ROOT / 'data/raw'
PFO = RAW / 'pfo'
COLLECTION = RAW / 'cfo_szfo/collection_20261120_185859_207411'
PILOT = PFO / 'rubert_multiyear50k_2019_2024_v1/annual_pilot_outside_train_v1'
QUEUES = {
    'pfo': PFO / 'rubert_pfo_gpu_20261121_201832/queue.json',
    'cfo': RAW / 'cfo/rubert_cfo_20261123_035306/windows_results/queue.json',
    'szfo': RAW / 'szfo/rubert_szfo_gpu_20261122_200626/gpu_20261122_200626/queue.json',
}
YEARS = range(2020, 2025)
EXPECTED = {'pfo': (14, 140), 'cfo': (18, 180), 'szfo': (11, 105)}
TRAIN_SHA = '470592f75807a1a1867118ce67c68529965858b73b455a3135c48ac70b477a02'


def sha(path):
    return digest(path, lambda: None)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def put(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return path


def provenance(path):
    return {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)}


def inventory():
    pfo = PFO / 'full_pfo_2020_2024_collection_20261119_174506_642425/collection_state_v2.json'
    cfo_szfo = COLLECTION / 'collection_state_v5.json'
    original = [pfo, cfo_szfo]
    records = [dict(r, district='pfo') for r in read(pfo)['source_year_inventory']]
    slugs = {r['region']: Path(r['raw_file']).parent.name for r in records if r['year'] == 2020}
    for r in records:
        r['slug'] = slugs[r['region']]
    records.extend(read(cfo_szfo)['source_year_inventory'])
    for gid in (3212465, 54576025):
        previous = next(r for r in records if r['group_id'] == gid)
        folder = COLLECTION / 'supplement_2020_20261122_200244_996405'
        path = folder / f'manifest_{gid}.json'
        m = read(path)
        if (m['group_id'], m['year'], m['status'], len(m['unresolved_wall_offsets'])) != (
                gid, 2020, 'supplement_only', 1):
            raise ValueError(f'Unexpected accepted exception: {path}')
        original.append(path)
        records.append(dict(m, district='cfo', slug=previous['slug'], region=previous['region'],
                            raw_file=(folder / m['raw_file']).relative_to(ROOT).as_posix(),
                            raw_count=m['available_records'], months=m['monthly_counts'],
                            manifest=path.relative_to(ROOT).as_posix(), manifest_sha256=sha(path)))
    grouped = defaultdict(list)
    seen = set()
    for record in records:
        key = record['group_id'], record['year']
        if key in seen or record['status'] not in ('complete_locally_verified', 'supplement_only'):
            raise ValueError(f'Duplicate or ineligible source-year: {key}')
        seen.add(key)
        grouped[record['district'], record['region'], record['slug']].append(record)
    for district, (regions, units) in EXPECTED.items():
        members = [rows for key, rows in grouped.items() if key[0] == district]
        if len(members) != regions or sum(map(len, members)) != units:
            raise ValueError(f'Unexpected inventory for {district}')
        for rows in members:
            gids = {r['group_id'] for r in rows}
            expected_sources = 1 if rows[0]['region'] == 'Ненецкий автономный округ' else 2
            if len(gids) != expected_sources or {(r['group_id'], r['year']) for r in rows} != {
                    (gid, year) for gid in gids for year in YEARS}:
                raise ValueError(f'Incomplete selected source grid: {rows[0]["region"]}')
    return grouped, list(map(provenance, original))


def gpu_jobs():
    result = {}
    for district, path in QUEUES.items():
        queue = read(path)
        if queue['status'] != 'completed':
            raise ValueError(f'Unfinished GPU queue: {path}')
        for job in queue['jobs']:
            folder = path.parent / (job['slug'] if district == 'cfo' else job['id'])
            run = folder / ('inference' if district == 'cfo' else 'result')
            status_path, preparation_path = run / 'status.json', folder / 'preparation.json'
            status, prep = read(status_path), read(preparation_path)
            if (job['status'] != 'verified' or status['status'] != 'completed'
                    or status['processed'] != job['inputs'] or status['included'] != job['included']
                    or prep['retained'] != job['inputs'] or prep['region'] != job['region']
                    or prep['train_sha256'] != TRAIN_SHA
                    or list(status['input_sha256'].values()) != [prep['inputs_sha256']]
                    or status['topic_thresholds'] != THRESHOLDS
                    or {k: m['files_sha256']['model.safetensors'] for k, m in status['models'].items()} != WEIGHTS):
                raise ValueError(f'Invalid GPU provenance: {folder}')
            predictions = checked(run / 'predictions.jsonl', status['output_sha256']['predictions.jsonl'])
            key = district, job['region']
            if key in result:
                raise ValueError(f'Duplicate GPU run: {key}')
            result[key] = (predictions, job, prep, {
                'scope': 'exact_units_and_regionwise_train_family_exclusion',
                'predictions': provenance(predictions),
                'preparation': provenance(preparation_path),
                'inference_status': provenance(status_path),
                'inputs_sha256': prep['inputs_sha256'],
            })
    return result


def pilot_rows():
    prepared = read(PILOT / 'artifact_hashes.json')
    runs = PILOT / 'inference_v1'
    hashes = read(runs / 'artifact_hashes.json')
    status_path = checked(runs / 'status.json', hashes['status.json'])
    status = read(status_path)
    if (status['status'] != 'completed' or status['topic_thresholds'] != THRESHOLDS
            or {k: status['models'][f'{k}_new']['weights_sha256'] for k in WEIGHTS} != WEIGHTS):
        raise ValueError('Unexpected pilot model provenance')
    inputs = checked(PILOT / 'inputs.jsonl', status['input_sha256'])
    a_path = checked(runs / 'A_predictions.jsonl', hashes['A_predictions.jsonl'])
    b_path = checked(runs / 'B_predictions.jsonl', hashes['B_predictions.jsonl'])
    members = checked(PILOT / 'unit_membership.jsonl', prepared['unit_membership.jsonl'])
    refs = {p.name: provenance(p) for p in (inputs, a_path, b_path, members, status_path)}
    return status, refs, inputs, a_path, b_path, members


def post_key(row):
    return f'VK:{row["group_id"]}:{row["post_id"]}'


def copy_raw(staging, grouped):
    entries = {}
    for (district, region, slug), sources in grouped.items():
        for r in sorted(sources, key=lambda item: (item['year'], item['group_id'])):
            year, gid = r['year'], r['group_id']
            key = district, region, year
            folder = staging / district / slug / str(year)
            entry = entries.setdefault(key, {'district': district, 'region': region, 'year': year,
                                            'target_source_count': 2, 'raw': [], 'labeled': {}})
            raw = folder / 'raw'
            raw.mkdir(parents=True, exist_ok=True)
            (folder / 'labeled').mkdir(exist_ok=True)
            source = ROOT / r['raw_file']
            dest = raw / f'vk_{gid}.jsonl'
            if dest.exists():
                raise ValueError(f'Duplicate output: {dest}')
            shutil.copyfile(source, dest)
            checked(dest, r['raw_sha256'])
            entry['raw'].append({
                'path': dest.relative_to(folder).as_posix(), 'group_id': gid, 'name': r['name'],
                'records': r['raw_count'], 'nonempty': r['nonempty'], 'sha256': r['raw_sha256'],
                'original_path': r['raw_file'], 'original_manifest': {
                    'path': r['manifest'], 'sha256': r['manifest_sha256']},
                'collection_status': ('accepted_with_wall_gap' if r['status'] == 'supplement_only'
                                      else r['status']),
                'unresolved_wall_offsets': r.get('unresolved_wall_offsets', []),
                'monthly_counts': r['months'],
            })
            entry['folder'] = folder.relative_to(staging).as_posix()
    return entries


def raw_index(staging, region_entries):
    index = {}
    for entry in region_entries:
        for source in entry['raw']:
            path = staging / entry['folder'] / source['path']
            year = entry['year']
            first = int(datetime.fromisoformat(f'{year}-01-01T00:00:00+00:00').timestamp())
            last = int(datetime.fromisoformat(f'{year + 1}-01-01T00:00:00+00:00').timestamp())
            n, nonempty = 0, 0
            for row in lines(path):
                ident = post_key(row)
                if (row['group_id'] != source['group_id'] or not first <= row['date'] < last
                        or ident in index):
                    raise ValueError(f'Invalid raw identity or date: {path}, {ident}')
                index[ident] = (year, row['date'])
                nonempty += bool(row['text'].strip())
                n += 1
            if (n, nonempty) != (source['records'], source['nonempty']):
                raise ValueError(f'Raw counts differ: {path}')
    return index


def label_region(staging, region_entries, rows, origin, totals, members=()):
    by_year = {r['year']: r for r in region_entries}
    index = raw_index(staging, region_entries)
    counts, inclusions, membership_counts, seen = Counter(), Counter(), Counter(), set()
    with ExitStack() as stack:
        def outputs(filename):
            return {year: stack.enter_context((staging / e['folder'] / 'labeled' / filename).open(
                    'x', encoding='utf-8', newline='\n')) for year, e in by_year.items()}
        files = outputs('rubert_ab.jsonl')
        for row in rows:
            ident, year, region = row['id'], row['year'], row['source_region']
            a, b = row['A'], row['B']
            if (ident != post_key(row) or index.get(ident) != (year, row['date']) or ident in seen
                    or region != by_year[year]['region'] or type(a['include']) is not bool
                    or (b is not None) != a['include']):
                raise ValueError(f'Invalid prediction identity or cascade: {ident}')
            seen.add(ident)
            counts[year] += 1
            inclusions[year] += b is not None
            put(files[year], row)
        if sum(counts.values()) != totals[0] or sum(inclusions.values()) != totals[1]:
            raise ValueError(f'Unexpected inference totals: {origin}')
        if members:
            member_files = outputs('unit_membership.jsonl')
            represented = set()
            all_members = set()
            for row in members:
                year, rep = row['year'], row['representative_id']
                ids = row['member_ids']
                if (row['region'] != by_year[year]['region'] or rep not in ids
                        or (rep in seen) == row['excluded_train_family']
                        or any(index.get(i, (None,))[0] != year or not i.startswith(f'VK:{row["group_id"]}:')
                               or i in all_members for i in ids) or len(ids) != len(set(ids))):
                    raise ValueError(f'Invalid pilot membership: {rep}')
                all_members.update(ids)
                represented.add(rep)
                membership_counts[year] += 1
                put(member_files[year], row)
            if not seen <= represented:
                raise ValueError('Missing pilot representative membership')
    for year, entry in by_year.items():
        folder = staging / entry['folder']
        entry['labeled'] = {
            'path': 'labeled/rubert_ab.jsonl', 'sha256': sha(folder / 'labeled/rubert_ab.jsonl'),
            'a_rows': counts[year], 'b_rows': inclusions[year], 'provenance': origin,
        }
        if members:
            path = folder / 'labeled/unit_membership.jsonl'
            entry['labeled']['unit_membership'] = {
                'path': 'labeled/unit_membership.jsonl', 'sha256': sha(path),
                'rows': membership_counts[year],
            }


def accepted_recovery(folder, gid, year):
    path = folder / f'manifest_{gid}_{year}.json'
    record = read(path)
    if ((record['group_id'], record['year'], record['status']) != (gid, year, 'supplement_only')
            or record['available_records'] + len(record['unresolved_wall_offsets']) != record['period_slots']
            or not record['annual_floor_1000_met']):
        raise ValueError(f'Recovery did not finish cleanly: {path}')
    raw = checked(folder / record['raw_file'], record['raw_sha256'])
    return record, raw, path


def add_crimea(staging, entries, recovery):
    baseline = RAW / 'yufo/crimea_windows_20261126'
    queue_path = baseline / 'queue.json'
    gids = {33614857, 118979088}
    jobs = [j for j in read(queue_path)['jobs'] if j['group_id'] in gids]
    region = 'Республика Крым'
    if (len(jobs) != 10 or {(j['group_id'], j['year']) for j in jobs if j['status'] != 'complete'}
            != {(118979088, 2023), (118979088, 2024)}):
        raise ValueError('Unexpected Crimea source roster')
    records = []
    for job in jobs:
        gid, year = job['group_id'], job['year']
        if job['status'] == 'complete':
            path = baseline / job['manifest'].replace('\\', '/')
            checked(path, job['sha256'][path.name])
            raw = path.parent / read(path)['groups'][0]['raw_file']
            n, nonempty = job['records'], job['nonempty']
            checksum = job['sha256'][raw.name]
            status, gaps = 'complete_locally_verified', []
        else:
            candidate = read(recovery / f'manifest_{gid}_{year}.json')
            if candidate['status'] != 'supplement_only':
                continue
            m, raw, path = accepted_recovery(recovery, gid, year)
            n, nonempty, checksum = m['available_records'], m['nonempty'], m['raw_sha256']
            status, gaps = 'accepted_recovery', m['unresolved_wall_offsets']
        months = Counter(datetime.fromtimestamp(r['date'], timezone.utc).month for r in lines(raw))
        records.append(dict(job, raw_file=raw.relative_to(ROOT).as_posix(), raw_sha256=checksum,
                            raw_count=n, nonempty=nonempty, manifest=path.relative_to(ROOT).as_posix(),
                            manifest_sha256=sha(path), status=status, unresolved_wall_offsets=gaps,
                            months=[months[m] for m in range(1, 13)]))
    new = copy_raw(staging, {('yufo', region, 'crimea'): records})
    status_path = baseline / 'inference_status.json'
    status = read(status_path)
    if (status['status'] != 'completed' or status['topic_thresholds'] != THRESHOLDS
            or {k: m['files_sha256']['model.safetensors'] for k, m in status['models'].items()} != WEIGHTS):
        raise ValueError('Unexpected Crimea model provenance')
    preds = checked(baseline / 'inference_predictions.jsonl', status['output_sha256']['predictions.jsonl'])
    excluded_cells = {(118979088, 2023), (118979088, 2024)}

    def prediction_rows():
        for row in lines(preds):
            if (row['group_id'], row['year']) in excluded_cells:
                raise ValueError('Historical predictions unexpectedly cover a recovered source-year')
            yield row

    label_region(staging, list(new.values()), prediction_rows(), {
        'scope': 'existing_predictions_on_eight_source_years_only',
        'predictions': provenance(preds), 'inference_status': provenance(status_path),
    }, (status['processed'], status['included']))
    for year in (2023, 2024):
        entry = new['yufo', region, year]
        if any(r['group_id'] == 118979088 for r in entry['raw']):
            entry['labeled']['unprocessed_group_ids'] = [118979088]
        else:
            entry['missing_selected_group_ids'] = [118979088]
            entry['recovery_attempt'] = provenance(recovery / f'manifest_118979088_{year}.json')
    entries.update(new)
    return provenance(queue_path)


def reconcile_cfo(staging, entries, recovery):
    for region, gid in (('Калужская область', 3212465), ('Курская область', 54576025)):
        record, raw, path = accepted_recovery(recovery, gid, 2020)
        entry = entries['cfo', region, 2020]
        source = next(s for s in entry['raw'] if s['group_id'] == gid)
        dest = staging / entry['folder'] / source['path']
        existing = {post_key(r): r for r in lines(dest)}
        from_retry = {}
        start, end = (int(datetime(y, 1, 1, tzinfo=timezone.utc).timestamp()) for y in (2020, 2021))
        for row in lines(raw):
            key = post_key(row)
            if (row['group_id'] != gid or key in from_retry or not start <= row['date'] < end
                    or (key in existing and row['date'] != existing[key]['date'])):
                raise ValueError(f'Invalid recovered row: {key}')
            from_retry[key] = row
        if (len(from_retry) != record['available_records']
                or sum(bool(r['text'].strip()) for r in from_retry.values()) != record['nonempty']):
            raise ValueError(f'Recovery counts differ: {path}')
        additions = [row for key, row in from_retry.items() if key not in existing]
        now_absent = len(existing.keys() - from_retry.keys())
        source['recovery_audit'] = {
            'manifest': provenance(path), 'raw': provenance(raw), 'new_ids': len(additions),
            'earlier_ids_not_returned': now_absent, 'retry_unresolved_offsets': record['unresolved_wall_offsets'],
            'shared_ids_with_changed_text': sum(row['text'] != existing[key]['text']
                                                for key, row in from_retry.items() if key in existing),
        }
        if not now_absent:
            source['unresolved_wall_offsets'] = record['unresolved_wall_offsets']
        if additions:
            with dest.open('a', encoding='utf-8', newline='\n') as stream:
                for row in additions:
                    put(stream, row)
                    source['monthly_counts'][datetime.fromtimestamp(row['date'], timezone.utc).month - 1] += 1
            source['records'] += len(additions)
            source['nonempty'] += sum(bool(row['text'].strip()) for row in additions)
            source['sha256'] = sha(dest)
            source['collection_status'] = 'original_plus_recovered_ids'
            entry['labeled']['unprocessed_recovered_records'] = len(additions)


def build(output, recovery=None):
    if output.exists():
        raise FileExistsError(output)
    grouped, originals = inventory()
    jobs = gpu_jobs()
    pilot_status, refs, inputs, a_path, b_path, members = pilot_rows()
    pilot, membership = defaultdict(list), defaultdict(list)
    b_rows = {}
    for row in lines(b_path):
        if row['id'] in b_rows:
            raise ValueError('Duplicate pilot B prediction')
        b_rows[row['id']] = row
    for source, a in zip(lines(inputs), lines(a_path), strict=True):
        ident = source['id']
        if ident != a['id']:
            raise ValueError(f'Pilot A ordering differs: {ident}')
        b = b_rows.pop(ident, None)
        row = {k: v for k, v in source.items() if k != 'text'}
        row.update(A={k: v for k, v in a.items() if k != 'id'},
                   B={k: v for k, v in b.items() if k != 'id'} if b else None)
        pilot[source['source_region']].append(row)
    for row in lines(members):
        membership[row['region']].append(row)
    if (b_rows or len(pilot) != 4 or set(membership) != set(pilot)
            or sum(map(len, pilot.values())) != pilot_status['rows']
            or sum(r['B'] is not None for rows in pilot.values() for r in rows) != pilot_status['A_included']):
        raise ValueError('Pilot input, prediction or membership coverage differs')
    staging = output.with_name(output.name + '.partial')
    staging.mkdir(exist_ok=False)
    entries = copy_raw(staging, grouped)
    for district, region, _ in sorted(grouped):
        selected = [entries[district, region, year] for year in YEARS]
        if district == 'pfo' and region in pilot:
            rows = pilot.pop(region)
            label_region(staging, selected, rows, {
                'scope': 'four_region_pilot_exact_units_with_corpus_wide_train_family_exclusion',
                'artifacts': refs,
            }, (len(rows), sum(r['B'] is not None for r in rows)), membership.pop(region))
        else:
            path, job, prep, origin = jobs.pop((district, region))
            observed = {(r['year'], raw['group_id']): raw['sha256']
                        for r in selected for raw in r['raw']}
            if (set(observed) != {(c['year'], c['group_id']) for c in prep['source_years']}
                    or Counter(observed.values()) != Counter(prep['raw_sha256'].values())):
                raise ValueError(f'GPU preparation sourced from different raw files: {region}')
            label_region(staging, selected, lines(path), origin, (job['inputs'], job['included']))
        print(district, region, flush=True)
    if jobs or pilot or membership:
        raise ValueError('Unused inference artifacts')
    if recovery:
        reconcile_cfo(staging, entries, recovery)
        originals.append(add_crimea(staging, entries, recovery))
    districts = {}
    for district in dict.fromkeys(k[0] for k in entries):
        counts = Counter()
        regions = defaultdict(list)
        for key, entry in entries.items():
            if key[0] != district:
                continue
            folder = staging / entry['folder']
            manifest_path = folder / 'manifest.json'
            write(manifest_path, entry)
            regions[entry['region']].append({
                'year': entry['year'], 'manifest': manifest_path.relative_to(staging).as_posix(),
                'sha256': sha(manifest_path)})
            counts.update(source_years=len(entry['raw']), raw_records=sum(r['records'] for r in entry['raw']),
                          nonempty=sum(r['nonempty'] for r in entry['raw']), a_rows=entry['labeled']['a_rows'],
                          b_rows=entry['labeled']['b_rows'],
                          unresolved_wall_positions=sum(len(r['unresolved_wall_offsets']) for r in entry['raw']))
        districts[district] = {'counts': dict(counts), 'regions': dict(regions)}
    write(staging / 'manifest.json', {
        'format_version': 1, 'years': list(YEARS), 'timezone': 'UTC',
        'post_key': ['group_id', 'post_id'], 'label_origin': 'RuBERT model predictions',
        'label_coverage': 'Predictions only for prepared inputs; absence does not mean model A excluded the post.',
        'model_weights_sha256': WEIGHTS, 'topic_thresholds': THRESHOLDS,
        'raw_inventory_provenance': originals, 'districts': districts,
    })
    staging.rename(output)
    print(json.dumps({k: v['counts'] for k, v in districts.items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--recovery', type=Path, help='Checked recovery archive for Crimea and CFO')
    args = parser.parse_args()
    build(args.output.resolve(), args.recovery.resolve() if args.recovery else None)

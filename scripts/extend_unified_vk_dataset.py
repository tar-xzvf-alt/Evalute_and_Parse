"""Append audited Windows collections and missing predictions to a frozen dataset."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

from build_unified_vk_dataset import (ROOT, THRESHOLDS, WEIGHTS, checked, lines, post_key,
                                      provenance, put, raw_index, read, sha, write)

DISTRICTS = {'south': 'yufo', 'ural': 'urfo'}
REJECTED = {138310293, 188243669, 20847069, 213671682, 46179216}


def materialize(bundle, cache, filename, checksum=None):
    path = cache / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with bundle.open(filename) as stream, path.open('xb') as output:
            shutil.copyfileobj(stream, output)
    return checked(path, checksum) if checksum else path


def build(previous, transfer, prior_transfer, output):
    if output.exists():
        raise FileExistsError(output)
    index = read(previous / 'manifest.json')
    stage = Path(tempfile.mkdtemp(prefix=output.name + '.partial-', dir=output.parent))
    entries, locations = {}, {}
    for district, data in index['districts'].items():
        for region, years in data['regions'].items():
            for year in years:
                p = checked(previous / year['manifest'], year['sha256'])
                entry = read(p)
                ident = district, region, entry['year']
                entries[ident] = entry
                dest = stage / entry['folder']
                shutil.copytree(p.parent / 'raw', dest / 'raw')
                shutil.copytree(p.parent / 'labeled', dest / 'labeled')
                for raw in entry['raw']:
                    checked(dest / raw['path'], raw['sha256'])
                checked(dest / entry['labeled']['path'], entry['labeled']['sha256'])
                membership = entry['labeled'].get('unit_membership')
                if membership:
                    checked(dest / membership['path'], membership['sha256'])
                for raw in entry['raw']:
                    locations[raw['group_id'], entry['year']] = ident

    bucket = defaultdict(list)
    with ZipFile(transfer) as bundle:
        records = json.loads(bundle.read('inventory.json'))
        region_slugs = {}
        for job in records:
            gid, year = job['group_id'], job['year']
            district = DISTRICTS.get(job['district'], job['district'])
            region = job['region']
            if gid in REJECTED:
                raise ValueError('Rejected source in archive')
            key = district, region, year
            if (gid, year) in locations:
                raw = next(r for r in entries[locations[gid, year]]['raw'] if r['group_id'] == gid)
                checksum = next(value for name, value in job['sha256'].items() if name.endswith('.jsonl'))
                if locations[gid, year] != key or raw['sha256'] != checksum:
                    raise ValueError(f'Conflicting archive: {gid}/{year}')
                continue
            slug = region_slugs.setdefault((district, region), f'region_{gid}')
            entry = entries.setdefault(key, {'district': district, 'region': region, 'year': year,
                                            'target_source_count': 2, 'folder': f'{district}/{slug}/{year}',
                                            'raw': [], 'labeled': {}})
            dest = stage / entry['folder']
            (dest / 'raw').mkdir(parents=True, exist_ok=True)
            (dest / 'labeled').mkdir(exist_ok=True)
            passport_name = Path(job['passport']).name
            parser = json.loads(bundle.read(job['passport']))
            source = parser['groups'][0]
            original_manifest = source['raw_file'].replace('VK_', '', 1).removesuffix('.jsonl')
            original_manifest = 'collection_' + original_manifest.split('_', 2)[2] + '.json'
            if parser['status'] != 'complete' or passport_name != 'collection.json':
                raise ValueError(f'Unconfirmed collection: {gid}/{year}')
            cache = transfer.parent / 'extracted'
            passport = materialize(bundle, cache, job['passport'], job['sha256'][original_manifest])
            raw = materialize(bundle, cache, job['archive'], job['sha256'][source['raw_file']])
            rel = f'raw/vk_{gid}.jsonl'
            shutil.copyfile(raw, dest / rel)
            entry['raw'].append({'path': rel, 'group_id': gid, 'name': job['name'],
                                 'records': job['records'], 'nonempty': job['nonempty'],
                                 'sha256': sha(dest / rel), 'original_path': job['original_path'],
                                 'original_manifest': provenance(passport), 'collection_status': 'complete_locally_verified',
                                 'layer': job['layer']})
            locations[gid, year] = key
        with ExitStack() as stack:
            spool = {}
            prior = stack.enter_context(ZipFile(prior_transfer))
            work = [(z, job) for z in (prior, bundle)
                    for job in json.loads(z.read('inference/queue.json'))['jobs']]
            for archive, job in work:
                path = f'inference/{job.get("slug", job["district"])}'
                status = json.loads(archive.read(path + '/status.json'))
                if (job['status'] != 'verified' or status['status'] != 'completed'
                        or status['topic_thresholds'] != THRESHOLDS
                        or {k: m['files_sha256']['model.safetensors'] for k, m in status['models'].items()} != WEIGHTS):
                    raise ValueError(f'Unexpected model provenance: {path}')
                preds = materialize(archive, transfer.parent / 'extracted', path + '/predictions.jsonl',
                                    status['output_sha256']['predictions.jsonl'])
                for row in lines(preds):
                    cell = row['group_id'], row['year']
                    if cell not in locations:
                        if row['group_id'] not in REJECTED:
                            raise ValueError(f'Unknown prediction source-year: {cell}')
                        continue
                    key = locations[cell]
                    if key not in spool:
                        folder = stage / entries[key]['folder']
                        spool[key] = stack.enter_context((folder / 'extra.predictions').open('x', encoding='utf-8'))
                        bucket[key].append(preds)
                    elif preds not in bucket[key]:
                        bucket[key].append(preds)
                    put(spool[key], row)
    totals = defaultdict(Counter)
    districts = defaultdict(lambda: defaultdict(list))
    for key, entry in sorted(entries.items()):
        district, region, year = key
        folder = stage / entry['folder']
        raw = raw_index(stage, [entry])
        old = entry['labeled']
        current = folder / 'labeled/rubert_ab.jsonl'
        extra = folder / 'extra.predictions'
        pending = current.with_suffix('.tmp')
        seen, included = set(), 0
        with pending.open('x', encoding='utf-8') as out:
            for path in (current, extra):
                if not path.exists():
                    continue
                for row in lines(path):
                    ident = post_key(row)
                    if (ident != row['id'] or raw.get(ident) != (year, row['date'])
                            or row['source_region'] != region or type(row['A']['include']) is not bool
                            or row['A']['include'] != (row['B'] is not None)):
                        raise ValueError(f'Prediction does not match source: {ident}')
                    if ident not in seen:
                        seen.add(ident)
                        included += row['B'] is not None
                        put(out, row)
        pending.replace(current)
        extra.unlink(missing_ok=True)
        coverage = {str(source['group_id']): sum(
            ident.startswith(f'VK:{source["group_id"]}:') for ident in seen) for source in entry['raw']}
        if district in ('yufo', 'urfo', 'dfo', 'sfo', 'skfo') or any(
                source.get('layer') == 'expansion' for source in entry['raw']):
            for source in entry['raw']:
                if (district != 'szfo' or source.get('layer') == 'expansion') and (
                        coverage[str(source['group_id'])] != source['nonempty']):
                    raise ValueError(f'Incomplete merged coverage: {key}, {source["group_id"]}')
        entry['labeled'] = {**old, 'path': 'labeled/rubert_ab.jsonl', 'sha256': sha(current),
                            'a_rows': len(seen), 'b_rows': included, 'a_rows_by_source': coverage,
                            'additional_prediction_files': [p.relative_to(ROOT).as_posix() for p in bucket[key]]}
        entry['labeled'].pop('unprocessed_group_ids', None)
        manifest = folder / 'manifest.json'
        write(manifest, entry)
        districts[district][region].append({'year': year, 'manifest': manifest.relative_to(stage).as_posix(),
                                            'sha256': sha(manifest)})
        totals[district].update(source_years=len(entry['raw']), raw_records=len(raw), a_rows=len(seen),
                                nonempty=sum(r['nonempty'] for r in entry['raw']), b_rows=included)
    write(stage / 'manifest.json', {**index, 'previous_dataset': provenance(previous / 'manifest.json'),
                                    'windows_transfer': provenance(transfer), 'excluded_group_ids': sorted(REJECTED),
                                    'windows_prior_transfer': provenance(prior_transfer),
                                    'districts': {d: {'regions': r, 'counts': dict(totals[d])}
                                                  for d, r in districts.items()}})
    stage.rename(output)
    print(json.dumps(totals, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('previous', 'transfer', 'prior-transfer', 'output'):
        parser.add_argument(f'--{arg}', required=True, type=Path)
    opts = parser.parse_args()
    build(opts.previous.resolve(), opts.transfer.resolve(), opts.prior_transfer.resolve(), opts.output.resolve())

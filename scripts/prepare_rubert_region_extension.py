"""Freeze one completed region for a separate, train-screened inference run."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.annotate_rubert_corpus import digest
from src.rubert_dataset import group_texts


def prepare(args):
    def sha(path):
        return digest(path, lambda: None)

    def read(path):
        with path.open(encoding='utf-8') as stream:
            yield from map(json.loads, stream)

    inventory = json.loads(args.inventory.read_text(encoding='utf-8'))['source_year_inventory']
    selected = [r for r in inventory if r['region'] == args.region]
    years = set(range(2020, 2025))
    gids = {r['group_id'] for r in selected}
    expected_sources = getattr(args, 'expected_sources', 2)
    expected_cells = getattr(args, 'expected_cells', {(g, y) for g in gids for y in years})
    if (expected_sources not in (1, 2) or len(gids) != expected_sources or
            len(selected) != len(expected_cells) or
            {(r['group_id'], r['year']) for r in selected} != expected_cells):
        raise ValueError('Expected the fixed source roster with all five years verified')
    train_sha = sha(args.train)
    train = list(read(args.train))
    train_ids = {r['id'] for r in train}
    if len(train) != len(train_ids) or len(train) != 39573:
        raise ValueError('Expected frozen 39,573-row A training set')
    # Preserve input even when normalization finds a duplicate: choose earliest
    # representative per source-year; exclusion is global across this pilot.
    candidates, inputs = [], {}
    raw_ids = set()
    by_cell = {}
    for unit in selected:
        gid, year = unit['group_id'], unit['year']
        path = ROOT / unit['raw_file']
        accepted = unit['status'] == 'complete_locally_verified' or (
            getattr(args, 'allow_supplements', False) and unit['status'] == 'supplement_only')
        if not accepted or sha(path) != unit['raw_sha256']:
            raise ValueError(f'Unverified or changed raw file: {path}')
        inputs[unit['raw_file']] = unit['raw_sha256']
        unique, raw, nonempty = {}, 0, 0
        for row in read(path):
            raw += 1
            place = row['group_id'], datetime.fromtimestamp(row['date'], timezone.utc).year
            identity = f'VK:{gid}:{row["post_id"]}'
            if place != (gid, year) or identity in raw_ids:
                raise ValueError(f'Invalid source, year or duplicate ID: {identity}')
            raw_ids.add(identity)
            norm = ' '.join(row['text'].casefold().split())
            if norm:
                nonempty += 1
                item = dict(row, id=identity, source_region=args.region, year=year)
                old = unique.get(norm)
                if old is None or (row['date'], row['post_id']) < (old['date'], old['post_id']):
                    unique[norm] = item
        if (raw, nonempty) != (unit['raw_count'], unit['nonempty']):
            raise ValueError(f'Inventory counts differ: {path}')
        by_cell[gid, year] = {'group_id': gid, 'year': year, 'raw': raw,
                             'nonempty': nonempty, 'exact_units': len(unique), 'retained': 0,
                             'source_status': unit['status'],
                             'unresolved_wall_offsets': unit.get('unresolved_wall_offsets', [])}
        candidates.extend(unique.values())
    # If an exact-unit representative itself has a train ID, its train copy is
    # already in the comparison pool and the unit is excluded.
    mapping, _ = group_texts(train + [r for r in candidates if r['id'] not in train_ids])
    excluded_components = {mapping[i] for i in train_ids}
    retained = [r for r in candidates if mapping[r['id']] not in excluded_components]
    for r in retained:
        by_cell[r['group_id'], r['year']]['retained'] += 1
    if not all(r['retained'] for r in by_cell.values()):
        raise ValueError('One or more original source-years have no usable texts')
    args.output.mkdir()
    output = args.output / 'inputs.jsonl'
    with output.open('x', encoding='utf-8') as stream:
        for row in retained:
            stream.write(json.dumps({k: row[k] for k in (
                'id', 'group_id', 'post_id', 'date', 'year', 'source_region', 'text')},
                ensure_ascii=False) + '\n')
    summary = {
        'scope': 'restricted_extension_not_full_corpus_or_independent_test',
        'region': args.region, 'source_years': list(by_cell.values()),
        'selected_source_count': expected_sources, 'target_source_count': 2,
        'train': str(args.train), 'train_sha256': train_sha, 'raw_sha256': inputs,
        'inputs_sha256': sha(output), 'retained': len(retained),
        'excluded_train_linked_units': len(candidates) - len(retained),
        'method': 'within-period exact units; transitive exact/word5 Jaccard>=.82 '
                  'on this region and the frozen A-train rows, not across regions',
        'model_inference': False,
    }
    (args.output / 'preparation.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
                                                   encoding='utf-8')
    print(args.region, 'retained', len(retained), 'excluded', summary['excluded_train_linked_units'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('inventory', 'train', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--region', required=True)
    prepare(parser.parse_args())

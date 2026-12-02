"""Build descriptive GUI-ready indicators from a unified dataset snapshot."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from build_unified_vk_dataset import checked, lines, read
from src.publication_indicators import TOPIC_SETS, regional_indicators, source_indicators


def summarize(dataset, output, districts):
    index = read(dataset / 'manifest.json')
    summaries = []
    for district, table in index['districts'].items():
        if district not in districts:
            continue
        for region, years in table['regions'].items():
            for item in years:
                manifest = checked(dataset / item['manifest'], item['sha256'])
                entry = read(manifest)
                predictions = checked(manifest.parent / entry['labeled']['path'], entry['labeled']['sha256'])
                by_id = {r['id']: r for r in lines(predictions)}
                if len(by_id) != entry['labeled']['a_rows']:
                    raise ValueError(f'Duplicate or missing predictions in {predictions}')
                source_rows = defaultdict(list)
                for source in entry['raw']:
                    gid = source['group_id']
                    selected = {}
                    archive = checked(manifest.parent / source['path'], source['sha256'])
                    for raw in lines(archive):
                        key = f'VK:{gid}:{raw["post_id"]}'
                        prediction = by_id.pop(key, None)
                        if prediction is None:
                            continue
                        normal = ' '.join(raw['text'].casefold().split())
                        if not normal:
                            raise ValueError(f'Prediction for empty text: {key}')
                        h = hashlib.sha256(normal.encode()).digest()
                        rank = raw['date'], raw['post_id']
                        if h not in selected or rank < selected[h][0]:
                            a, b = prediction['A'], prediction['B']
                            selected[h] = rank, dict(id=key, include=a['include'], truncated=a['truncated'],
                                                     assessment=b['assessment'] if b else None,
                                                     topics=b['topics'] if b else [])
                    for row in source_indicators([value for _, value in selected.values()]) if selected else []:
                        source_rows[row['topic_set']].append(dict(row, group_id=gid))
                if by_id:
                    raise ValueError(f'Unmatched predictions: {predictions}')
                groups = {r['group_id'] for r in entry['raw']}
                missing = sum(len(r['unresolved_wall_offsets']) for r in entry['raw']
                              if r.get('unresolved_wall_offsets'))
                release = index.get('release')
                full_posts = release in ('v4', 'v5')
                coverage = {}
                if full_posts:
                    coverage = {
                        'raw_records': sum(r['records'] for r in entry['raw']),
                        'annotated_records': entry['labeled']['a_rows'],
                        'observed_source_months': sum(sum(n > 0 for n in r['monthly_counts'])
                                                      for r in entry['raw']),
                        'available_source_months': 12 * len(entry['raw']),
                    }
                    if release == 'v5':
                        coverage['mixed_city_wall_sources'] = ', '.join(
                            r['name'] for r in entry['raw'] if r.get('layer') == 'mixed_city_wall')
                for topic in TOPIC_SETS:
                    rows = source_rows[topic]
                    if rows:
                        aggregate = regional_indicators(rows, groups)
                        summaries.append(dict(aggregate, region=region, year=entry['year'], topic_set=topic,
                                              target_source_count=entry['target_source_count'],
                                              accepted_missing_wall_positions=missing or '',
                                              dataset_scope=(f'unified_{release}_all_nonempty' if full_posts else
                                                             'unified_v3_observed_predictions'),
                                              source_table_sha256=item['sha256'], **coverage))
    if not summaries:
        raise ValueError('No selected district summaries')
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        with staged.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        output.hardlink_to(staged)
    return len(summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--districts', nargs='+', required=True)
    args = parser.parse_args()
    print('Regional rows:', summarize(args.dataset, args.output, set(args.districts)))

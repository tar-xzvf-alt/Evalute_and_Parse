"""Screen directly identified regional walls and collect missing source-years locally."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from run_vk_collection_queue import run
from collection_cli import read_token
from vk_collection import CollectionError, VKClient, WallPeriod, year_period

ROOT = Path(__file__).resolve().parents[1]
YEARS = range(2020, 2025)
CANDIDATES = (
    ('skfo', 'Республика Дагестан', ('club201039783', 'dagpravdaru', 'riadagestan', 'md_gazeta')),
    ('dfo', 'Еврейская автономная область', ('eaomedia', 'club225101353', 'riabirobidzhan')),
    ('skfo', 'Республика Ингушетия', ('club176251756', 'gazetaing', 'vesti_ing', 'public220873017')),
    ('skfo', 'Кабардино-Балкарская Республика', ('news_pravitelstvokbr_ru',)),
    ('yufo', 'Республика Адыгея', ('sovetskayaadygeya', 'club203626236', 'club203626605')),
    ('dfo', 'Чукотский автономный округ', ('club203185781',)),
    ('dfo', 'Республика Саха (Якутия)', ('sakhaday',)),
    ('dfo', 'Амурская область', ('portamur_ru', 'amurinfoofficial', 'ampravda', 'amurskayapravda')),
    ('skfo', 'Карачаево-Черкесская Республика', ('arkhyz_24',)),
    ('skfo', 'Чеченская Республика', ('groznytv',)),
)
# A government feed remains a reserve unless a general-news remit is verified.
REVIEW_ONLY = {'news_pravitelstvokbr_ru'}
FOLLOWUP = (
    ('skfo', 'Кабардино-Балкарская Республика', ('riakbr', 'club176348241', 'club82928758')),
    ('skfo', 'Республика Ингушетия', ('club211776264',)),
    ('yufo', 'Республика Адыгея', ('club176243294',)),
    ('dfo', 'Чукотский автономный округ', ('radiopurga',)),
    ('skfo', 'Карачаево-Черкесская Республика', ('denrespnews_kchr',)),
    ('skfo', 'Чеченская Республика', ('groznyinformru', 'club176452058', 'news_chechnya95')),
)
ARCHIVE_FOLLOWUP = (
    ('skfo', 'Республика Ингушетия', ('gserdalo',)),
    ('skfo', 'Кабардино-Балкарская Республика', ('v_nalchike_ne_poimut', 'chp.nalchik')),
    ('yufo', 'Республика Адыгея', ('club197975187',)),
    ('skfo', 'Карачаево-Черкесская Республика', ('news_kchr_info',)),
)
HISTORICAL_RESERVES = (
    ('skfo', 'Республика Ингушетия', ('club56731556', 'club29363831', 'club207039718')),
    ('skfo', 'Кабардино-Балкарская Республика', ('club117570734', 'club63617992', 'club31152723')),
    ('yufo', 'Республика Адыгея', ('club117675006', 'club98024482')),
    ('skfo', 'Карачаево-Черкесская Республика', ('club176395199', 'club138189200')),
)
EDITORIAL_RESERVES = (
    ('skfo', 'Кабардино-Балкарская Республика', ('club75050507', 'smi_kbr', 'public164145197',
                                               'club214729338', 'club225197714')),
    ('skfo', 'Карачаево-Черкесская Республика', ('ria_kchr',)),
    ('yufo', 'Республика Адыгея', ('club98024482',)),
)
HOLD_FOR_REVIEW = {53653295, 197975187, 207039718, 117570734, 31152723, 117675006}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def screen(client, alias, years, used):
    target = client.call('utils.resolveScreenName', screen_name=alias)
    if not isinstance(target, dict) or target.get('type') not in ('group', 'page'):
        return {'status': 'not_a_public_community'}
    gid = target['object_id']
    if gid in used:
        return {'status': 'already_in_v3', 'group_id': gid}
    meta = client.call('groups.getById', group_ids=str(gid), fields='description,site')
    groups = meta.get('groups', []) if isinstance(meta, dict) else meta
    group = next((row for row in groups if row['id'] == gid), None)
    if group is None:
        return {'status': 'community_metadata_unavailable', 'group_id': gid}
    if group.get('is_closed'):
        return {'status': 'closed', 'group_id': gid, 'name': group['name']}
    row = {'group_id': gid, 'name': group['name'], 'site': group.get('site'),
           'status': 'screened', 'years': {}}
    for year in years:
        period = WallPeriod(client, gid, *year_period(year))
        count = period.estimate()
        start, stop = period.upper, period.lower
        samples = []
        if stop > start:
            for offset in sorted({start + (stop - start) // 4, start + 3 * (stop - start) // 4}):
                posts = period._request(offset + period.shift, min(2, stop - offset))['items']
                samples.extend({'post_id': p['id'], 'text': p.get('text', '')}
                               for p in posts if period.start <= p['date'] < period.end)
        samples.extend({'post_id': p['id'], 'text': p.get('text', '')}
                       for p in period.pinned if period.start <= p['date'] < period.end)
        row['years'][str(year)] = {'estimated': count, 'samples': samples}
    return row


def prepare(dataset, base, token_reader, previous_queues=()):
    occupancy, used = Counter(), set()
    for district, data in load(dataset / 'manifest.json')['districts'].items():
        for region, years in data['regions'].items():
            for row in years:
                record = load(dataset / row['manifest'])
                occupancy[district, region, row['year']] = len(record['raw'])
                used.update(source['group_id'] for source in record['raw'])
    candidates_to_check = CANDIDATES
    if previous_queues:
        candidates_to_check = {1: FOLLOWUP, 2: ARCHIVE_FOLLOWUP, 3: HISTORICAL_RESERVES,
                               4: EDITORIAL_RESERVES}[len(previous_queues)]
    for queue in previous_queues:
        previous = load(queue)
        if previous['status'] not in ('completed', 'partial_source_errors'):
            raise ValueError('Previous coverage collection is not complete')
        for job in previous['jobs']:
            if job['status'] != 'complete':
                continue
            used.add(job['group_id'])
            if job['group_id'] not in HOLD_FOR_REVIEW:
                occupancy[job['district'], job['region'], job['year']] += 1
    evidence_path = base / 'evidence.json'
    evidence = load(evidence_path) if evidence_path.exists() else {}
    plan_path = base / 'plan.json'
    if plan_path.exists():
        return plan_path
    client = VKClient(token_reader())
    jobs = []
    try:
        for district, region, aliases in candidates_to_check:
            years = [y for y in YEARS if occupancy[district, region, y] < 2]
            region_evidence = evidence.setdefault(region, {})
            for alias in aliases:
                if alias not in region_evidence:
                    try:
                        result = screen(client, alias, years, used)
                    except CollectionError as error:
                        msg = str(error).replace(client.token, '[скрыто]')
                        if any(f'ошибка {code}.' in msg for code in (5, 6, 9, 10, 29)) or 'Сеть/API' in msg:
                            raise
                        result = {'status': 'source_error', 'diagnostic': msg}
                    region_evidence[alias] = result
                    save(evidence_path, evidence)
                    print(region, alias, result['status'],
                          {y: info['estimated'] for y, info in result.get('years', {}).items()}, flush=True)
            for year in years:
                free = 2 - occupancy[district, region, year]
                candidates = {}
                for alias in aliases:
                    row = region_evidence[alias]
                    counts = row.get('years', {})
                    current = counts.get(str(year), {})
                    if (alias not in REVIEW_ONLY and current.get('estimated', 0) > 0
                            and any(s['text'].strip() for item in counts.values() for s in item['samples'])):
                        candidates.setdefault(row['group_id'], (alias, row))
                ranked = sorted(candidates.values(), key=lambda item: (
                    -sum(value['estimated'] > 0 for value in item[1]['years'].values()),
                    aliases.index(item[0])))
                for alias, row in ranked[:free]:
                    jobs.append({'district': district, 'region': region, 'group_id': row['group_id'],
                                 'name': row['name'], 'year': year, 'source_url': f'https://vk.com/{alias}',
                                 'estimated_count': row['years'][str(year)]['estimated']})
    finally:
        client.session.close()
    if not jobs:
        raise ValueError('No accessible candidate years')
    jobs.sort(key=lambda j: (occupancy[j['district'], j['region'], j['year']] > 0,
                             next(i for i, (_, region, _) in enumerate(candidates_to_check) if region == j['region']),
                             j['year']))
    save(plan_path, {'jobs': jobs, 'baseline': str(dataset), 'no_minimum_for_expansion': True,
                     'editorial_review': 'directly identified candidates; verify samples before promotion'})
    print('Selected source-years:', len(jobs), flush=True)
    return plan_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous-queue', type=Path, action='append', default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def token():
        return read_token(ROOT / 'vk_token.txt')

    try:
        plan = prepare(args.dataset, args.output, token, args.previous_queue)
    except CollectionError as error:
        save(args.output / 'screening_stop.json', {
            'diagnostic': str(error), 'utc': datetime.now(timezone.utc).isoformat()})
        print(str(error), flush=True)
        return 3
    return run(plan, args.output / 'collection', token)


if __name__ == '__main__':
    raise SystemExit(main())

"""Freeze a 50k multiyear sample and annotate new rows with the existing teacher.

An operational, one-pass runner: no model training, automatic reannotation,
paid fallback, source reselection, or mutation of original corpora/labels.
On Linux, waiting for collection uses filesystem events, not timer polling.
"""
import argparse
from collections import Counter, defaultdict
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rubert_dataset import ASSESSMENTS, CHECKPOINT, REVISION, digest, group_texts, read_jsonl

SEED = 20261107
MODEL = 'openai/gpt-6-luna#low'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def raw_id(row):
    return f"VK:{row['group_id']}:{row['post_id']}"


def wait_for_collection(path):
    """Install the watcher before reading to avoid a completion/check race."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.inotify_init1.argtypes = [ctypes.c_int]
    libc.inotify_init1.restype = ctypes.c_int
    libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
    libc.inotify_add_watch.restype = ctypes.c_int
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'inotify_init1')
    try:
        if libc.inotify_add_watch(fd, os.fsencode(path.parent), 0x80 | 0x8) < 0:
            raise OSError(ctypes.get_errno(), 'inotify_add_watch')
        while True:
            status = json.loads(path.read_text(encoding='utf-8'))
            if status['status'] == 'complete_locally_verified':
                return status
            if status['status'] != 'running':
                raise ValueError('Collection stopped before complete verification')
            while True:
                data = os.read(fd, 65536)
                relevant = False
                offset = 0
                while offset < len(data):
                    _, mask, _, length = struct.unpack_from('iIII', data, offset)
                    name = data[offset + 16:offset + 16 + length].split(b'\0')[0]
                    relevant |= name == os.fsencode(path.name) or bool(mask & 0x4000)
                    offset += 16 + length
                if relevant:
                    break
    finally:
        os.close(fd)


def group_full_corpus(posts):
    """Collapse exact repeats before shingling; preserve all raw memberships.

    Prefix filtering is still complete for the defined Jaccard threshold.
    Exact collapsing reduces RAM without changing the connected components.
    """
    exact = {}
    canonical = []
    representative = {}
    for row in sorted(posts, key=lambda r: r['id']):
        key = ' '.join(row['text'].casefold().split())
        if key not in exact:
            exact[key] = row['id']
            canonical.append({'id': row['id'], 'text': row['text']})
        representative[row['id']] = exact[key]
    del exact
    reduced, edges = group_texts(canonical)
    components = defaultdict(list)
    for identifier, owner in representative.items():
        components[reduced[owner]].append(identifier)
    mapping = {}
    for ids in components.values():
        group = 'near:' + digest('\n'.join(sorted(ids)))[:24]
        for identifier in ids:
            mapping[identifier] = group
    return mapping, edges, representative


def month_sample(pool, count, seed):
    """Proportional month quotas, label-blind and reproducible."""
    if count < 0 or len(pool) < count:
        raise ValueError('Insufficient eligible families for a frozen stratum')
    if count == 0:
        return []
    months = defaultdict(list)
    for row in pool:
        months[row['month_utc']].append(row)
    total = len(pool)
    quotas = {m: count * len(values) // total for m, values in months.items()}
    remainder = count - sum(quotas.values())
    for m in sorted(months, key=lambda m: (-(count * len(months[m]) % total), m))[:remainder]:
        quotas[m] += 1
    selected = []
    for month in sorted(months):
        values = sorted(months[month], key=lambda r: r['id'])
        rng = random.Random(int(digest(f'{seed}:{month}'), 16))
        selected.extend(rng.sample(values, quotas[month]))
    assert len(selected) == count
    return selected


def capacity_allocation(capacities, preferred):
    """Keep nominal source quotas; redistribute shortages within the same region/year."""
    assert set(capacities) == set(preferred) and all(n >= 0 for n in preferred.values())
    total = sum(preferred.values())
    if sum(capacities.values()) < total:
        raise ValueError('Insufficient combined regional/year family support')
    allocation = {key: min(preferred[key], capacities[key]) for key in capacities}
    remaining = total - sum(allocation.values())
    for key in sorted(capacities):
        extra = min(remaining, capacities[key] - allocation[key])
        allocation[key] += extra; remaining -= extra
    assert remaining == 0
    return allocation


def validate_label(row):
    if not isinstance(row, dict) or set(row) != {
            'id', 'include', 'territory', 'basis', 'assessment', 'topics', 'exclude', 'reason'}:
        raise ValueError('fields')
    if not isinstance(row['id'], str) or type(row['include']) is not bool:
        raise ValueError('id/include')
    if row['territory'] not in {'regional', 'federal_local', 'federal', 'external', 'unknown'}:
        raise ValueError('territory')
    if row['basis'] not in {'text', 'source', 'unknown'}:
        raise ValueError('basis')
    if not isinstance(row['reason'], str) or not row['reason'].strip():
        raise ValueError('reason')
    topics = row['topics']
    if (not isinstance(topics, list) or not all(type(t) is int and 1 <= t <= 8 for t in topics)
            or len(topics) != len(set(topics))):
        raise ValueError('topics')
    if row['include']:
        if row['assessment'] not in {'positive', 'negative', 'mixed', 'unassessable'} or not topics or row['exclude'] is not None:
            raise ValueError('included labels')
    elif row['assessment'] is not None or topics or row['exclude'] not in {
            'ad', 'offtopic', 'federal', 'external', 'insufficient', 'advice', 'traffic'}:
        raise ValueError('excluded labels')


def parse_response(events, ids):
    chunks = [e['part']['text'] for e in events if e.get('type') == 'text']
    ends = [e for e in events if e.get('type') == 'step_finish']
    if (len(chunks) != 1 or len(ends) != 1 or ends[0]['part'].get('reason') != 'stop'
            or any(e.get('type', '').startswith('tool') for e in events)):
        raise ValueError('not one complete tool-free step')
    text = chunks[0].lstrip()
    value, end = json.JSONDecoder().raw_decode(text)
    suffix = text[end:]
    if suffix.strip() not in {'', '</final>', '</final'}:
        raise ValueError('unrecognized suffix')
    if not isinstance(value, dict) or set(value) != {'items'} or not isinstance(value['items'], list):
        raise ValueError('root shape')
    items = value['items']
    if not all(isinstance(r, dict) for r in items) or [r.get('id') for r in items] != ids:
        raise ValueError('id/order/count mismatch')
    return items, suffix


def prepare(run, collection):
    plan = json.loads((run / 'experiment_plan.json').read_text())
    assert plan['target_total_labeled_publications'] == 50000 and plan['label_model'] == MODEL
    assert plan['labeling_authorized'] and not plan['paid_api_fallback_allowed']
    for relative, expected in plan['frozen_input_sha256'].items():
        assert sha(ROOT / relative) == expected, 'Frozen input changed'
    output = run / 'sample50k'
    assert not output.exists(), 'Never overwrite a frozen sample'
    output.mkdir(); (output / 'batches').mkdir()
    old = ROOT / 'data/raw/pfo/training2019'
    sources = collection['sources_2019_reused'] + collection['audited_new_sources']
    assert len(sources) == 48 and {(s['group_id'], s['year']) for s in sources} == {
        (gid, year) for gid in plan['group_ids'] for year in range(2019, 2025)}
    posts = []; by_id = {}; inventory = []
    for source in sources:
        path = ROOT / source['raw_file']
        assert sha(path) == source['raw_sha256']
        count = 0; nonempty = 0
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line); count += 1
                date = datetime.fromtimestamp(row['date'], timezone.utc)
                assert row['group_id'] == source['group_id'] and date.year == source['year']
                if not row['text'].strip():
                    continue
                nonempty += 1; identifier = raw_id(row)
                assert identifier not in by_id
                row.update(id=identifier, source_region=source['region'], region=source['region'],
                           source_name=source['name'], year=date.year, month_utc=date.month,
                           source_file=source['raw_file'])
                posts.append(row); by_id[identifier] = row
        assert count == source['raw_count'] and nonempty == source['nonempty']
        inventory.append({'year': source['year'], 'region': source['region'],
                          'group_id': source['group_id'], 'raw_count': count,
                          'nonempty': nonempty, 'raw_file': source['raw_file'],
                          'raw_sha256': source['raw_sha256']})
    write_json(run / 'raw_corpus_inventory.json', {
        'status': 'verified_original_files_preserved', 'created_utc': now(),
        'source_years': inventory, 'raw_records': sum(s['raw_count'] for s in inventory),
        'nonempty_records': len(posts), 'raw_text_filtered_or_rewritten': False})
    previous = []; original_labels = {}
    for name, file in [('starter4000_seed20261106', 'selection4000.jsonl'),
                       ('night6000_seed20261107', 'selection.jsonl')]:
        previous.extend(read_jsonl(old / name / file))
        for row in read_jsonl(old / name / 'labeling_luna_low_028r2/predictions.jsonl'):
            assert row['id'] not in original_labels
            original_labels[row['id']] = row
    assert len(previous) == 10000
    old_train = read_jsonl(old / 'rubert_baseline_v1_seed20261107/train.jsonl')
    protected = read_jsonl(old / 'rubert_baseline_v1_seed20261107/validation.jsonl')
    protected += read_jsonl(old / 'rubert_baseline_v1_seed20261107/test.jsonl')
    protected += read_jsonl(old / 'rubert_control1000_seed20261112/selection.jsonl')
    for row in previous + old_train + protected:
        assert by_id[raw_id(row)]['text'] == row['text']
    development = []
    for number, path in enumerate([
            ROOT / 'data/raw/omsk/pilot2019/annotation-pilot-200.jsonl',
            ROOT / 'data/raw/omsk/pilot2019/annotation-development/benchmark1000_luna_low_028r2/selection.jsonl']):
        for index, row in enumerate(read_jsonl(path)):
            if row['text'].strip():
                development.append({'id': f'DEV:{number}:{index}', 'text': row['text']})
        plan['frozen_input_sha256'][str(path.relative_to(ROOT))] = sha(path)
    mapping, edges, exact = group_full_corpus(posts + development)
    blocked = {mapping[raw_id(row)] for row in protected} | {mapping[r['id']] for r in development}
    previous_groups = {mapping[raw_id(row)] for row in previous}
    reused = []; quarantined = []
    for row in old_train:
        key = raw_id(row)
        if mapping[key] in blocked:
            quarantined.append({'original_id': row['id'], 'raw_id': key,
                                'reason': 'full_corpus_component_intersects_protected_or_development'})
            continue
        label = {k: v for k, v in original_labels[row['id']].items() if k != 'batch'}
        validate_label(label)
        assert (label['include'], label['assessment'], label['topics']) == (row['include'], row['assessment'], row['topics'])
        reused.append({**by_id[key], 'near_group_id': mapping[key], 'split': 'train',
                       'label_origin': 'reused_original_accepted_train',
                       'original_label_id': row['id'], 'original_provenance': row['provenance'],
                       'label': {**label, 'id': key}})
    families = defaultdict(list)
    for row in posts:
        group = mapping[row['id']]
        if group not in blocked and group not in previous_groups:
            families[group].append(row['id'])
    pools = defaultdict(list)
    for group, ids in sorted(families.items()):
        owners = {(by_id[i]['group_id'], by_id[i]['year']) for i in ids}
        owner = min(owners, key=lambda o: (digest(f'{SEED}:owner:{group}:{o}'), o))
        identifier = min((i for i in ids if (by_id[i]['group_id'], by_id[i]['year']) == owner),
                         key=lambda i: (by_id[i]['date'], by_id[i]['post_id']))
        pools[owner].append({**by_id[identifier], 'near_group_id': group})
    counts_reused = Counter((r['group_id'], r['year']) for r in reused)
    selected = reused[:]; strata = []
    region_sources = defaultdict(set)
    for source in sources:
        region_sources[source['region']].add(source['group_id'])
    # Reuse ~7739 original train rows without starving 2019 validation/test:
    # 2019: 10000 total; 2020--2024: 8000/year. Every region totals12500.
    for year in range(2019, 2025):
        for region in sorted(region_sources):
            gids = sorted(region_sources[region])
            assert len(gids) == 2
            targets = {'train': 1000, 'validation': 125, 'test': 125} if year == 2019 else {
                'train': 800, 'validation': 100, 'test': 100}
            for split in ['test', 'validation', 'train']:
                preferred = {gid: targets[split] - (counts_reused[gid, year] if split == 'train' else 0)
                             for gid in gids}
                allocation = capacity_allocation({gid: len(pools[gid, year]) for gid in gids}, preferred)
                for gid in gids:
                    count = allocation[gid]; pool = pools[gid, year]
                    values = month_sample(pool, count, f'{SEED}:{gid}:{year}:{split}')
                    selected.extend({**row, 'split': split, 'label_origin': 'pending_new_luna'} for row in values)
                    ids = {r['id'] for r in values}
                    pools[gid, year] = [r for r in pool if r['id'] not in ids]
                    reused_count = counts_reused[gid, year] if split == 'train' else 0
                    strata.append({'region': region, 'group_id': gid, 'year': year, 'split': split,
                                   'nominal_target': targets[split], 'target': count + reused_count,
                                   'new_rows': count, 'reused_rows': reused_count,
                                   'quota_redistributed_within_region_year': count != preferred[gid]})
    assert len(selected) == 50000 and len({r['id'] for r in selected}) == 50000
    assert Counter(r['split'] for r in selected) == {'train': 40000, 'validation': 5000, 'test': 5000}
    assert set(Counter(r['source_region'] for r in selected).values()) == {12500}
    selected_groups = defaultdict(set)
    for row in selected:
        selected_groups[row['near_group_id']].add(row['split'])
    assert all(len(splits) == 1 for splits in selected_groups.values())
    assert not set(selected_groups) & blocked
    assert all(r['split'] == 'train' for r in selected if r['label_origin'].startswith('reused'))
    for row in selected:
        row['text_sha256'] = digest(row['text'])
        row['source_url'] = f"https://vk.com/wall-{row['group_id']}_{row['post_id']}"
    random.Random(SEED).shuffle(selected)
    new = [r for r in selected if r['label_origin'] == 'pending_new_luna']
    reuse_labels = [{'id': r['id'], 'original_id': r['original_label_id'],
                     'provenance': r['original_provenance'], 'label': r['label']} for r in reused]
    for row in selected:
        row.pop('label', None)
    write_jsonl(output / 'selection50000.jsonl', selected)
    write_jsonl(output / 'new_annotation_selection.jsonl', new)
    write_jsonl(output / 'reused_labels.jsonl', reuse_labels)
    write_json(output / 'quarantined_original_train.json', quarantined)
    write_json(output / 'strata144.json', strata)
    write_json(output / 'full_corpus_group_membership.json', mapping)
    write_json(output / 'near_duplicate_edges.json', edges)
    write_json(output / 'exact_representatives.json', exact)
    write_jsonl(output / 'selected_family_members.jsonl', (
        {'near_group_id': group, 'raw_ids': ids}
        for group, ids in _selected_members(mapping, set(selected_groups)).items()))
    batch = []; chars = 0; batches = []
    for row in new:
        if batch and (len(batch) >= 25 or chars + len(row['text']) > 24000):
            batches.append(batch); batch = []; chars = 0
        batch.append({k: row[k] for k in ['id', 'group_id', 'post_id', 'date', 'source_region', 'text']})
        chars += len(row['text'])
    if batch:
        batches.append(batch)
    for n, values in enumerate(batches, 1):
        (output / 'batches' / f'{n:04}.json').write_text(
            json.dumps({'posts': values}, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    frozen = {'status': 'selection_and_splits_frozen_before_new_labels', 'created_utc': now(),
              'seed': SEED, 'selected': len(selected), 'new_llm_inputs': len(new),
              'reused_accepted_train_labels': len(reused), 'original_train_quarantined': len(quarantined),
              'splits': dict(Counter(r['split'] for r in selected)),
              'years': dict(Counter(r['year'] for r in selected)),
              'regions': dict(Counter(r['source_region'] for r in selected)),
              'year_quota_reason': '2019=10000 to reuse old train and retain fresh holdouts;2020--2024=8000/year',
              'source_quota_shortfall_rule': 'redistribute only to the other fixed source in same region/year before labels; stop if region/year insufficient',
              'selection_uses_new_labels_or_predictions': False,
              'grouping_scope': 'all collected nonempty2019--2024 plus Omsk development',
              'grouping': 'exact normalized + transitive word5 Jaccard>=0.82; URL removal; min20words',
              'new_families_one_representative': True, 'original_train_rows_preserved_except_quarantine': True,
              'protected_components_overlap': 0, 'split_component_overlap': 0,
              'old_10000_reannotated': 0, 'semantic_paraphrases_not_guaranteed': True,
              'model': MODEL, 'agent_sha256': plan['frozen_input_sha256']['.opencode/agents/vk-labeler.md'],
              'input_sha256': plan['frozen_input_sha256'],
              'selection_sha256': sha(output / 'selection50000.jsonl'),
              'new_selection_sha256': sha(output / 'new_annotation_selection.jsonl'),
              'reused_labels_sha256': sha(output / 'reused_labels.jsonl'),
              'batch_sha256': {p.name: sha(p) for p in sorted((output / 'batches').glob('*.json'))},
              'reference_is_independent_human_gold': False, 'automatic_training': False}
    write_json(output / 'selection_manifest.json', frozen)
    return output, frozen


def _selected_members(mapping, selected_groups):
    members = defaultdict(list)
    for identifier, group in mapping.items():
        if group in selected_groups:
            members[group].append(identifier)
    return members


def oauth_only():
    result = subprocess.run(['opencode', 'auth', 'list'], cwd=ROOT, capture_output=True,
                            text=True, check=True, timeout=45)
    entries = [line for line in result.stdout.splitlines() if 'OpenAI' in line]
    return len(entries) == 1 and 'OAuth' in entries[0] and 'API key' not in entries[0]


def annotate(output, frozen):
    agent = ROOT / '.opencode/agents/vk-labeler.md'
    assert sha(agent) == frozen['agent_sha256'] and oauth_only()
    assert sha(output / 'selection50000.jsonl') == frozen['selection_sha256']
    assert sha(output / 'new_annotation_selection.jsonl') == frozen['new_selection_sha256']
    assert sha(output / 'reused_labels.jsonl') == frozen['reused_labels_sha256']
    batches = sorted((output / 'batches').glob('*.json'))
    assert {p.name: sha(p) for p in batches} == frozen['batch_sha256']
    assert sum(len(json.loads(p.read_text(encoding='utf-8'))['posts']) for p in batches) == frozen['new_llm_inputs']
    target = output / 'luna_low_028r2'; target.mkdir(); (target / 'batches').mkdir()
    (target / 'agent_snapshot.md').write_bytes(agent.read_bytes())
    status = {'status': 'running', 'started_utc': now(), 'model': MODEL,
              'prompt_revision': '0.2.8-r2', 'agent_sha256': sha(agent),
              'authorized_unique_inputs': frozen['new_llm_inputs'], 'submitted': 0, 'valid': 0,
              'batches_total': len(batches), 'requests': [], 'consistency_flags': [],
              'tokens': dict(input=0, output=0, reasoning=0, cache_read=0, cache_write=0),
              'reported_cost': 0, 'paid_api_used': False, 'automatic_retries': 0,
              'rubert_predictions_provided': False, 'original_labels_provided': False,
              'independent_human_gold': False}
    save = lambda: write_json(target / 'run_manifest.json', status)
    start = time.monotonic(); save()
    try:
        with (target / 'predictions.jsonl').open('w', encoding='utf-8') as predictions:
            for number, source in enumerate(batches, 1):
                if not oauth_only() or sha(agent) != frozen['agent_sha256']:
                    status['status'] = 'stopped_auth_or_prompt_changed'; break
                assert sha(source) == frozen['batch_sha256'][source.name]
                folder = target / 'batches' / f'{number:04}'; folder.mkdir()
                (folder / 'input.json').write_bytes(source.read_bytes())
                rows = json.loads(source.read_text(encoding='utf-8'))['posts']
                prompt = (f'Разметь ровно {len(rows)} публикаций из приложенного input.json по системной инструкции. '
                          'Только JSON {"items":[...]}; без инструментов. Исходных меток нет.')
                (folder / 'request.txt').write_text(prompt + '\n', encoding='utf-8')
                record = {'batch': number, 'ids': [r['id'] for r in rows],
                          'status': 'submitted', 'started_utc': now()}
                status['requests'].append(record); status['submitted'] += len(rows); save()
                begin = time.monotonic()
                with (folder / 'events.jsonl').open('w') as out, (folder / 'stderr.log').open('w') as err:
                    process = subprocess.Popen([
                        'opencode', 'run', '--agent', 'vk-labeler', '--model', MODEL, '--format', 'json',
                        '--title', f'PFO multiyear50k {number}/{len(batches)}', '--file', str(folder / 'input.json'),
                        prompt], cwd=ROOT, stdout=out, stderr=err)
                    try:
                        code = process.wait(timeout=420)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.kill(); process.wait()
                        record['status'] = 'timeout_no_retry'; status['status'] = 'stopped_timeout'; save(); break
                record.update(returncode=code, duration_seconds=round(time.monotonic() - begin, 3), finished_utc=now())
                events = read_jsonl(folder / 'events.jsonl')
                ends = [e for e in events if e.get('type') == 'step_finish']
                record['session_ids'] = sorted({e['sessionID'] for e in events if e.get('sessionID')})
                for event in ends:
                    part = event['part']; tokens = part.get('tokens', {}); cache = tokens.get('cache', {})
                    for key in ['input', 'output', 'reasoning']:
                        status['tokens'][key] += tokens.get(key, 0)
                    status['tokens']['cache_read'] += cache.get('read', 0)
                    status['tokens']['cache_write'] += cache.get('write', 0)
                    status['reported_cost'] += part.get('cost', 0)
                if code or any(e.get('type') == 'error' for e in events):
                    record['status'] = 'provider_or_cli_error'; status['status'] = 'stopped_provider_error'; save(); break
                try:
                    items, suffix = parse_response(events, record['ids'])
                    record.update(removed_transport_suffix=suffix, rejected_items=[])
                    accepted = []
                    for row in items:
                        try:
                            validate_label(row)
                        except (ValueError, TypeError) as error:
                            record['rejected_items'].append({'id': row.get('id'), 'error': str(error)}); continue
                        accepted.append(row)
                        predictions.write(json.dumps({'batch': number, **row}, ensure_ascii=False) + '\n')
                        if row['include'] and row['territory'] in {'external', 'federal', 'unknown'}:
                            status['consistency_flags'].append({'id': row['id'], 'kind': 'include_territory_mismatch'})
                        if row['exclude'] == 'federal' and row['territory'] != 'federal':
                            status['consistency_flags'].append({'id': row['id'], 'kind': 'federal_exclusion_territory_mismatch'})
                    predictions.flush()
                    record['valid'] = len(accepted); status['valid'] += len(accepted)
                    write_json(folder / 'accepted_items.json', {'items': accepted})
                    record['status'] = 'valid_output' if len(accepted) == len(rows) else 'partial_schema_valid_items'
                except (ValueError, TypeError, KeyError) as error:
                    record.update(status='invalid_model_output_no_retry', error=str(error))
                save()
                print(json.dumps({'batch': number, 'batches_total': len(batches), 'status': record['status'],
                                  'submitted': status['submitted'], 'valid': status['valid']}, ensure_ascii=False), flush=True)
            else:
                status['status'] = 'completed_all_valid' if status['valid'] == frozen['new_llm_inputs'] else 'completed_with_missing_labels'
    except KeyboardInterrupt:
        status['status'] = 'cancelled'
    except Exception as error:
        status.update(status='runner_error', error_type=type(error).__name__)
    finally:
        status.update(finished_utc=now(), duration_seconds=round(time.monotonic() - start, 3)); save()
    return status


def finalize_dataset(output, frozen, status):
    selected = read_jsonl(output / 'selection50000.jsonl')
    assert len(selected) == frozen['selected']
    assert sha(output / 'selection50000.jsonl') == frozen['selection_sha256']
    assert sha(output / 'reused_labels.jsonl') == frozen['reused_labels_sha256']
    labels = {r['id']: r['label'] for r in read_jsonl(output / 'reused_labels.jsonl')}
    provenance = {r['id']: {'kind': 'reused_original', 'original_id': r['original_id'],
                           'original_provenance': r['provenance']}
                  for r in read_jsonl(output / 'reused_labels.jsonl')}
    path = output / 'luna_low_028r2/predictions.jsonl'
    for label in read_jsonl(path):
        row = {k: v for k, v in label.items() if k != 'batch'}; validate_label(row)
        assert row['id'] not in labels; labels[row['id']] = row
        provenance[row['id']] = {'kind': 'new_luna_low_028r2', 'batch': label['batch'],
                                 'source': 'luna_low_028r2/predictions.jsonl'}
    assert set(labels) <= {r['id'] for r in selected}
    dataset = output / 'dataset'; dataset.mkdir()
    manifest = {'status': 'provisional_machine_labels_not_human_gold', 'selected': len(selected),
                'accepted': len(labels), 'missing': len(selected) - len(labels),
                'model': MODEL, 'prompt_revision': '0.2.8-r2', 'support': {},
                'checkpoint': CHECKPOINT, 'revision': REVISION, 'seed': SEED,
                'assessments': ASSESSMENTS, 'topics': list(range(1, 9)),
                'input_format': 'tokenizer pair: source_region, full publication text',
                'annotation_status': status['status'], 'training_started': False,
                'all_schema_valid_required_for_claim_of_50000_labeled': True,
                'test_labels_not_used_to_choose_splits': True,
                'protected_components_overlap': 0, 'split_component_overlap': 0}
    for split in ['train', 'validation', 'test']:
        rows = []
        for row in selected:
            if row['split'] == split and row['id'] in labels:
                label = labels[row['id']]
                rows.append({**row, 'include': label['include'], 'assessment': label['assessment'],
                             'topics': label['topics'], 'provenance': provenance[row['id']], 'label_origin': (
                                 row['label_origin'] if row['label_origin'].startswith('reused') else 'new_accepted_luna_low_028r2')})
        write_jsonl(dataset / (split + '.jsonl'), rows)
        manifest['support'][split] = {'A': len(rows), 'B': sum(r['include'] for r in rows),
                                     'assessment': dict(Counter(r['assessment'] for r in rows if r['include'])),
                                     'topics': dict(Counter(t for r in rows for t in r['topics'])),
                                     'regions': dict(Counter(r['source_region'] for r in rows)),
                                     'years': dict(Counter(r['year'] for r in rows))}
    write_json(output / 'missing_label_ids.json', [r['id'] for r in selected if r['id'] not in labels])
    manifest['artifact_sha256'] = {p.name: sha(p) for p in dataset.iterdir() if p.is_file()}
    write_json(dataset / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args(); run = args.run.resolve()
    assert run.parent == ROOT / 'data/raw/pfo'
    assert (run / 'experiment_plan.json').is_file()
    # The durable claim prevents double submission even after an interrupted run.
    with (run / 'annotation_pipeline_claim.json').open('x', encoding='utf-8') as stream:
        json.dump({'started_utc': now(), 'pid': os.getpid(), 'automatic_restarts': False}, stream)
    status = {'phase': 'waiting_for_collection', 'status': 'running', 'started_utc': now(),
              'authorization': 'User explicitly requested unattended preparation and annotation of total50000',
              'automatic_training': False}
    save = lambda: write_json(run / 'annotation_pipeline_status.json', status)
    (run / 'annotation_pipeline_snapshot.py').write_bytes(Path(__file__).read_bytes())
    save()
    try:
        collection = wait_for_collection(run / 'collection_status.json')
        status['phase'] = 'preparing_frozen_sample'; save()
        # Bound only preparation RAM; restore the limit before launching OpenCode.
        import resource
        original_limit = resource.getrlimit(resource.RLIMIT_AS)
        available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        limit = min(8 * 1024 ** 3, available - 1536 * 1024 ** 2)
        if limit < 2 * 1024 ** 3:
            raise MemoryError('Insufficient available RAM for preparation')
        resource.setrlimit(resource.RLIMIT_AS, (min(limit, original_limit[0]) if original_limit[0] > 0 else limit,
                                               original_limit[1]))
        try:
            output, frozen = prepare(run, collection)
        finally:
            resource.setrlimit(resource.RLIMIT_AS, original_limit)
        status.update(phase='annotating_new_rows', selected=50000,
                      reused_labels=frozen['reused_accepted_train_labels'], new_inputs=frozen['new_llm_inputs'])
        save()
        print(json.dumps({'phase': status['phase'], 'selected': 50000,
                          'reused_labels': status['reused_labels'], 'new_inputs': status['new_inputs']}, ensure_ascii=False), flush=True)
        annotation = annotate(output, frozen)
        status['phase'] = 'saving_accepted_dataset'; save()
        dataset = finalize_dataset(output, frozen, annotation)
        status.update(status=annotation['status'], phase='finished', accepted_labels=dataset['accepted'],
                      missing_labels=dataset['missing'], annotation_duration_seconds=annotation['duration_seconds'])
    except KeyboardInterrupt:
        status['status'] = 'interrupted_no_retry'
    except Exception as error:
        status.update(status='stopped_error', error_type=type(error).__name__)
        # Store no exception text: third-party errors can contain request details.
    finally:
        status['finished_utc'] = now(); save()
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return 0 if status['status'] in {'completed_all_valid', 'completed_with_missing_labels'} else 1


if __name__ == '__main__':
    raise SystemExit(main())

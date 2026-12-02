"""Resume a fixed, local queue of independent VK source-year exports."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from collection_cli import read_token
from vk_collection import CollectionError, VKClient, export_posts, resume_exports, year_period

QUOTA_DELAYS = (1, 2, 4, 8, 12)


def now():
    return datetime.now(timezone.utc)


def run(plan, output, token_reader, client_factory=VKClient):
    data = plan.read_bytes()
    jobs = json.loads(data)['jobs']
    keys = set()
    for job in jobs:
        gid, year = job['group_id'], job['year']
        if (type(gid) is not int or gid <= 0 or type(year) is not int
                or (gid, year) in keys or not isinstance(job['name'], str)):
            raise ValueError('Некорректное или повторное задание в плане.')
        year_period(year)
        keys.add((gid, year))
    if not keys:
        raise ValueError('План сбора пуст.')
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / 'queue.json'
    plan_sha = hashlib.sha256(data).hexdigest()
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['plan_sha256'] != plan_sha:
            raise ValueError('План сбора изменился. Для нового плана нужен новый каталог.')
    else:
        state = {'plan_sha256': plan_sha, 'jobs': [dict(job, status='pending') for job in jobs],
                 'quota_events': [], 'next_allowed_utc': None}

    def save(status):
        state.update(status=status, updated_utc=now().isoformat())
        temp = state_path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temp.replace(state_path)

    save('checking')
    client = None
    try:
        for job in state['jobs']:
            gid, year = job['group_id'], job['year']
            folder = output / str(gid) / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            rows = [{'id': gid, 'name': job['name'], 'selected': True}]
            complete = []
            for path in sorted(folder.glob('collection_*.json')):
                manifest = json.loads(path.read_text(encoding='utf-8'))
                if manifest['status'] == 'complete':
                    complete.append(path)
            if len(complete) > 1:
                raise ValueError(f'Несколько завершённых паспортов: {gid}/{year}')
            if not complete and job['status'] == 'complete':
                raise ValueError(f'Отсутствует прежний завершённый паспорт: {gid}/{year}')
            if not complete and job['status'] == 'source_error':
                continue
            reused = bool(complete)
            while not complete:
                if state.get('quota_exhausted'):
                    save('quota_exhausted')
                    return 3
                if state['next_allowed_utc']:
                    save('waiting_for_quota')
                    delay = (datetime.fromisoformat(state['next_allowed_utc']) - now()).total_seconds()
                    if delay > 0:
                        time.sleep(delay)
                try:
                    if client is None:
                        try:
                            client = client_factory(token_reader())
                        except (CollectionError, OSError):
                            save('needs_vk_token')
                            return 2
                    elif token_reader() != client.token:
                        save('credentials_changed')
                        return 2
                    job.update(status='running', diagnostic=None)
                    save('running')
                    complete = [export_posts(folder, rows, client, year)]
                except CollectionError as error:
                    diagnostic = str(error).replace(client.token, '[скрыто]') if client else str(error)
                    job.update(status='source_error', diagnostic=diagnostic)
                    if 'ошибка 29.' in diagnostic:
                        job['status'] = 'pending'
                        index = len(state['quota_events'])
                        if index >= len(QUOTA_DELAYS):
                            state['quota_exhausted'] = True
                            save('quota_exhausted')
                            return 3
                        until = (now() + timedelta(hours=QUOTA_DELAYS[index])).isoformat()
                        state['next_allowed_utc'] = until
                        state['quota_events'].append(dict(group_id=gid, year=year, next_allowed_utc=until))
                        save('waiting_for_quota')
                        continue
                    if 'ошибка 5.' in diagnostic or 'Сеть/API недоступны' in diagnostic:
                        job['status'] = 'pending'
                        save('needs_vk_token' if 'ошибка 5.' in diagnostic else 'network_error')
                        return 3
                    save('running')
                    break
            if complete:
                verified = resume_exports(complete[0], folder, rows, year, '', 0)
                manifest = json.loads(complete[0].read_text(encoding='utf-8'))['groups'][0]
                if gid not in verified:
                    raise ValueError(f'Паспорт не содержит завершённую выгрузку: {gid}/{year}')
                hashes = {}
                for artifact in (complete[0], folder / manifest['raw_file'], folder / manifest['file']):
                    h = hashlib.sha256()
                    with artifact.open('rb') as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b''):
                            h.update(block)
                    hashes[artifact.name] = h.hexdigest()
                if job.get('sha256') and job['sha256'] != hashes:
                    raise ValueError(f'Контрольные суммы изменились: {gid}/{year}')
                job.update(status='complete', manifest=str(complete[0].relative_to(output)),
                           records=verified[gid]['available'], nonempty=verified[gid]['retained'],
                           annual_floor_1000_met=verified[gid]['available'] >= 1000,
                           reused=reused, sha256=hashes)
                if not reused:
                    state['next_allowed_utc'] = None
                save('running')
        incomplete = any(job['status'] != 'complete' for job in state['jobs'])
        save('partial_source_errors' if incomplete else 'completed')
        return int(incomplete)
    except Exception as error:
        state['diagnostic'] = str(error).replace(client.token, '[скрыто]') if client else str(error)
        save('local_error')
        return 1
    finally:
        if client is not None:
            client.session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'output', 'token-file'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if sys.platform == 'win32':
        import ctypes
        import msvcrt

        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / 'queue.lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
                raise OSError('Windows did not accept the awake request')
            try:
                return run(args.plan, args.output, lambda: read_token(args.token_file))
            finally:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    return run(args.plan, args.output, lambda: read_token(args.token_file))


if __name__ == '__main__':
    raise SystemExit(main())

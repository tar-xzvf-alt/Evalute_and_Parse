"""Archive checked available VK records, recording unresolved wall positions."""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from collection_cli import read_token
from vk_collection import CollectionError, VKClient, WallPeriod, archive_posts, year_period

def identity(posts):
    return [(p['id'], p['date']) for p in posts]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class PartialPeriod(WallPeriod):
    """Read fixed offsets; only skip a repeatedly empty single-position reply."""

    short_window_limit = 8
    subrequest_limit = 32

    def checked_window(self, offset, count):
        def fetch(o, n):
            posts = self._request(o, n, fresh=True)['items']
            if len(posts) > n:
                raise CollectionError('VK returned more items than requested')
            return posts

        original = fetch(offset, count)
        if len(original) == count:
            return list(zip(range(offset, offset + count), original)), []
        self.short_windows += 1
        if self.short_windows > self.short_window_limit:
            raise CollectionError('Short-window budget exhausted')
        budget = self.subrequest_limit
        gaps = []

        def resolve(o, n, received):
            nonlocal budget
            if received is None or n == 1 and not received:
                budget -= 1
                if budget < 0:
                    raise CollectionError(f'Subrequest budget exhausted for offset {offset}, count {count}')
                received = fetch(o, n)
            if len(received) == n:
                return list(zip(range(o, o + n), received))
            if n == 1:
                budget -= 1
                if budget < 0 or fetch(o, 1):
                    raise CollectionError('Missing position could not be confirmed')
                gaps.append(o)
                return []
            half = n // 2
            return resolve(o, half, None) + resolve(o + half, n - half, None)

        resolved = resolve(offset, count, original)
        ids = iter(identity(p for _, p in resolved))
        if not all(any(got == expected for got in ids) for expected in identity(original)):
            raise CollectionError('Subpages disagree with the original page')
        return resolved, gaps

    def posts(self):
        first = last = None
        seen = set()
        self.short_windows = 0
        self.gaps = []
        self.period_slots = self.estimate()
        previous_date = None

        def check(anchor):
            o, expected = anchor
            got = self._request(o, 1, fresh=True)['items']
            if identity(got) != identity([expected]):
                raise CollectionError('Position anchor changed')

        for offset in range(self.upper + self.shift, self.lower + self.shift, 100):
            if last is not None:
                check(last)
            count = min(100, self.lower + self.shift - offset)
            rows, gaps = self.checked_window(offset, count)
            for pos, post in rows:
                pid, date = post['id'], post['date']
                if (pid in seen or post.get('is_pinned') or post.get('owner_id') != -self.group_id
                        or not self.start <= date < self.end
                        or previous_date is not None and previous_date < date):
                    raise CollectionError('Unexpected post identity, date, owner or ordering')
                seen.add(pid)
                previous_date = date
                if first is None:
                    first = (pos, post)
                last = (pos, post)
                yield post
            self.gaps.extend(gaps)
        if first is None:
            raise CollectionError('No unpinned records in the period')
        for anchor in (first, last):
            check(anchor)
        head = self._request(0, 1, fresh=True)['items']
        if identity(p for p in head if p.get('is_pinned')) != identity(self.pinned):
            raise CollectionError('Pinned post changed')
        for post in self.pinned:
            if self.start <= post['date'] < self.end:
                if post['id'] in seen or post.get('owner_id') != -self.group_id:
                    raise CollectionError('Unexpected pinned post identity or owner')
                yield post


def collect(jobs, out, token_file):
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / 'collector_snapshot.py')
    print('output:', out, flush=True)
    client = VKClient(read_token(token_file))
    result = []
    try:
        for job in jobs:
            gid, year = job['group_id'], job['year']
            raw = out / f'VK_{gid}_{year}_supplement.jsonl'
            manifest = {'group_id': gid, 'name': job['name'], 'year': year,
                        'timezone': 'UTC', 'wall_filter': 'owner', 'keywords': '', 'min_words': 0,
                        'status': 'interrupted_do_not_merge', 'started_utc': utc_now(),
                        'included_in_verified_inventory': False, 'available_records': 0,
                        'nonempty': 0}
            calls_before = client.calls
            stop = False
            months = Counter()
            try:
                period = PartialPeriod(client, gid, *year_period(year))
                for post in archive_posts(period, raw):
                    months[datetime.fromtimestamp(post['date'], timezone.utc).month] += 1
                    manifest['available_records'] += 1
                    manifest['nonempty'] += bool(post.get('text', '').strip())
                if manifest['available_records'] + len(period.gaps) != period.period_slots:
                    raise CollectionError('Position accounting mismatch')
                manifest.update(status='supplement_only', period_slots=period.period_slots,
                                unresolved_wall_offsets=period.gaps,
                                annual_floor_1000_met=manifest['available_records'] >= 1000,
                                wall_count=period.total)
            except CollectionError as error:
                manifest['diagnostic'] = str(error)
                stop = ('VK: ошибка' in str(error) or 'Сеть/API' in str(error))
            if raw.exists():
                manifest.update(raw_file=raw.name, raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
            manifest.update(finished_utc=utc_now(), api_calls=client.calls - calls_before,
                            monthly_counts=[months[m] for m in range(1, 13)])
            (out / f'manifest_{gid}_{year}.json').write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            result.append(manifest)
            print(json.dumps(manifest, ensure_ascii=False), flush=True)
            if stop:
                break
    finally:
        client.session.close()
    return int(len(result) != len(jobs) or any(r['status'] != 'supplement_only' for r in result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--token-file', type=Path, default=ROOT / 'vk_token.txt')
    parser.add_argument('--subrequest-limit', type=int, choices=(32, 400), default=32)
    args = parser.parse_args()
    jobs = json.loads(args.plan.read_text(encoding='utf-8'))['jobs']
    keys = {(j['group_id'], j['year']) for j in jobs}
    if len(keys) != len(jobs) or any(type(gid) is not int or gid <= 0 or type(year) is not int
                                    for gid, year in keys):
        raise ValueError('Invalid or duplicate source-years')
    PartialPeriod.subrequest_limit = args.subrequest_limit
    return collect(jobs, args.output, args.token_file)


if __name__ == '__main__':
    raise SystemExit(main())

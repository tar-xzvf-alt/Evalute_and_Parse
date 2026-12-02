import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

from scripts.run_vk_collection_queue import run
from vk_collection import year_period


class QueueTests(unittest.TestCase):
    def test_resumes_after_interruption_without_fetching_completed_source(self):
        seen = []
        start, _ = year_period(2020)

        class Wall:
            def __init__(self, token):
                self.token = token
                self.session = self
                self.cancel = threading.Event()
                self.calls = 0

            def close(self):
                pass

            def call(self, method, *, owner_id, offset, count, filter):
                seen.append(owner_id)
                self.calls += 1
                if owner_id == -12 and not resume:
                    raise KeyboardInterrupt
                posts = [{'id': 1, 'date': start, 'text': '=text'}]
                return {'count': len(posts), 'items': posts[offset:offset + count]}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = root / 'queue'
            plan = root / 'plan.json'
            plan.write_text(json.dumps({'jobs': [
                {'group_id': gid, 'year': 2020, 'name': str(gid)} for gid in (11, 12)
            ]}), encoding='utf-8')
            resume = False
            with self.assertRaises(KeyboardInterrupt):
                run(plan, queue, lambda: 'test', Wall)
            seen.clear()
            resume = True
            self.assertEqual(run(plan, queue, lambda: 'test', Wall), 0)
            self.assertEqual(set(seen), {-12})
            state = json.loads((queue / 'queue.json').read_text(encoding='utf-8'))
            self.assertEqual([job['reused'] for job in state['jobs']], [True, False])
            self.assertEqual([job['records'] for job in state['jobs']], [1, 1])

    def test_missing_token_is_saved_as_blocker(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / 'plan.json'
            plan.write_text('{"jobs":[{"group_id":11,"year":2020,"name":"11"}]}', encoding='utf-8')
            output = root / 'out'
            self.assertEqual(run(plan, output, lambda: (root / 'missing').read_text()), 2)
            self.assertEqual(json.loads((output / 'queue.json').read_text(encoding='utf-8'))['status'],
                             'needs_vk_token')

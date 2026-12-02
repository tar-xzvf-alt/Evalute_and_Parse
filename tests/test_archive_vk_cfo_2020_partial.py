import threading
import unittest

from scripts.archive_vk_cfo_2020_partial import PartialPeriod
from vk_collection import CollectionError


class MissingPositionWall:
    def __init__(self, inconsistent=False, missing=(172,)):
        self.cancel = threading.Event()
        self.inconsistent = inconsistent
        self.missing = set(missing)
        self.items = [dict(id=i, date=400-i, owner_id=-1) for i in range(400)]

    def call(self, method, **params):
        offset, count = params['offset'], params['count']
        items = [p for p in self.items[offset:offset+count] if p['id'] not in self.missing]
        if self.inconsistent and offset == 151 and count == 100:
            items[-1] = self.items[251]
        return {'count': len(self.items), 'items': items}


class PartialPeriodTests(unittest.TestCase):
    def test_keeps_available_posts_before_and_after_missing_position(self):
        wall = MissingPositionWall()
        period = PartialPeriod(wall, 1, 100, 250)
        posts = list(period.posts())
        self.assertEqual(period.period_slots, 150)
        self.assertEqual(period.gaps, [172])
        self.assertEqual(posts, [p for p in wall.items if 100 <= p['date'] < 250 and p['id'] != 172])

    def test_rejects_short_page_if_split_replies_disagree(self):
        period = PartialPeriod(MissingPositionWall(inconsistent=True), 1, 100, 250)
        with self.assertRaisesRegex(CollectionError, 'Subpages disagree'):
            list(period.posts())

    def test_records_empty_interior_window_and_continues(self):
        missing = range(151, 251)
        wall = MissingPositionWall(missing=())
        period = PartialPeriod(wall, 1, 100, 350)
        wall.missing.update(missing)
        period.subrequest_limit = 400
        posts = list(period.posts())
        self.assertEqual(period.gaps, list(missing))
        self.assertEqual(posts, [p for p in wall.items
                                 if 100 <= p['date'] < 350 and p['id'] not in missing])

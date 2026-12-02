"""Descriptive source/year shares; no fitting, thresholds, or statistical tests."""
from collections import Counter
import math

ASSESSMENTS = ('positive', 'negative', 'mixed', 'unassessable')
TOPIC_SETS = {'all': None, **{str(k): [k] for k in range(1, 9)},
              'wage_1_or_2': [1, 2], 'retail_2_or_3': [2, 3]}
RATIO_FIELDS = ('log_N', 'include_share', 'topic_share', 'q_positive', 'q_negative',
                'q_mixed', 'q_unassessable', 'c_negative')


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def source_indicators(rows, topic_sets=None):
    """Rows are one exact-deduplicated unit each, with final cascade decisions."""
    topic_sets = TOPIC_SETS if topic_sets is None else topic_sets
    seen = set()
    for row in rows:
        if row['id'] in seen:
            raise ValueError('duplicate publication unit')
        seen.add(row['id'])
        if type(row['include']) is not bool:
            raise ValueError('include must be a boolean')
        if row['include']:
            if row['assessment'] not in ASSESSMENTS:
                raise ValueError('included row requires one assessment')
            if len(set(row['topics'])) != len(row['topics']) or any(
                    type(t) is not int or not 1 <= t <= 8 for t in row['topics']):
                raise ValueError('invalid topics')
        elif row.get('assessment') is not None or row.get('topics'):
            raise ValueError('excluded row cannot carry B decisions')
    n = len(rows)
    included = [r for r in rows if r['include']]
    result = []
    for name, topics in topic_sets.items():
        eligible = included if topics is None else [r for r in included if set(r['topics']) & set(topics)]
        counts = Counter(r['assessment'] for r in eligible)
        total = len(eligible)
        signed = total - counts['unassessable']
        result.append({
            'topic_set': name, 'N': n, 'R': len(included), 'R_topic': total,
            **{'n_' + c: counts[c] for c in ASSESSMENTS},
            'signed_denominator': signed,
            'log_N': math.log(n) if n else None,
            'include_share': divide(len(included), n),
            'topic_share': divide(total, len(included)),
            **{'q_' + c: divide(counts[c], total) for c in ASSESSMENTS},
            'c_negative': divide(counts['negative'], signed),
            'truncated_all': sum(bool(r.get('truncated')) for r in rows),
            'truncated_included': sum(bool(r.get('truncated')) for r in included),
            'empty_topics_included': sum(not r['topics'] for r in included),
            'denominator_status': 'nonzero_minimum_not_approved' if total else 'zero',
        })
    return result


def regional_indicators(source_rows, required_groups):
    """Equal source weights; missing or undefined values stay undefined."""
    actual = {r['group_id'] for r in source_rows}
    if len(actual) != len(source_rows):
        raise ValueError('duplicate source')
    if not actual <= set(required_groups):
        raise ValueError('unexpected source')
    complete = actual == set(required_groups)
    result = {'source_count': len(source_rows), 'expected_source_count': len(required_groups),
              'sources_complete': complete, 'source_ids': sorted(actual)}
    for field in RATIO_FIELDS:
        values = [r[field] for r in source_rows]
        result[field] = (sum(values) / len(values)
                         if complete and values and all(v is not None for v in values) else None)
    for field in ['N', 'R', 'R_topic', 'signed_denominator',
                  *['n_' + c for c in ASSESSMENTS],
                  'truncated_all', 'truncated_included', 'empty_topics_included']:
        result['sum_' + field] = sum(r[field] for r in source_rows)
    result['minimum_source_R_topic'] = min((r['R_topic'] for r in source_rows), default=None)
    result['support_status'] = 'counts_only_minimum_not_approved'
    return result

"""Descriptive diagnostics of frozen source/year shares, not an inferential gate."""
from collections import defaultdict
import math

from src.publication_indicators import ASSESSMENTS, regional_indicators

THRESHOLDS = (0, 20, 30, 50, 100, 200)


def validate_source(row):
    for key in ['N', 'R', 'R_topic', 'signed_denominator', *['n_' + c for c in ASSESSMENTS]]:
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError('nonnegative integer counts required')
    if not row['R_topic'] <= row['R'] <= row['N']:
        raise ValueError('inconsistent denominators')
    if sum(row['n_' + c] for c in ASSESSMENTS) != row['R_topic']:
        raise ValueError('class counts do not sum to topic denominator')
    if row['signed_denominator'] != row['R_topic'] - row['n_unassessable']:
        raise ValueError('inconsistent signed denominator')
    for c in ASSESSMENTS:
        value = row['q_' + c]
        expected = row['n_' + c] / row['R_topic'] if row['R_topic'] else None
        if expected is None:
            if value is not None:
                raise ValueError('zero denominator requires missing share')
        elif value is None or not math.isfinite(value) or abs(value - expected) > 1e-12:
            raise ValueError('share does not match counts')
    expected = row['n_negative'] / row['signed_denominator'] if row['signed_denominator'] else None
    if expected is None:
        if row['c_negative'] is not None:
            raise ValueError('zero signed denominator requires missing share')
    elif row['c_negative'] is None or not math.isfinite(row['c_negative']) or abs(row['c_negative'] - expected) > 1e-12:
        raise ValueError('conditional share does not match counts')


def pair_diagnostics(source_rows, required_groups):
    if not source_rows:
        raise ValueError('source context is required')
    if len(required_groups) != 2 or len(set(required_groups)) != 2:
        raise ValueError('pilot requires exactly two fixed sources')
    for row in source_rows:
        validate_source(row)
    contexts = {(r['region'], r['year'], r['topic_set']) for r in source_rows}
    if len(contexts) != 1:
        raise ValueError('one region/year/topic per pair')
    source_rows = sorted(source_rows, key=lambda r: r['group_id'])
    regional = regional_indicators(source_rows, required_groups)
    complete = regional['sources_complete']
    region, year, topic = next(iter(contexts))
    minimum = lambda key: min(r[key] for r in source_rows) if complete else None
    difference = lambda key: (100 * abs(source_rows[0][key] - source_rows[1][key])
                              if complete and all(r[key] is not None for r in source_rows) else None)
    total = regional['sum_R_topic']
    signed = regional['sum_signed_denominator']
    pooled = regional['sum_n_negative'] / total if total and complete else None
    pooled_conditional = regional['sum_n_negative'] / signed if signed and complete else None
    result = {
        'region': region, 'year': year, 'topic_set': topic,
        'sources_complete': complete, 'source_ids': regional['source_ids'],
        'minimum_source_R_topic': minimum('R_topic'),
        'minimum_source_signed_denominator': minimum('signed_denominator'),
        'sum_R_topic': total, 'sum_signed_denominator': signed,
        'negative_equal_sources': regional['q_negative'],
        'negative_pooled_counts_diagnostic': pooled,
        'equal_minus_pooled_pp': (100 * (regional['q_negative'] - pooled)
                                 if regional['q_negative'] is not None and pooled is not None else None),
        'conditional_negative_equal_sources': regional['c_negative'],
        'conditional_negative_pooled_counts_diagnostic': pooled_conditional,
        'conditional_minus_primary_pp': (100 * (regional['c_negative'] - regional['q_negative'])
                                         if regional['c_negative'] is not None and regional['q_negative'] is not None else None),
        'unassessable_equal_sources': regional['q_unassessable'],
        'mixed_equal_sources': regional['q_mixed'],
        'negative_gap_pp': difference('q_negative'),
        'conditional_negative_gap_pp': difference('c_negative'),
        'unassessable_gap_pp': difference('q_unassessable'),
        'mixed_gap_pp': difference('q_mixed'),
        'topic_share_gap_pp': difference('topic_share'),
        'include_share_gap_pp': difference('include_share'),
        'assessment_total_variation_pp': (
            50 * sum(abs(source_rows[0]['q_' + c] - source_rows[1]['q_' + c]) for c in ASSESSMENTS)
            if complete and all(r['R_topic'] > 0 for r in source_rows) else None),
        'one_label_change_in_smaller_source_pp': (100 / minimum('R_topic') if minimum('R_topic') else None),
        'one_label_change_in_regional_mean_pp': (50 / minimum('R_topic') if minimum('R_topic') else None),
        'formal_eligibility_rule_chosen': False,
    }
    for i, row in enumerate(source_rows, 1):
        for key in ['group_id', 'N', 'R', 'R_topic', 'signed_denominator', 'q_negative',
                    'q_unassessable', 'q_mixed', 'c_negative', 'retained_fraction',
                    'empty_topics_included', 'truncated_included']:
            if key in row:
                result[f'source{i}_{key}'] = row[key]
    return result


def threshold_scenarios(pairs, source_rows, thresholds=THRESHOLDS, years=range(2020, 2025)):
    """Inclusive hypothetical minimum in EACH source; no automatic choice."""
    if any(type(t) is not int or t < 0 for t in thresholds):
        raise ValueError('minimum must be a nonnegative integer')
    years = set(years)
    values = []
    for topic in sorted({r['topic_set'] for r in pairs}):
        selected = [r for r in pairs if r['topic_set'] == topic]
        sources = [r for r in source_rows if r['topic_set'] == topic]
        for denominator in ['R_topic', 'signed_denominator']:
            minimum_key = 'minimum_source_' + denominator
            for minimum in thresholds:
                passed = [r for r in selected if r['sources_complete']
                          and r[minimum_key] is not None and r[minimum_key] > 0
                          and r[minimum_key] >= minimum]
                panels = defaultdict(set)
                for row in passed:
                    panels[row['region']].add(row['year'])
                values.append({
                    'topic_set': topic, 'denominator': denominator, 'hypothetical_minimum': minimum,
                    'source_cells_total': len(sources),
                    'source_cells_passing': sum(r[denominator] > 0 and r[denominator] >= minimum for r in sources),
                    'regional_pairs_total': len(selected), 'regional_pairs_passing': len(passed),
                    'regional_pairs_excluded': len(selected) - len(passed),
                    'regions_with_complete_year_window': sum(years <= actual for actual in panels.values()),
                    'excluded_region_years': [f"{r['region']}:{r['year']}" for r in selected if r not in passed],
                    'approved_minimum': False,
                })
    return values

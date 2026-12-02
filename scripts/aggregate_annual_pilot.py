"""Verify frozen inference and make descriptive restricted-pilot tables, no Rosstat."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.publication_indicators import ASSESSMENTS, TOPIC_SETS, source_indicators, regional_indicators


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def csv_save(path, values):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def aggregate(pilot):
    output = pilot / 'aggregation_v1'
    assert not output.exists(), 'Refuse overwrite of completed or partial aggregation'
    protocol = json.loads((pilot / 'frozen_pilot_protocol.json').read_text())
    prepared = json.loads((pilot / 'preparation_summary.json').read_text())
    infer = pilot / 'inference_v1'
    status = json.loads((infer / 'status.json').read_text())
    assert status['status'] == 'completed'
    assert sha(pilot / 'inputs.jsonl') == prepared['inputs_sha256'] == status['input_sha256']
    assert sha(pilot / 'frozen_pilot_protocol.json') == prepared['protocol_sha256'] == status['protocol_sha256']
    assert status['models'] == protocol['models']
    assert status['topic_thresholds'] == protocol['thresholds_B']
    for task in ['A', 'B']:
        assert sha(infer / (task + '_predictions.jsonl')) == status['stages'][task]['sha256']
    a = list(rows(infer / 'A_predictions.jsonl'))
    b = list(rows(infer / 'B_predictions.jsonl'))
    a_by_id = {r['id']: r for r in a}
    b_by_id = {r['id']: r for r in b}
    assert len(a) == len(a_by_id) == prepared['selected_units']
    assert len(b) == len(b_by_id) == status['A_included']
    assert set(b_by_id) == {r['id'] for r in a if r['include']}
    for prediction in a:
        assert type(prediction['include']) is bool
        p = prediction['probability_include']
        assert math.isfinite(p) and 0 <= p <= 1
        if abs(p - .5) > 1e-6:
            assert prediction['include'] == (p > .5)
        assert prediction['truncated'] == (prediction['token_length'] > 512)
    for prediction in b:
        assessment = prediction['assessment_probabilities']
        topics = prediction['topic_probabilities']
        assert len(assessment) == 4 and len(topics) == 8
        assert all(math.isfinite(p) and 0 <= p <= 1 for p in assessment + topics)
        assert abs(sum(assessment) - 1) < 1e-5
        assert prediction['assessment'] == ASSESSMENTS[max(range(4), key=lambda i: assessment[i])]
        assert prediction['topics'] == [i for i, p in enumerate(topics, 1) if p >= protocol['thresholds_B'][i - 1]]
    groups = defaultdict(list)
    seen = set()
    with (pilot / 'source_year_coverage.csv').open(encoding='utf-8') as stream:
        coverage = list(csv.DictReader(stream))
    cover = {(int(r['group_id']), int(r['year'])): r for r in coverage}
    required = defaultdict(set)
    for c in coverage:
        required[c['region']].add(int(c['group_id']))
    for record in rows(pilot / 'inputs.jsonl'):
        key = record['id']
        assert key not in seen and key in a_by_id
        seen.add(key)
        pred = a_by_id[key]
        decision = b_by_id.get(key)
        groups[(record['group_id'], record['year'])].append({
            'id': key, 'include': pred['include'], 'truncated': pred['truncated'],
            'assessment': decision['assessment'] if decision else None,
            'topics': decision['topics'] if decision else [],
        })
    assert seen == set(a_by_id)
    source_values = []
    for (group, year), units in sorted(groups.items()):
        c = cover[(group, year)]
        assert len(units) == int(c['retained_units'])
        for value in source_indicators(units):
            value.update(region=c['region'], group_id=group, year=year,
                         exact_units_before_exclusion=int(c['exact_units_before_exclusion']),
                         excluded_train_family_units=int(c['excluded_train_family_units']),
                         retained_fraction=float(c['retained_fraction_of_exact_units']))
            source_values.append(value)
    assert len(source_values) == 40 * len(TOPIC_SETS)
    regional = []
    for region in sorted(required):
        for year in range(2020, 2025):
            for topic in TOPIC_SETS:
                selected = [r for r in source_values if r['region'] == region and r['year'] == year and r['topic_set'] == topic]
                value = regional_indicators(selected, required[region])
                value.update(region=region, year=year, topic_set=topic)
                regional.append(value)
    assert len(regional) == 20 * len(TOPIC_SETS)
    # Independent direct-counter crosscheck, not a second call to the aggregation function.
    checks = 0
    for r in source_values:
        units = groups[(r['group_id'], r['year'])]
        chosen = [u for u in units if u['include'] and
                  (TOPIC_SETS[r['topic_set']] is None or any(t in TOPIC_SETS[r['topic_set']] for t in u['topics']))]
        assert r['R_topic'] == len(chosen)
        counts = Counter(u['assessment'] for u in chosen)
        for c in ASSESSMENTS:
            assert r['n_' + c] == counts[c]
            assert r['q_' + c] == (counts[c] / len(chosen) if chosen else None)
            checks += 2
        signed = sum(counts[c] for c in ASSESSMENTS if c != 'unassessable')
        assert r['c_negative'] == (counts['negative'] / signed if signed else None)
        checks += 2
    for r in regional:
        source = [s for s in source_values if all(s[k] == r[k] for k in ['region', 'year', 'topic_set'])]
        assert len(source) == 2 and r['sources_complete']
        for field in ['include_share', 'topic_share', 'q_positive', 'q_negative', 'q_mixed', 'q_unassessable', 'c_negative']:
            expected = None if any(s[field] is None for s in source) else (source[0][field] + source[1][field]) / 2
            assert r[field] == expected
            checks += 1
    all_values = [r for r in source_values if r['topic_set'] == 'all']
    summary = {
        'status': 'completed_descriptive_restricted_pilot_not_full_corpus',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'N': sum(r['N'] for r in all_values), 'R': sum(r['R'] for r in all_values),
        'counts_by_assessment': {c: sum(r['n_' + c] for r in all_values) for c in ASSESSMENTS},
        'truncated_all': sum(r['truncated_all'] for r in all_values),
        'truncated_included': sum(r['truncated_included'] for r in all_values),
        'empty_topics_included': sum(r['empty_topics_included'] for r in all_values),
        'source_years': 40, 'region_years': 20, 'topic_sets': TOPIC_SETS,
        'source_table_rows': len(source_values), 'region_table_rows': len(regional),
        'independent_scalar_checks': checks,
        'minimum_topic_source_denominator': min(r['R_topic'] for r in source_values if r['topic_set'] != 'all'),
        'zero_topic_source_denominators': sum(r['R_topic'] == 0 for r in source_values if r['topic_set'] != 'all'),
        'source_topic_denominators_below_30_descriptive_only': sum(r['R_topic'] < 30 for r in source_values if r['topic_set'] != 'all'),
        'small_denominator_cutoff_approved': False,
        'full_population_estimate': False, 'independent_accuracy_test': False,
        'rosstat_associations_computed': False, 'new_training': False, 'new_llm_calls': 0,
        'frozen_protocol_sha256': sha(pilot / 'frozen_pilot_protocol.json'),
        'input_sha256': sha(pilot / 'inputs.jsonl'),
        'A_predictions_sha256': sha(infer / 'A_predictions.jsonl'),
        'B_predictions_sha256': sha(infer / 'B_predictions.jsonl'),
    }
    assert summary['N'] == 209265
    assert summary['R'] == status['A_included'] == sum(summary['counts_by_assessment'].values())
    output.mkdir()
    save(output / 'source_year_indicators.json', source_values)
    save(output / 'region_year_indicators.json', regional)
    csv_save(output / 'source_year_indicators.csv', source_values)
    csv_save(output / 'region_year_indicators.csv', regional)
    save(output / 'summary.json', summary)
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    guide = wb.active
    guide.title = 'Начать здесь'
    guide.append(['Поле / вопрос', 'Смысл'])
    for values in [
        ['Статус', 'Ограниченный описательный пилот; исключены обучающие семейства. Не полный годовой поток и не независимый тест точности.'],
        ['Основной показатель', 'q_negative: отрицательные / все релевантные с выбранными темами. Четыре q-доли суммируются в1.'],
        ['Проверка устойчивости', 'c_negative: отрицательные / (положительные+отрицательные+смешанные).'],
        ['Объёмы', 'N — входы; R — включённые A; R_topic — включённые с темой/объединением. n_* — четыре исходных количества.'],
        ['Темы', 'all — все релевантные;1–8 — отдельные темы;wage_1_or_2 иretail_2_or_3 — объединения без двойного счёта.'],
        ['Региональные доли', 'Среднее долей двух источников с равными весами, не доля из объединённых количеств. sum_* — только суммарные технические количества.'],
        ['Пустое значение', 'Знаменатель отсутствует или нулевой; не заменять нулём. Минимальный достаточный тематический объём ещё не утверждён.'],
        ['Предупреждение', 'Оценка относится к публикации целиком, не к отдельной теме. Вероятности не использованы как готовые доли распространённости.'],
        ['Предыдущие наборы', 'Часть сохранённых семейств принадлежит validation/раскрытомуtest. Новая настройка по ним не проводилась.'],
        ['Росстат', 'Связи со статистикой не рассчитывались. Не причинный вывод, не прогноз и не доля населения с неблагоприятными условиями.'],
    ]:
        guide.append(values)
    for name, values in [('Регионы_всё', [r for r in regional if r['topic_set'] == 'all']),
                         ('Регионы_темы', [r for r in regional if r['topic_set'] != 'all']),
                         ('Источники', source_values), ('Потери', coverage)]:
        s = wb.create_sheet(name)
        s.append(list(values[0]))
        for r in values:
            s.append([json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for v in r.values()])
        s.freeze_panes = 'B2'
        s.auto_filter.ref = s.dimensions
    for s in wb:
        s.sheet_view.showGridLines = False
        for column in range(1, s.max_column + 1):
            s.column_dimensions[s.cell(1, column).column_letter].width = 24
        for cells in s:
            for cell in cells:
                if isinstance(cell.value, str):
                    cell.data_type = 's'
                cell.alignment = Alignment(wrap_text=True, vertical='top')
        for cell in s[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='243746')
    guide.column_dimensions['B'].width = 110
    wb.save(output / 'annual_pilot.xlsx')
    check = load_workbook(output / 'annual_pilot.xlsx', read_only=True)
    assert check['Регионы_всё'].max_row == 21
    assert check['Источники'].max_row == 441
    for s in check:
        for cells in s:
            assert all(c.data_type != 'f' for c in cells)
    check.close()
    report = '# Ограниченный годовой пилот: описательные результаты\n\n'
    report += f"Обработано **{summary['N']:,}** единиц; A включила **{summary['R']:,}** ({summary['R']/summary['N']:.1%}). Это суммарная доля потока, не равновесовое среднее региональных долей.\n\n"
    report += 'Исключены31798единиц обучающих семейств; оставшийся поток не является полным годовым корпусом. Ниже — равные веса двух источников, четыре оценки целых публикаций.\n\n'
    report += '| Регион | Год | N | R | Релевантная доля | Положительная | Отрицательная | Смешанная | Знак не определён |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in regional:
        if r['topic_set'] != 'all':
            continue
        percentage = lambda v: 'нет' if v is None else f'{100*v:.1f}%'
        report += f"|{r['region']}|{r['year']}|{r['sum_N']}|{r['sum_R']}|" + '|'.join(
            percentage(r[k]) for k in ['include_share', 'q_positive', 'q_negative', 'q_mixed', 'q_unassessable']) + '|\n'
    report += f"\nУсечённых входов: {summary['truncated_all']}; среди включённых: {summary['truncated_included']}. Включённых без тем: {summary['empty_topics_included']}. Независимых скалярных сверок агрегации: {checks}.\n\n"
    report += 'Тематические показатели и условная отрицательная доля — вannual_pilot.xlsx/CSV/JSON. Минимальные тематические объёмы не утверждены: малые числа показаны для контроля, не получают научный допуск автоматически. Никаких Росстат-корреляций, нового обучения или LLM-вызовов. Не независимая проверка точности и не причинный вывод.\n'
    (output / 'report.md').write_text(report, encoding='utf-8')
    (output / 'aggregation_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (output / 'indicator_code_snapshot.py').write_bytes((ROOT / 'src/publication_indicators.py').read_bytes())
    save(output / 'artifact_hashes.json', {p.name: sha(p) for p in output.iterdir() if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    aggregate(parser.parse_args().pilot)

"""Audit existing annual tables only: support, two-source gaps and exclusions."""
import argparse
import base64
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.indicator_readiness import THRESHOLDS, pair_diagnostics, threshold_scenarios
from src.publication_indicators import TOPIC_SETS

SHORT = {'Нижегородская область': 'Нижегородская', 'Республика Марий Эл': 'Марий Эл',
         'Саратовская область': 'Саратовская', 'Удмуртская Республика': 'Удмуртия'}
TOPICS = {'all': 'Вся релевантная повестка', '1': 'Труд', '2': 'Доходы/цены',
          '3': 'Предприятия', '4': 'Жильё/ЖКХ', '5': 'Транспорт/городская среда',
          '6': 'Медицина/образование/поддержка', '7': 'Экология', '8': 'Прочее',
          'wage_1_or_2': 'Труд или доходы (1∪2)', 'retail_2_or_3': 'Доходы или предприятия (2∪3)'}
MAIN = ['all', '1', 'wage_1_or_2', 'retail_2_or_3']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def csv_save(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                          for k, v in r.items()} for r in rows)


def plots(out, pairs, scenarios, coverage, source_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    figures = out / 'figures'
    figures.mkdir()
    contexts = sorted({(r['region'], r['year']) for r in pairs})
    labels = [f'{SHORT[region]}, {year}' for region, year in contexts]
    lookup = {(r['region'], r['year'], r['topic_set']): r for r in pairs}
    selected_topics = [k for k in TOPIC_SETS if k != 'all']
    matrix = np.array([[lookup[(region, year, topic)]['minimum_source_R_topic']
                        for topic in selected_topics] for region, year in contexts])
    fig, ax = plt.subplots(figsize=(14, 10))
    image = ax.imshow(matrix, aspect='auto', cmap='YlGnBu', norm=LogNorm(vmin=max(1, matrix.min()), vmax=matrix.max()))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=8,
                    color='white' if matrix[i, j] > 500 else '#18242c')
    ax.set_yticks(range(20), labels)
    ax.set_xticks(range(len(selected_topics)), [TOPICS[k] for k in selected_topics], rotation=35, ha='right')
    ax.set_title('Сколько текстов темы есть у меньшего из двух источников\n'
                 'Число — минимум R(K) по паре; логарифмический цвет, не оценка качества')
    fig.colorbar(image, ax=ax, label='Публикаций в меньшем источнике')
    fig.tight_layout()
    fig.savefig(figures / '01_support.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, denominator, title in zip(axes, ['R_topic', 'signed_denominator'],
                                     ['Основная доля: все оценки', 'Условная доля: без неопределённых']):
        for topic in MAIN:
            values = [r for r in scenarios if r['topic_set'] == topic and r['denominator'] == denominator]
            ax.plot([r['hypothetical_minimum'] for r in values],
                    [r['regional_pairs_passing'] for r in values], marker='o', label=TOPICS[topic])
        ax.set_title(title)
        ax.set_xlabel('Предполагаемый минимум В КАЖДОМ источнике')
        ax.set_xticks(THRESHOLDS)
        ax.set_ylim(-.5, 20.5)
        ax.set_yticks(range(0, 21, 2))
        ax.grid(alpha=.25)
    axes[0].set_ylabel('Сохраняется регион-лет из 20')
    axes[1].legend(fontsize=8, loc='lower left')
    fig.suptitle('Что меняется при разных минимальных объёмах\n'
                 'Это сценарии для обсуждения; ни один порог ещё не выбран')
    fig.tight_layout()
    fig.savefig(figures / '02_threshold_scenarios.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(17, 10), sharey=True)
    for ax, topic in zip(axes, MAIN):
        for i, (region, year) in enumerate(contexts):
            r = lookup[(region, year, topic)]
            a, b = 100 * r['source1_q_negative'], 100 * r['source2_q_negative']
            ax.plot([a, b], [i, i], color='#b6bbc1', linewidth=1.5)
            ax.scatter([a], [i], color='#2166ac', s=27, zorder=3)
            ax.scatter([b], [i], color='#b35806', s=27, zorder=3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(TOPICS[topic], fontsize=10)
        ax.set_xlabel('Отрицательных, %')
        ax.grid(axis='x', alpha=.25)
    axes[0].set_yticks(range(20), labels)
    axes[0].invert_yaxis()
    fig.suptitle('Два источника одного региона могут описывать разную повестку\n'
                 'Синий — меньший ID, оранжевый — больший ID; линия соединяет пару, не доверительный интервал')
    fig.tight_layout()
    fig.savefig(figures / '03_source_gaps.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 9), sharey=True)
    for i, (region, year) in enumerate(contexts):
        r = lookup[(region, year, 'all')]
        a, b = 100 * r['source1_q_unassessable'], 100 * r['source2_q_unassessable']
        axes[0].plot([a, b], [i, i], color='#b6bbc1')
        axes[0].scatter(a, i, color='#2166ac', s=30)
        axes[0].scatter(b, i, color='#b35806', s=30)
        axes[1].barh(i, r['conditional_minus_primary_pp'], color='#7570b3')
    axes[0].set_yticks(range(20), labels)
    axes[0].invert_yaxis()
    axes[0].set_title('Неопределённые оценки в двух источниках')
    axes[0].set_xlabel('Доля, %')
    axes[0].set_xlim(0, 100)
    axes[1].set_title('Насколько условная отрицательная доля выше основной')
    axes[1].set_xlabel('C₋ − Q₋, процентных пунктов; равные веса')
    for ax in axes:
        ax.grid(axis='x', alpha=.25)
    fig.suptitle('Знаменатель меняет смысл показателя, а не качество модели')
    fig.tight_layout()
    fig.savefig(figures / '04_unassessable.png', dpi=150)
    plt.close(fig)

    source_contexts = sorted({(r['region'], r['group_id']) for r in coverage})
    cover = {(r['group_id'], r['year']): r for r in coverage}
    losses = np.array([[100 * (1 - cover[(group, year)]['retained_fraction_of_exact_units'])
                        for year in range(2020, 2025)] for region, group in source_contexts])
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(losses, aspect='auto', cmap='OrRd', vmin=0, vmax=50)
    for i in range(8):
        for j in range(5):
            ax.text(j, i, f'{losses[i, j]:.1f}%', ha='center', va='center',
                    color='white' if losses[i, j] > 30 else '#242424')
    ax.set_yticks(range(8), [f'{SHORT[region]} · {group}' for region, group in source_contexts])
    ax.set_xticks(range(5), range(2020, 2025))
    ax.set_title('Какую часть source/year-потока исключили обучающие семейства\n'
                 'База — единицы после точного dedup; содержание исключённых здесь не оценивалось')
    fig.colorbar(image, ax=ax, label='Исключено, %')
    fig.tight_layout()
    fig.savefig(figures / '05_exclusion.png', dpi=150)
    plt.close(fig)


def main(pilot, output):
    pilot, output = pilot.resolve(), output.resolve()
    assert not output.exists(), 'Refuse overwrite; use a new audit version'
    aggregation = pilot / 'aggregation_v1'
    for name, h in json.loads((aggregation / 'artifact_hashes.json').read_text()).items():
        assert sha(aggregation / name) == h, name
    sources = json.loads((aggregation / 'source_year_indicators.json').read_text())
    regions = json.loads((aggregation / 'region_year_indicators.json').read_text())
    summary_before = json.loads((aggregation / 'summary.json').read_text())
    assert len(sources) == 440 and len(regions) == 220
    required = defaultdict(set)
    grouped = defaultdict(list)
    for r in sources:
        required[r['region']].add(r['group_id'])
        grouped[(r['region'], r['year'], r['topic_set'])].append(r)
    assert len(required) == 4 and all(len(s) == 2 for s in required.values())
    assert len(grouped) == 220
    pairs = [pair_diagnostics(values, required[region])
             for (region, year, topic), values in sorted(grouped.items())]
    assert all(r['sources_complete'] for r in pairs)
    scenarios = threshold_scenarios(pairs, sources)
    with (pilot / 'source_year_coverage.csv').open(encoding='utf-8') as stream:
        coverage = list(csv.DictReader(stream))
    for row in coverage:
        for key in row:
            if key == 'region':
                continue
            row[key] = float(row[key]) if key == 'retained_fraction_of_exact_units' else int(row[key])
        row['excluded_fraction'] = 1 - row['retained_fraction_of_exact_units']
    assert len(coverage) == 40
    all_source = [r for r in sources if r['topic_set'] == 'all']
    assert sum(r['N'] for r in all_source) == summary_before['N'] == 209265
    assert sum(r['R'] for r in all_source) == summary_before['R'] == 79915
    quality = []
    for r in all_source:
        quality.append({
            'region': r['region'], 'year': r['year'], 'group_id': r['group_id'],
            'N': r['N'], 'R': r['R'], 'include_share': r['include_share'],
            'unassessable_share': r['q_unassessable'], 'mixed_share': r['q_mixed'],
            'empty_topics_count': r['empty_topics_included'],
            'empty_topics_share_of_included': r['empty_topics_included'] / r['R'] if r['R'] else None,
            'truncated_all_count': r['truncated_all'],
            'truncated_included_count': r['truncated_included'],
            'truncated_share_of_included': r['truncated_included'] / r['R'] if r['R'] else None,
            'retained_fraction': r['retained_fraction'],
        })
    # Independent recalculation of the key pair arithmetic and hypothetical counts.
    independent_checks = 0
    for p in pairs:
        values = grouped[(p['region'], p['year'], p['topic_set'])]
        assert p['minimum_source_R_topic'] == min(r['R_topic'] for r in values)
        assert abs(p['negative_gap_pp'] - 100 * abs(values[0]['n_negative'] / values[0]['R_topic']
                                                   - values[1]['n_negative'] / values[1]['R_topic'])) < 1e-10
        assert abs(p['negative_equal_sources'] - sum(r['n_negative'] / r['R_topic'] for r in values) / 2) < 1e-12
        independent_checks += 3
    for scenario in scenarios:
        denominator = scenario['denominator']
        topic = scenario['topic_set']
        qualifying = [values for (region, year, k), values in grouped.items() if k == topic
                      and all(r[denominator] > 0 and r[denominator] >= scenario['hypothetical_minimum'] for r in values)]
        assert len(qualifying) == scenario['regional_pairs_passing']
        independent_checks += 1
    inputs = [aggregation / n for n in ['source_year_indicators.json', 'region_year_indicators.json', 'summary.json',
                                       'annual_pilot.xlsx', 'artifact_hashes.json']]
    inputs += [pilot / 'source_year_coverage.csv', pilot / 'frozen_pilot_protocol.json',
               ROOT / 'src/indicator_readiness.py', Path(__file__).resolve()]
    if (ROOT / 'interim_work/main.pdf').exists():
        inputs.append(ROOT / 'interim_work/main.pdf')
    input_sha = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    output.mkdir()
    save(output / 'audit_protocol.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'existing restricted pilot only; no inference, labels, training or Rosstat',
        'thresholds': list(THRESHOLDS), 'threshold_rule': 'inclusive minimum in EACH fixed source; nonzero required',
        'primary_denominator': 'R_topic', 'conditional_denominator': 'signed_denominator',
        'gaps': 'absolute percentage-point difference; no statistical significance claim',
        'distribution_distance': 'half sum absolute differences of four shares, in percentage points',
        'pooled_counts': 'descriptive weighting diagnostic, not an approved replacement of equal source weights',
        'one_label_sensitivity': 'change in one class label at fixed denominator; not a confidence interval',
        'eligibility_rule_selected': False, 'small_denominator_cutoff_selected': False,
        'input_sha256': input_sha,
    })
    summaries = []
    for topic in TOPIC_SETS:
        selected = [r for r in pairs if r['topic_set'] == topic]
        summaries.append({
            'topic_set': topic, 'topic_name': TOPICS[topic],
            'minimum_of_smaller_source_count': min(r['minimum_source_R_topic'] for r in selected),
            'median_of_smaller_source_count': statistics.median(r['minimum_source_R_topic'] for r in selected),
            'minimum_signed_smaller_source_count': min(r['minimum_source_signed_denominator'] for r in selected),
            'median_negative_gap_pp': statistics.median(r['negative_gap_pp'] for r in selected),
            'maximum_negative_gap_pp': max(r['negative_gap_pp'] for r in selected),
            'maximum_weighting_shift_abs_pp': max(abs(r['equal_minus_pooled_pp']) for r in selected),
            'maximum_conditional_minus_primary_pp': max(r['conditional_minus_primary_pp'] for r in selected
                                                        if r['conditional_minus_primary_pp'] is not None),
        })
    all_pairs = [r for r in pairs if r['topic_set'] == 'all']
    summary = {
        'status': 'descriptive_audit_completed_no_rule_selected',
        'source_cells': 40, 'regional_pairs': 20, 'pair_topic_rows': len(pairs),
        'threshold_scenario_rows': len(scenarios),
        'independent_scalar_checks': independent_checks,
        'min_retained_fraction': min(r['retained_fraction_of_exact_units'] for r in coverage),
        'max_retained_fraction': max(r['retained_fraction_of_exact_units'] for r in coverage),
        'overall_excluded_fraction': sum(r['excluded_train_family_units'] for r in coverage)
                                    / sum(r['exact_units_before_exclusion'] for r in coverage),
        'all_topic_min_negative_gap_pp': min(r['negative_gap_pp'] for r in all_pairs),
        'all_topic_median_negative_gap_pp': statistics.median(r['negative_gap_pp'] for r in all_pairs),
        'all_topic_max_negative_gap_pp': max(r['negative_gap_pp'] for r in all_pairs),
        'min_source_unassessable_share': min(r['unassessable_share'] for r in quality),
        'max_source_unassessable_share': max(r['unassessable_share'] for r in quality),
        'max_source_empty_topics_share': max(r['empty_topics_share_of_included'] for r in quality),
        'max_source_truncated_included_share': max(r['truncated_share_of_included'] for r in quality),
        'topic_summary': summaries,
        'cutoff_chosen': False, 'sources_dropped': False, 'new_training': False,
        'new_inference': False, 'new_llm_calls': 0, 'rosstat_associations_computed': False,
    }
    for name, values in [('source_pairs', pairs), ('threshold_scenarios', scenarios),
                         ('source_quality', quality), ('exclusion_coverage', coverage), ('topic_summary', summaries)]:
        save(output / (name + '.json'), values)
        csv_save(output / (name + '.csv'), values)
    save(output / 'summary.json', summary)
    plots(output, pairs, scenarios, coverage, sources)
    write_report(output, summary, pairs, scenarios, quality, coverage)
    write_workbook(output, summary, pairs, scenarios, quality, coverage, sources)
    for name, expected in input_sha.items():
        assert sha(ROOT / name) == expected, name
    save(output / 'verification.json', {'status': 'passed', 'independent_scalar_checks': independent_checks,
                                        'original_input_hashes_unchanged': True,
                                        'eligibility_rule_chosen': False, 'rosstat_associations_computed': False})
    (output / 'audit_script_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (output / 'diagnostic_code_snapshot.py').write_bytes((ROOT / 'src/indicator_readiness.py').read_bytes())
    all_files = [p for p in output.rglob('*') if p.is_file() and p.name != 'artifact_hashes.json']
    save(output / 'artifact_hashes.json', {str(p.relative_to(output)): sha(p) for p in all_files})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def write_report(out, summary, pairs, scenarios, quality, coverage):
    def fmt(value, decimals=1):
        return 'нет' if value is None else f'{value:.{decimals}f}'.replace('.', ',')
    lines = [
        '# Можно ли переходить от годовых таблиц к исследованию связей?',
        '',
        '**Описательный аудит ограниченного пилота, 19.11.2026.** Проверены 40 сочетаний «источник × год» '
        'и 20 регион-лет по 11 наборам тем. Модели, метки и годовые показатели не менялись. '
        'Ни один порог или источник не выбран/исключён автоматически. Связи с Росстатом не рассчитывались.',
        '',
        '## 1. Главное',
        '',
        f"- Между двумя источниками одного региона различие общей отрицательной доли составляет "
        f"**{fmt(summary['all_topic_min_negative_gap_pp'])}–{fmt(summary['all_topic_max_negative_gap_pp'])} п.п.**, "
        f"медиана {fmt(summary['all_topic_median_negative_gap_pp'])} п.п. Это разные публикационные повестки, "
        'не доказательство ошибки одного из источников.',
        f"- Доля неопределённых оценок по отдельным источникам/годам — "
        f"**{fmt(100*summary['min_source_unassessable_share'])}–{fmt(100*summary['max_source_unassessable_share'])}%**. "
        'Поэтому основной и условный отрицательные показатели отвечают заметно разным вопросам.',
        f"- Исключено {fmt(100*summary['overall_excluded_fraction'])}% единиц исходного dedup-потока; "
        f"по отдельным source/year сохраняется {fmt(100*summary['min_retained_fraction'])}–"
        f"{fmt(100*summary['max_retained_fraction'])}%. Содержательный знак исключённой части не восстанавливался.",
        f"- Максимальная доля включённых без тем у одного источника/года — "
        f"{fmt(100*summary['max_source_empty_topics_share'])}%; усечённых среди включённых — "
        f"{fmt(100*summary['max_source_truncated_included_share'])}%. Пустые темы не подменены запасной меткой.",
        '',
        '## 2. Сколько наблюдений сохраняется при разных объёмах',
        '',
        'Порог проверяется **в каждом из двух источников**, а не по сумме региона. '
        '«0» означает отсутствие дополнительного минимума при ненулевом знаменателе. '
        'Все сценарии ниже предложены для обсуждения, а не являются научно обоснованными границами точности.',
        '',
        '| Набор тем | Минимум каждого источника | Основная доля: регион-лет из 20 | Полных регионов × 5 лет | Условная доля: регион-лет из 20 |',
        '|---|---:|---:|---:|---:|',
    ]
    lookup = {(r['topic_set'], r['denominator'], r['hypothetical_minimum']): r for r in scenarios}
    for topic in MAIN:
        for threshold in THRESHOLDS:
            a, b = lookup[(topic, 'R_topic', threshold)], lookup[(topic, 'signed_denominator', threshold)]
            lines.append(f"|{TOPICS[topic]}|{threshold}|{a['regional_pairs_passing']}|"
                         f"{a['regions_with_complete_year_window']}|{b['regional_pairs_passing']}|")
    lines += [
        '',
        'Условный показатель требует поддержки среди положительных, отрицательных и смешанных; '
        'большое общее число темы ещё не гарантирует достаточного условного знаменателя. '
        'Полные списки сохраняющихся/теряемых регион-лет — в Excel/JSON. '
        'Если сравниваются основная и условная доли, нужно дополнительно показывать их на одном '
        'пересечении пригодных регион-лет: иначе меняется и определение, и состав наблюдений.',
        '',
        '![Размеры тематических групп](figures/01_support.png)',
        '',
        '![Сценарии минимального объёма](figures/02_threshold_scenarios.png)',
        '',
        '### Размеры и расхождения по всем темам',
        '',
        '| Тема | Минимум в меньшем источнике | Медиана такого объёма | Минимум без неопределённых | Медиана разницы отрицательных, п.п. | Максимум разницы, п.п. |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for r in summary['topic_summary']:
        lines.append(f"|{r['topic_name']}|{r['minimum_of_smaller_source_count']}|"
                     f"{fmt(r['median_of_smaller_source_count'],0)}|{r['minimum_signed_smaller_source_count']}|"
                     f"{fmt(r['median_negative_gap_pp'])}|{fmt(r['maximum_negative_gap_pp'])}|")
    lines += [
        '',
        'При фиксированном знаменателе 18 смена одной метки меняет долю источника на 5,6 п.п., '
        'а равновесовое среднее пары — на 2,8 п.п. Это арифметическая чувствительность, не доверительный интервал. '
        'Даже большой знаменатель не устраняет систематические ошибки модели или зависимость повторяющихся сюжетов.',
        '',
        '## 3. Расхождения источников и роль весов',
        '',
        'Большие расхождения не дают основания оставить «более удобный» источник. Они могут быть связаны '
        'с разными редакционными задачами, тематикой, отбором A и ошибками B. Это причины для проверки, не установленные объяснения.',
        '',
        '![Разница двух источников](figures/03_source_gaps.png)',
        '',
        '| Набор тем | Регион/год | ID источников | R(K) источников | Отрицательная доля источников | Разница, п.п. |',
        '|---|---|---|---|---|---:|',
    ]
    for topic in MAIN:
        worst = sorted([r for r in pairs if r['topic_set'] == topic], key=lambda r: r['negative_gap_pp'], reverse=True)[:3]
        for r in worst:
            lines.append(f"|{TOPICS[topic]}|{SHORT[r['region']]} {r['year']}|"
                         f"{r['source1_group_id']} / {r['source2_group_id']}|"
                         f"{r['source1_R_topic']} / {r['source2_R_topic']}|"
                         f"{fmt(100*r['source1_q_negative'])}% / {fmt(100*r['source2_q_negative'])}%|"
                         f"{fmt(r['negative_gap_pp'])}|")
    lines += [
        '',
        'Дополнительно рассчитана доля из объединённых количеств: сумма отрицательных / сумма тематических текстов. '
        'Это конкретная **диагностика веса тематического объёма**, не утверждённая замена равных весов и не вес всего потока N. '
        'В Excel показано, насколько она отличается от принятого среднего. Основные показатели не пересчитывались.',
        '',
        '## 4. Неопределённые оценки и технические потери',
        '',
        '![Неопределённые оценки и два знаменателя](figures/04_unassessable.png)',
        '',
        'Доля неопределённых — содержательный результат принятой схемы, а не автоматически брак модели. '
        'Однако при большой такой доле условный показатель описывает узкое подмножество, и его нельзя подменять основным.',
        '',
        '| Что требует внимания | Регион/год | ID источника | Количество | Доля среди включённых |',
        '|---|---|---|---|---:|',
    ]
    for key, count_key, label in [
        ('empty_topics_share_of_included', 'empty_topics_count', 'Без тематической метки'),
        ('truncated_share_of_included', 'truncated_included_count', 'Усечённый вход'),
        ('unassessable_share', None, 'Знак не определён'),
    ]:
        r = max(quality, key=lambda r: r[key])
        count = f"{r[count_key]} / {r['R']}" if count_key else f"из {r['R']}"
        lines.append(f"|{label}|{SHORT[r['region']]} {r['year']}|{r['group_id']}|"
                     f"{count}|{fmt(100*r[key])}%|")
    lines += [
        '',
        'Усечение в этих строках означает ограничение входа 512 токенами, не доказанную ошибку ответа. '
        'Для выяснения содержательного эффекта нужен отдельный просмотр полных и усечённых текстов; '
        'он не выполнялся в этом табличном аудите.',
        '',
        '![Исключение обучающих семейств](figures/05_exclusion.png)',
        '',
        'Процент исключения посчитан от единиц после точного удаления повторов в источнике/году. '
        'Это не процент удалённых «плохих» новостей. Направление смещения от исключений не измерено; '
        'знак и темы исключённых не предсказывались в данном пилоте. Сохранившиеся validation/test-семейства '
        'также не делают этот проход новым независимым тестом.',
        '',
        '## 5. Что следует согласовать дальше',
        '',
        '1. Выбрать основной минимальный тематический объём и более строгую проверку устойчивости, '
        'учитывая сохранность всей пятилетней панели. Для основной и условной доли знаменатели проверяются отдельно.',
        '2. Сохранять оба фиксированных источника и показывать расхождение рядом со средним; '
        'никакого исключения источника по желаемому знаку или будущей корреляции.',
        '3. Для особенно расходящихся пар предметно проверить примеры и качество отбора. '
        'Этот аудит использует только готовые таблицы и не заменяет содержательного просмотра.',
        '4. До Росстат-сопоставлений завершить проверку сопоставимости статистики и выбрать метод вывода. '
        'Пилот даёт лишь 20 регион-лет, а не 209265 независимых наблюдений.',
        '',
        '**Итог:** таблицы технически полны и пригодны для обсуждения дизайна, '
        'но автоматического научного допуска, выбора порога или доказательства точности этот аудит не даёт.',
    ]
    text = '\n'.join(lines) + '\n'
    (out / 'report.md').write_text(text, encoding='utf-8')
    # Embed figures so the HTML can be opened or copied without adjacent assets.
    try:
        import markdown
        body = markdown.markdown(text, extensions=['tables'])
    except ImportError:
        body = '<pre style="white-space:pre-wrap">' + html.escape(text) + '</pre>'
        body += ''.join(f'<figure><figcaption>{html.escape(p.stem)}</figcaption>'
                        f'<img src="figures/{p.name}" alt="{html.escape(p.stem)}"></figure>'
                        for p in sorted((out / 'figures').glob('*.png')))
    for path in sorted((out / 'figures').glob('*.png')):
        image = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
        body = body.replace(f'src="figures/{path.name}"', f'src="{image}"')
    css = ('body{max-width:1200px;margin:32px auto;padding:0 24px;font:16px/1.55 sans-serif;color:#20303b}'
           'img{max-width:100%;height:auto}table{border-collapse:collapse;font-size:14px;width:100%}'
           'td,th{border:1px solid #ccd4db;padding:7px;text-align:left}th{background:#edf2f6}'
           'h2{margin-top:36px}pre{overflow:auto}strong{color:#163d59}')
    (out / 'report.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8">'
                                   '<title>Аудит годовых показателей</title><style>' + css
                                   + '</style><body>' + body + '</body></html>', encoding='utf-8')


def write_workbook(out, summary, pairs, scenarios, quality, coverage, sources):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    guide = wb.active
    guide.title = 'Начать здесь'
    guide.append(['Что', 'Смысл'])
    for row in [
        ['Статус', 'Диагностика готовых годовых таблиц; никаких новых предсказаний, обучения и Росстат-связей. Порог не выбран.'],
        ['Пары', 'source1 — меньший ID, source2 — больший ID. Отрицательные доли сравниваются в процентных пунктах (pp).'],
        ['Объёмы', 'R_topic — все включённые с темой; signed_denominator — без неопределённых. Минимум проверяется в КАЖДОМ источнике.'],
        ['Сценарии', '0,20,30,50,100,200 — гипотетические объёмы, не научно подтверждённые пороги точности. 0 всё равно требует ненулевого знаменателя.'],
        ['Полная панель', 'regions_with_complete_year_window — сколько регионов сохраняют все2020–2024годы при данном сценарии.'],
        ['Диагностика весов', 'pooled_counts — отрицательные/все тематические по сумме двух источников. Это не выбранный основной вес.'],
        ['Изменение одной метки', 'Арифметическая чувствительность при фиксированном знаменателе, не доверительный интервал.'],
        ['Ограничения', 'Разные источники могут иметь разную повестку. Расхождение не доказывает ошибку. Нет правила для удаления источников.'],
        ['Графики', 'Пять PNG вfigures/; читательский отчётreport.html/report.md. Исходные файлы не изменены.'],
    ]:
        guide.append(row)
    data = [('Основные_пары', [r for r in pairs if r['topic_set'] in MAIN]),
            ('Все_пары', pairs), ('Сценарии', scenarios), ('Качество_источников', quality),
            ('Потери', coverage), ('Сводка_тем', summary['topic_summary']), ('Исходные_показатели', sources)]
    for name, values in data:
        sheet = wb.create_sheet(name)
        fields = list(dict.fromkeys(k for r in values for k in r))
        sheet.append(fields)
        for row in values:
            sheet.append([json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (list, dict))
                          else row.get(k) for k in fields])
        sheet.freeze_panes = 'D2'
        sheet.auto_filter.ref = sheet.dimensions
    for sheet in wb:
        sheet.sheet_view.showGridLines = False
        for column in range(1, sheet.max_column + 1):
            sheet.column_dimensions[sheet.cell(1, column).column_letter].width = 25
        for cells in sheet:
            for cell in cells:
                if isinstance(cell.value, str):
                    cell.data_type = 's'
                cell.alignment = Alignment(wrap_text=True, vertical='top')
        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='243746')
    guide.column_dimensions['B'].width = 110
    wb.save(out / 'readiness_audit.xlsx')
    check = load_workbook(out / 'readiness_audit.xlsx', read_only=True)
    assert check['Все_пары'].max_row == 221
    assert check['Сценарии'].max_row == 133
    assert check['Качество_источников'].max_row == 41
    for sheet in check:
        for cells in sheet:
            assert all(c.data_type != 'f' for c in cells)
    check.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.pilot, args.output)

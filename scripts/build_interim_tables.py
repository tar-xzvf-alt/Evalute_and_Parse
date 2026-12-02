"""Render only aggregate tables from frozen research artifacts into the manuscript."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/raw/pfo/rubert_multiyear50k_2019_2024_v1'
DATA = BASE / 'sample50k/continuation_v1/dataset'
OUT = ROOT / 'interim_work/generated'
NAMES = {'positive': 'Положительная', 'negative': 'Отрицательная',
         'mixed': 'Смешанная', 'unassessable': 'Знак не определён'}
TOPICS = ['Труд и занятость', 'Доходы и цены', 'Предприятия и производство', 'Жильё и ЖКХ',
          'Транспорт и городская среда', 'Медицина, образование, соцподдержка', 'Экология', 'Прочее']
SHORT = {'Нижегородская область': 'Нижегородская', 'Республика Марий Эл': 'Марий Эл',
         'Удмуртская Республика': 'Удмуртия', 'Саратовская область': 'Саратовская'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(value):
    return f'{value:,}'.replace(',', r'\,')


def dec(value, places=3):
    return f'{value:.{places}f}'.replace('.', '{,}')


def table(name, caption, columns, headers, values):
    text = '\\begin{table}[H]\n\\caption{' + caption + '}\n\\label{tab:' + name + '}\n'
    text += '\\begin{tabularx}{\\textwidth}{' + columns + '}\n\\hline\n'
    text += ' & '.join(headers) + r' \\\hline' + '\n'
    for row in values:
        text += ' & '.join(str(v) for v in row) + r' \\\hline' + '\n'
    text += '\\end{tabularx}\n\\end{table}\n'
    (OUT / (name + '.tex')).write_text(text, encoding='utf-8')
    return text


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((DATA / 'manifest.json').read_text())
    for name, h in manifest['artifact_sha256'].items():
        assert sha(DATA / name) == h, name
    parts = {s: [json.loads(l) for l in (DATA / (s + '.jsonl')).read_text().splitlines()]
             for s in ['train', 'validation', 'test']}
    assert [len(v) for v in parts.values()] == [39573, 4935, 4934]
    values = []
    for label in ['exclude', 'include', *NAMES]:
        counts = [sum((not r['include'] if label == 'exclude' else r['include'] if label == 'include'
                       else r['assessment'] == label) for r in part) for part in parts.values()]
        values.append([{'exclude': 'Исключить (модель A)', 'include': 'Включить (модель A)', **NAMES}[label], *map(num, counts)])
    table('classes', 'Состав частей по исходным ответам Luna', '|Y|r|r|r|',
          ['Решение / оценка', 'Обучение', 'Валидация', 'Тест'], values)
    for dimension in ['source_region', 'year']:
        values = []
        keys = sorted({r[dimension] for part in parts.values() for r in part})
        for key in keys:
            counts = [sum(r[dimension] == key for r in part) for part in parts.values()]
            included_test = sum(r[dimension] == key and r['include'] for r in parts['test'])
            values.append([SHORT.get(key, key), *map(num, counts), num(included_test)])
        table('regions' if dimension == 'source_region' else 'years',
              'Распределение принятых текстов по ' + ('регионам' if dimension == 'source_region' else 'годам'),
              '|Y|r|r|r|r|', ['Группа', 'Обучение', 'Валидация', 'Тест', 'Для модели B'], values)
    values = []
    for k, name in enumerate(TOPICS, 1):
        counts = [sum(r['include'] and k in r['topics'] for r in part) for part in parts.values()]
        values.append([str(k) + '. ' + name, *map(num, counts)])
    table('topics', 'Число публикаций с каждой темой; один текст может иметь несколько тем',
          '|Y|r|r|r|', ['Тема', 'Обучение', 'Валидация', 'Тест'], values)
    metrics_path = BASE / 'evaluation_v1/metrics_fixed_comparison.json'
    metrics = json.loads(metrics_path.read_text())
    old = metrics['multiyear4934']['old_validation']
    new = metrics['multiyear4934']['new_validation_PRIMARY']
    fields = [
        ('Отбор моделью A: макро-$F_1$', 'A_filter', 'macro_f1'),
        ('Оценка модели B: макро-$F_1$', 'B_assessment_on_reference_included', 'macro_f1'),
        ('Темы модели B: микро-$F_1$', 'B_topics_on_reference_included', 'micro_f1'),
        ('Темы модели B: макро-$F_1$', 'B_topics_on_reference_included', 'macro_f1'),
        ('Полное совпадение набора тем', 'B_topics_on_reference_included', 'exact_match_ratio'),
        ('Весь каскад: макро-$F_1$ пяти классов', 'cascade_five_way', 'macro_f1'),
        ('Темы всего каскада: микро-$F_1$', 'cascade_topics_all_reference_rows', 'micro_f1'),
    ]
    table('comparison', 'Сравнение на одном многолетнем тесте из 4934 текстов',
          '|Y|r|r|', ['Показатель', 'Прежние модели', 'Новые модели'],
          [[name, dec(old[k][v]), dec(new[k][v])] for name, k, v in fields])
    values = []
    for c, name in NAMES.items():
        r = new['B_assessment_on_reference_included']['per_class'][c]
        values.append([name, num(r['support']), dec(r['precision']), dec(r['recall']), dec(r['f1'])])
    table('assessment-quality', 'Новая модель B: качество четырёх оценок на 1901 включённом тестовом тексте',
          '|Y|r|r|r|r|', ['Оценка', 'Число', '$P$', '$R$', '$F_1$'], values)
    values = []
    for k, name in enumerate(TOPICS, 1):
        r = new['B_topics_on_reference_included']['per_topic'][str(k)]
        values.append([str(k) + '. ' + name, num(r['support']), dec(r['precision']), dec(r['recall']), dec(r['f1'])])
    table('topic-quality', 'Новая модель B: качество отдельных тем на включённых тестовых текстах',
          '|Y|r|r|r|r|', ['Тема', 'Число', '$P$', '$R$', '$F_1$'], values)
    matrix = new['B_assessment_on_reference_included']['confusion_matrix']
    table('assessment-matrix', 'Матрица ошибок модели B: строки --- Luna, столбцы --- RuBERT',
          '|Y|r|r|r|r|', ['Luna / RuBERT', 'Пол.', 'Отр.', 'Смеш.', 'Не опр.'],
          [[NAMES[c], *map(num, matrix[i])] for i, c in enumerate(NAMES)])
    test_summary = {
        'n': 4934, 'included': 1901, 'excluded': 3033,
        'assessments': dict(Counter(r['assessment'] for r in parts['test'] if r['include'])),
        'prompt_effect_on_rubert_isolated': False,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                          [DATA / 'train.jsonl', DATA / 'validation.jsonl', DATA / 'test.jsonl', metrics_path]},
    }
    (OUT / 'table_provenance.json').write_text(json.dumps(test_summary, ensure_ascii=False, indent=2) + '\n')
    # The pilot block stays explicitly pending until verified aggregate results exist.
    pilot = BASE / 'annual_pilot_outside_train_v1/aggregation_v1'
    if (pilot / 'summary.json').exists():
        summary = json.loads((pilot / 'summary.json').read_text())
        assert summary['status'] == 'completed_descriptive_restricted_pilot_not_full_corpus'
        regional = json.loads((pilot / 'region_year_indicators.json').read_text())
        text = ('Модельный проход ограниченного пилота завершён. Из ' + num(summary['N'])
                + ' входов модель A включила ' + num(summary['R']) + ' ('
                + dec(100 * summary['R'] / summary['N'], 1)
                + '\\%). Это суммарная доля по текстам, а не среднее региональных процентов.\n\n')
        text += ('Среди включённых получено: ' + '; '.join(NAMES[c].lower() + ' --- '
                 + num(summary['counts_by_assessment'][c]) for c in NAMES) + '.\n\n')
        text += ('Ограничение 512 токенов затронуло ' + num(summary['truncated_all'])
                 + ' входов; ' + num(summary['empty_topics_included'])
                 + ' включённых публикаций осталось без тематической метки. Такие тексты сохраняются '
                 'в общем числе релевантных, но не подставляются в произвольную тему.\n\n')
        values = []
        for r in regional:
            if r['topic_set'] != 'all':
                continue
            pct = lambda k: '---' if r[k] is None else dec(100 * r[k], 1)
            values.append([SHORT[r['region']], str(r['year']), num(r['sum_R']),
                           pct('q_negative'), pct('q_mixed'), pct('q_unassessable')])
        text += table('pilot-region-years', 'Ограниченный пилот: оценочные доли с равными весами источников,\\%',
                      '|Y|r|r|r|r|r|', ['Регион', 'Год', 'Включено', 'Отр.', 'Смеш.', 'Не опр.'], values)
        text += ('В таблице приведены не результаты опроса жителей, а машинные оценки оставшейся новостной '
                 'повестки. Колонка <<Включено>> содержит сумму текстов, проценты --- среднее долей '
                 'двух источников. Положительная доля дополняет три показанные до 100\\%; '
                 'в полной электронной таблице сохранены все четыре доли.\n\n')
        text += ('Для тематических сравнений малые группы требуют особой осторожности: минимальное число '
                 'включённых текстов темы в источнике за год равно ' + num(summary['minimum_topic_source_denominator'])
                 + '. Числовой порог достаточности пока не утверждён; таблицы служат для его обсуждения. '
                 'Связи с Росстатом в этом проходе не рассчитывались.\n')
    else:
        text = ('Для ограниченного пилота зафиксировано 209\\,265 входов. На момент этой сборки нет '
                'проверенного итогового файла агрегации, поэтому численные годовые результаты '
                'не приводятся. Готовность входов не означает завершённого модельного прохода.\n')
    # Avoid copying the separately emitted pilot table twice at compilation.
    (OUT / 'pilot-results.tex').write_text(text, encoding='utf-8')
    print('Aggregate manuscript tables regenerated; pilot results present:', (pilot / 'summary.json').exists())


if __name__ == '__main__':
    main()

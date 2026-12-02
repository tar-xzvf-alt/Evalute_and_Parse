"""Read annual data and compare directions, not statistical associations."""
import csv
import json
import unicodedata
from decimal import Decimal, ROUND_HALF_UP

INDICATORS = {
    'unemployment_rate_15plus_mot': ('Безработица (МОТ, 15+), %', '1', False),
    'real_accrued_wage_index': ('Реальная зарплата, индекс', 'wage_1_or_2', True),
    'retail_physical_volume_index': ('Физический объём розницы, индекс', 'retail_2_or_3', True),
    'stationary_air_emissions': ('Выбросы стационарных источников, тыс. т', '7', False),
    'polluted_wastewater_discharge': ('Сброс загрязнённых стоков, млн м³', '7', False),
    'air_pollutants_captured_share': ('Уловленные загрязняющие вещества, %', '7', False),
    'environmental_spending_nominal': ('Охрана среды: расходы, млн руб.', '7', False),
    'consumer_price_index_december': ('ИПЦ, декабрь к декабрю', '2', True),
    'paved_road_density': ('Плотность дорог с твёрдым покрытием', '5', False),
    'physicians_per_10000': ('Врачи на 10 000 жителей', '6', False),
}
TOPICS = {
    'all': 'Вся включённая повестка', '1': 'Труд', '2': 'Доходы / цены',
    '3': 'Предприятия', '4': 'Жильё / ЖКХ', '5': 'Транспорт / городская среда',
    '6': 'Медицина / образование / поддержка', '7': 'Экология', '8': 'Прочее',
    'wage_1_or_2': 'Труд или доходы / цены', 'retail_2_or_3': 'Доходы / цены или предприятия',
}
METRICS = {
    'sum_R_topic': 'Публикаций', 'topic_share': 'Доля темы',
    'q_negative': 'Отрицательные', 'q_positive': 'Положительные',
    'q_mixed': 'Смешанные', 'q_unassessable': 'Без определённой оценки',
}
LAGS = (0, 1, 2)


def region_key(name):
    return ' '.join(unicodedata.normalize('NFKC', name).casefold().replace('ё', 'е').split())


def number(value, scale=1, precision='0.01'):
    if value is None or value == '':
        return None
    result = Decimal(str(value)) * scale
    if not result.is_finite():
        raise ValueError('Недопустимое числовое значение')
    return result.quantize(Decimal(precision), rounding=ROUND_HALF_UP)


def _read(path, required):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or []):
            raise ValueError('Не хватает колонок: ' + ', '.join(sorted(required - set(reader.fieldnames or []))))
        return list(reader)


def load_statistics(path):
    records = _read(path, {'region_name', 'observation_year', 'indicator', 'value',
                           'status', 'revision_note', 'unit'})
    result = {}
    names = {}
    for row in records:
        if row['indicator'] not in INDICATORS:
            continue
        key = region_key(row['region_name'])
        names[key] = row['region_name']
        year = int(row['observation_year'])
        if not 1900 <= year <= 2200:
            raise ValueError('Год статистики вне допустимого диапазона')
        identity = key, year, row['indicator']
        if identity in result:
            raise ValueError(f'Повтор статистического ряда: {identity}')
        result[identity] = row
    return result, names


def load_news(path):
    records = _read(path, {'region', 'year', 'topic_set', 'sources_complete', 'source_ids',
                           'minimum_source_R_topic', *METRICS})
    result = {}
    for row in records:
        identity = region_key(row['region']), int(row['year']), row['topic_set']
        if identity in result:
            raise ValueError(f'Повтор новостного ряда: {identity}')
        ids = json.loads(row['source_ids'])
        if not isinstance(ids, list) or any(type(i) is not int for i in ids):
            raise ValueError('Некорректный список источников')
        result[identity] = {**row, 'source_ids': tuple(sorted(ids))}
    return result


def load_news_panels(paths):
    result = {}
    for path in paths:
        rows = load_news(path)
        if result.keys() & rows.keys():
            raise ValueError(f'Пересечение новостных сводок: {path}')
        result.update(rows)
    return result


def below_source_target(item):
    return bool(item and item.get('target_source_count')
                and len(item['source_ids']) < int(item['target_source_count']))


def annual_rows(stats, news, region, indicator, topic, first, last, lag=0):
    """Compare news t-1→t with statistics t+lag-1→t+lag in the selected window."""
    if type(lag) is not int or lag not in LAGS:
        raise ValueError('Допустимые лаги: 0, 1 и 2 года')
    rows = []
    key = region_key(region)
    for year in range(first, last + 1):
        stat_year = year + lag
        stat = stats.get((key, stat_year, indicator)) if stat_year <= last else None
        item = news.get((key, year, topic))
        reasons = []
        if stat_year > last:
            reasons.append('Год Росстата вне интервала')
        elif stat and stat['status'] == 'missing_source_cell':
            marker = stat.get('source_value_raw') or 'пусто'
            reasons.append(f'Росстат: нет числового значения в источнике ({marker})')
        elif not stat or stat['status'] != 'verified' or not stat['value']:
            reasons.append('Нет проверенного значения Росстата')
        if not item:
            reasons.append('Нет сводки RuBERT')
        elif item['sources_complete'].lower() != 'true':
            reasons.append('Неполный набор источников; счётчик частичный')
        elif below_source_target(item) and not item.get('raw_records'):
            reasons.append(f'Источников: {len(item["source_ids"])} из {item["target_source_count"]} по плану')
        if item and all(item.get(field) for field in (
                'raw_records', 'target_source_count', 'observed_source_months',
                'available_source_months', 'annotated_records')):
            reasons.append(f'Источники: {len(item["source_ids"])}/{item["target_source_count"]}; '
                           f'месяцы источников: {item["observed_source_months"]}/{item["available_source_months"]}; '
                           f'записей: {item["raw_records"]}, с разметкой: {item["annotated_records"]}')
        if item and item.get('accepted_missing_wall_positions'):
            reasons.append(f'Недоступных позиций VK: {item["accepted_missing_wall_positions"]}; источник учтён')
        if item and item.get('mixed_city_wall_sources'):
            reasons.append(f'Включено городское сообщество смешанного профиля: {item["mixed_city_wall_sources"]}')
        if stat and stat['revision_note'] == 'without_VPN2020_reweighting':
            reasons.append('Без пересчёта по ВПН-2020')
        values = {
            'stat': number(stat['value']) if stat and stat['status'] == 'verified' else None,
            **{m: number(item[m], 1 if m == 'sum_R_topic' else 100,
                         '1' if m == 'sum_R_topic' else '0.01') if item else None for m in METRICS},
        }
        matches = {}
        comparable = set()
        stat_delta = None
        if rows:
            prev = rows[-1]
            prev_stat, prev_item = prev['stat_record'], prev['news_record']
            comparable_stat = (stat and prev_stat and stat['unit'] == prev_stat['unit']
                               and stat.get('index_base') == prev_stat.get('index_base')
                               and stat['revision_note'] != 'without_VPN2020_reweighting'
                               and prev_stat['revision_note'] != 'without_VPN2020_reweighting')
            comparable_news = (item and prev_item and item['source_ids']
                                and item['source_ids'] == prev_item['source_ids']
                                and not below_source_target(item) and not below_source_target(prev_item)
                               and item['sources_complete'].lower() == prev_item['sources_complete'].lower() == 'true')
            if values['stat'] is not None and prev['values']['stat'] is not None and not comparable_stat:
                reasons.append('Статистический переход несопоставим')
            if item and prev_item and item['source_ids'] != prev_item['source_ids']:
                reasons.append('Состав источников изменился')
            if comparable_stat and values['stat'] is not None and prev['values']['stat'] is not None:
                stat_delta = values['stat'] - prev['values']['stat']
            if comparable_news and stat_delta is not None:
                for metric in METRICS:
                    current, earlier = values[metric], prev['values'][metric]
                    if current is not None and earlier is not None:
                        comparable.add(metric)
                        if stat_delta > 0 and current > earlier:
                            matches[metric] = '↑↑'
                        elif stat_delta < 0 and current < earlier:
                            matches[metric] = '↓↓'
        rows.append({'year': year, 'stat_year': stat_year, 'stat_delta': stat_delta,
                     'values': values, 'matches': matches, 'comparable': comparable, 'notes': reasons,
                     'stat_record': stat, 'news_record': item})
    return rows


def match_counts(rows, metric):
    """Same-direction changes and all comparable transitions, including flat ones."""
    return sum(metric in row['matches'] for row in rows), sum(metric in row['comparable'] for row in rows)

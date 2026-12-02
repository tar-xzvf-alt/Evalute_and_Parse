"""Build annual Rosstat GUI panels from the local editions."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
SERIES = {
    '8.3': ('stationary_air_emissions', 'тыс. т', 'ВЫБРОСЫ ЗАГРЯЗНЯЮЩИХ ВЕЩЕСТВ'),
    '8.8': ('polluted_wastewater_discharge', 'млн м³', 'СБРОС ЗАГРЯЗНЕННЫХ СТОЧНЫХ ВОД'),
}
MORE_SERIES = {
    '8.5': ('air_pollutants_captured_share', '%', 'ДОЛЯ УЛОВЛЕННЫХ И ОБЕЗВРЕЖЕННЫХ'),
    '8.9': ('environmental_spending_nominal', 'млн руб., текущие цены', 'РАСХОДЫ НА ОХРАНУ'),
    '21.1': ('consumer_price_index_december', '%', 'ИНДЕКСЫ ПОТРЕБИТЕЛЬСКИХ ЦЕН'),
    '17.5': ('paved_road_density', 'км на 1 000 км²', 'ПЛОТНОСТЬ АВТОМОБИЛЬНЫХ ДОРОГ'),
    '6.4': ('physicians_per_10000', 'на 10 000 жителей', 'ЧИСЛЕННОСТЬ ВРАЧЕЙ'),
}
CHAPTERS = {'R_08': ('8.3', '8.8', '8.5', '8.9'),
             'R_21': ('21.1',), 'R_17': ('17.5',), 'R_06': ('6.4',)}
ECONOMIC_SERIES = {
    '3.21': ('unemployment_rate_15plus_mot', '% рабочей силы 15+', 'УРОВЕНЬ БЕЗРАБОТИЦЫ'),
    '4.2': ('real_accrued_wage_index', '%', 'РЕАЛЬНАЯ НАЧИСЛЕННАЯ ЗАРАБОТНАЯ ПЛАТА'),
    '16.2': ('retail_physical_volume_index', '%', 'ИНДЕКСЫ ФИЗИЧЕСКОГО ОБЪЕМА ОБОРОТА'),
}
ECONOMIC_CHAPTERS = {'R_03': ('3.21',), 'R_04-1': ('4.2',), 'R_16': ('16.2',)}
INDEX_BASES = {'4.2': 'previous_calendar_year=100', '16.2': 'previous_calendar_year=100',
               '21.1': 'previous_december=100'}
UNEMPLOYMENT_NOTES = {
    2023: 'without_VPN2020_reweighting',
    2024: 'VPN2020_reweighted_2021_2022',
    2025: 'VPN2020_reweighted_2022;2023_2024_current_vintage',
}
REGION_ALIASES = {
    'г. Москва': 'Москва', 'г. Санкт-Петербург': 'Санкт-Петербург',
    'г. Севастополь': 'Севастополь', 'Кемеровская область': 'Кемеровская область — Кузбасс',
    'Республика Северная Осетия – Алания': 'Республика Северная Осетия — Алания',
    'Ханты-Мансийский автономный округ – Югра': 'Ханты-Мансийский автономный округ — Югра',
}
BLOCK_LABELS = {'3.21': 'Уровень безработицы', '6.4': 'На 10 000 человек населения'}
YEAR_HEADER = re.compile(r'(20\d{2})(?:\d+\))?')
YEARS = set(range(2020, 2025))


def text(el):
    return ' '.join(''.join(t.text or '' for t in el.iter(W + 't')).split())


def observations(path, edition, regions, series=SERIES, include_missing=False):
    with ZipFile(path) as docx:
        body = ET.fromstring(docx.read('word/document.xml')).find(W + 'body')
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    table, header, index = None, None, -1
    result = {}
    found = set()
    for el in body:
        if el.tag == W + 'p':
            match = re.match(r'^(\d+\.\d+)\.\s*(.+)', text(el))
            if match:
                table = match[1]
                if table in series and not match[2].startswith(series[table][2]):
                    raise ValueError(f'Unexpected table title {table} in {path}')
            continue
        if el.tag != W + 'tbl':
            continue
        index += 1
        if table not in series:
            continue
        indicator, unit, title = series[table]
        found.add(table)
        header = None
        columns = None
        for row_idx, tr in enumerate(el.findall(W + 'tr')):
            elements = tr.findall(W + 'tc')
            cells = [text(c) for c in elements]
            if not cells:
                continue
            block_label = BLOCK_LABELS.get(table)
            if block_label and not cells[0] and any(c.startswith(block_label) for c in cells):
                offset = 0
                for cell, label in zip(elements, cells):
                    span = cell.find(f'{W}tcPr/{W}gridSpan')
                    width = int(span.get(W + 'val')) if span is not None else 1
                    if label.startswith(block_label):
                        columns = range(offset, offset + width)
                    offset += width
            elif not cells[0] and len(cells) > 1:
                positions = columns if block_label else range(1, len(cells))
                if positions and max(positions) < len(cells):
                    years = [(i, cells[i]) for i in positions
                             if table != '6.4' or not cells[i].startswith('Место,')]
                    matches = [YEAR_HEADER.fullmatch(label) for _, label in years]
                    if all(matches):
                        header = {i: int(match[1]) for (i, _), match in zip(years, matches)}
                        if len(set(header.values())) != len(header):
                            raise ValueError(f'Duplicate year columns in {path}, {table}')
            name = REGION_ALIASES.get(cells[0], cells[0])
            if name not in regions:
                continue
            if not header or max(header) >= len(cells) or (not block_label and len(cells) != len(header) + 1):
                raise ValueError(f'Invalid year columns in {path}, {table}, {cells[0]}')
            for col, year in header.items():
                value = cells[col]
                numeric = re.fullmatch(r'\d+(?: \d{3})*(?:,\d+)?', value)
                if year not in YEARS or (not numeric and not include_missing):
                    continue
                key = name, year, indicator
                if key in result:
                    raise ValueError(f'Duplicate cell: {key}')
                result[key] = dict(
                    region_name=key[0], observation_year=year, indicator=indicator,
                    value=str(Decimal(value.replace(' ', '').replace(',', '.'))) if numeric else '',
                    status='verified' if numeric else 'missing_source_cell',
                    missing_reason='' if numeric else value or 'blank', unit=unit,
                    index_base=INDEX_BASES.get(table, ''),
                    revision_note=UNEMPLOYMENT_NOTES[edition] if table == '3.21' else '',
                    region_code=regions[name], code_system='FNS_subject_2digit' if regions[name] else '',
                    source_region_name=cells[0],
                    edition_year=edition, source_path=str(path), source_sha256=fingerprint,
                    table_number=table, xml_table_index_0based=index, row_0based=row_idx,
                    column_0based=col, column_header_raw=year, source_value_raw=value,
                    period_type={'21.1': 'december_to_previous_december', '6.4': 'end_of_year',
                                 '17.5': 'end_of_year'}.get(table, 'calendar_year'),
                    population_or_scope=('МОТ; рабочая сила 15+; среднее за год' if table == '3.21' else title),
                    selection_policy='latest_available_local_edition_2024_2025',
                )
    if found != series.keys():
        raise ValueError(f'Missing tables in {path}: {sorted(series.keys() - found)}')
    return result


def prepare(base, editions, output, expanded=False):
    with base.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        old = list(reader)
    regions = {r['region_name']: r['region_code'] for r in old}
    if len(regions) != 14:
        raise ValueError('Expected the audited 14-region PFO roster')
    merged = {}
    series = {**SERIES, **MORE_SERIES} if expanded else SERIES
    for year in (2024, 2025):
        for chapter, codes in CHAPTERS.items():
            selected = {code: series[code] for code in codes if code in series}
            if selected:
                merged.update(observations(editions / f'Region_Pokaz_{year}/{chapter}.docx',
                                           year, regions, selected))
    required = {(region, y, item[0]) for region in regions for y in YEARS for item in series.values()}
    if merged.keys() != required:
        raise ValueError(f'Incomplete extra series coverage: {sorted(required - merged.keys())}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(old)
        writer.writerows(merged[key] for key in sorted(merged))
    return len(old), len(merged)


def prepare_national(base, editions, output, roster):
    with base.open(encoding='utf-8-sig', newline='') as stream:
        old = list(csv.DictReader(stream))
    codes = {row['region_name']: row['region_code'] for row in old}
    districts = json.loads(roster.read_text(encoding='utf-8'))['districts']
    names = [name for district in districts.values() for name in district['regions']]
    if len(districts) != 8 or len(names) != 85 or len(set(names)) != 85 or not codes.keys() <= set(names):
        raise ValueError('Expected the eight-district, 85-region study roster')
    regions = {name: codes.get(name, '') for name in names}
    series = {**SERIES, **MORE_SERIES, **ECONOMIC_SERIES}
    merged = {}
    for edition in (2023, 2024, 2025):
        chapters = {'R_03': ECONOMIC_CHAPTERS['R_03']} if edition == 2023 else {**ECONOMIC_CHAPTERS, **CHAPTERS}
        for chapter, tables in chapters.items():
            path = editions / f'Region_Pokaz_{edition}/{chapter}.docx'
            selected = {table: series[table] for table in tables}
            merged.update(observations(path, edition, regions, selected, include_missing=True))
    required = {(region, year, spec[0]) for region in regions for year in YEARS for spec in series.values()}
    if merged.keys() != required:
        raise ValueError(f'Region/year grid differs from source tables: {sorted(required - merged.keys())}')
    old_keys = {(row['region_name'], int(row['observation_year']), row['indicator']) for row in old}
    if len(codes) != 14 or len(old) != 700 or old_keys != {key for key in required if key[0] in codes}:
        raise ValueError('Expected the previously audited 700-cell PFO panel (--base)')
    for row in old:
        key = row['region_name'], int(row['observation_year']), row['indicator']
        new = merged[key]
        fields = ('status', 'unit', 'index_base', 'revision_note', 'table_number', 'source_sha256',
                  'edition_year', 'xml_table_index_0based', 'row_0based', 'column_0based')
        if (any(str(new[field]) != row[field] for field in fields)
                or Decimal(new['value']) != Decimal(row['value'])):
            raise ValueError(f'Previously audited observation differs: {key}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(merged.values()))))
        writer.writeheader()
        writer.writerows(merged[key] for key in sorted(merged))
    return len(merged), sum(row['status'] != 'verified' for row in merged.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('base', 'editions', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--expanded', action='store_true')
    parser.add_argument('--roster', type=Path, help='v4 root manifest; builds the full ten-indicator panel')
    args = parser.parse_args()
    if args.roster:
        print('Cells / missing:', prepare_national(args.base, args.editions, args.output, args.roster))
    else:
        print('Retained / added:', prepare(args.base, args.editions, args.output, args.expanded))

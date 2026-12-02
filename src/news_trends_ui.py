"""Read-only annual comparison; no ML or network dependency."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

if __package__:
    from .news_trends import INDICATORS, LAGS, METRICS, TOPICS, annual_rows, load_news_panels, load_statistics, match_counts, region_key
else:
    from news_trends import INDICATORS, LAGS, METRICS, TOPICS, annual_rows, load_news_panels, load_statistics, match_counts, region_key

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'data/raw/pfo/rubert_multiyear50k_2019_2024_v1/annual_pilot_outside_train_v1'
DEFAULT_NEWS = PILOT / 'aggregation_v1/region_year_indicators.csv'
COMBINED_NEWS = ROOT / 'data/raw/pfo/rubert_pfo_gpu_20261121_201832/gui_region_year_indicators.csv'
SZFO_NEWS = ROOT / 'data/raw/szfo/rubert_szfo_gpu_20261122_200626/gui_region_year_indicators.csv'
CFO_NEWS = ROOT / 'data/raw/cfo/rubert_cfo_20261123_035306/gui_region_year_indicators.csv'
V3_NEWS = ROOT / 'data/raw/dataset_2020_2024_v3/gui_region_year_indicators.csv'
V4_NEWS = ROOT / 'data/raw/dataset_2020_2024_v4/gui_region_year_indicators.csv'
V5_NEWS = ROOT / 'data/raw/dataset_2020_2024_v5/gui_region_year_indicators.csv'
DEFAULT_STATS = ROOT / 'data/raw/pfo/feasibility20261104/rosstat/coverage_long.csv'
EXTENDED_STATS = ROOT / 'data/raw/pfo/feasibility20261104/rosstat/gui_2020_2024_v2.csv'
FULL_STATS = EXTENDED_STATS.with_name('gui_2020_2024_v3.csv')
NATIONAL_STATS = ROOT / 'data/raw/rosstat/gui_85_2020_2024.csv'


class NewsTrendsPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=8)
        self.stats, self.names, self.news = {}, {}, {}
        self.stat_path = next(
            (p for p in (NATIONAL_STATS, FULL_STATS, EXTENDED_STATS) if p.is_file()), DEFAULT_STATS)
        self.news_path = None  # None selects the local default panels.
        self.status = tk.StringVar(self)
        sources = ttk.Frame(self)
        sources.pack(fill='x')
        ttk.Button(sources, text='Открыть CSV Росстата…',
                   command=lambda: self.choose('stat_path')).pack(side='left', padx=3)
        ttk.Button(sources, text='Открыть сводку RuBERT…',
                    command=lambda: self.choose('news_path')).pack(side='left', padx=3)
        ttk.Button(sources, text='Сводки RuBERT по умолчанию',
                   command=self.reset_news).pack(side='left', padx=3)
        self.source_label = ttk.Label(self)
        self.source_label.pack(anchor='w', pady=3)
        filters = ttk.Frame(self)
        filters.pack(fill='x', pady=3)
        self.region = self.combo(filters, 0, 'Регион', [], 26)
        self.indicator = self.combo(filters, 1, 'Росстат', [v[0] for v in INDICATORS.values()], 33)
        self.topic = self.combo(filters, 2, 'Тема', list(TOPICS.values()), 26)
        self.indicator.bind('<<ComboboxSelected>>', self.reset_topic)
        self.first = self.combo(filters, 3, 'С года', [], 7)
        self.last = self.combo(filters, 4, 'По год', [], 7)
        self.visible = {}
        columns = ttk.LabelFrame(self, text='Колонки публикаций')
        columns.pack(fill='x', pady=3)
        for i, (key, title) in enumerate(METRICS.items()):
            self.visible[key] = tk.BooleanVar(self, value=True)
            ttk.Checkbutton(columns, text=title, variable=self.visible[key],
                            command=self.render).grid(row=i // 3, column=i % 3, sticky='w', padx=5)
        comparison = ttk.Frame(self)
        comparison.pack(fill='x', pady=3)
        ttk.Label(comparison, text='Лаг Росстата после новостей:').pack(side='left', padx=(0, 6))
        self.lag = tk.IntVar(self, value=0)
        for lag, title in zip(LAGS, ('0 лет', '1 год', '2 года')):
            ttk.Radiobutton(comparison, text=title, variable=self.lag, value=lag,
                            command=self.render).pack(side='left', padx=(0, 6))
        self.matches_only = tk.BooleanVar(self, value=False)
        ttk.Checkbutton(comparison, text='Только годы с совпадениями', variable=self.matches_only,
                        command=self.render).pack(side='left', padx=10)
        legend = '↑↑ оба выросли   ↓↓ оба снизились   — нет значения. Это не корреляция и не признак улучшения.'
        ttk.Label(self, text=legend, wraplength=870).pack(anchor='w', pady=4)
        overview_box = ttk.LabelFrame(self, text='Обзор лагов: совпадения / сопоставимые переходы')
        overview_box.pack(fill='x', pady=3)
        self.overview = ttk.Treeview(overview_box, columns=('metric', 'lag0', 'lag1', 'lag2'),
                                     show='headings', height=6)
        self.overview.heading('metric', text='Новостная колонка')
        self.overview.column('metric', width=235, anchor='w')
        for lag in LAGS:
            self.overview.column(f'lag{lag}', width=86, anchor='center')
        self.overview.pack(fill='x')
        ttk.Label(self, textvariable=self.status, wraplength=850).pack(anchor='w')
        self.note = ttk.Label(self, wraplength=850)
        self.note.pack(anchor='w', pady=3)
        pane = ttk.Frame(self)
        pane.pack(fill='both', expand=True)
        pane.rowconfigure(0, weight=1)
        pane.columnconfigure(0, weight=1)
        self.table = tk.Text(pane, wrap='none', height=7, width=1, font='TkFixedFont', state='disabled')
        self.table.grid(row=0, column=0, sticky='nsew')
        for side, command, placement in [
            ('horizontal', self.table.xview, {'row': 1, 'column': 0, 'sticky': 'ew'}),
            ('vertical', self.table.yview, {'row': 0, 'column': 1, 'sticky': 'ns'}),
        ]:
            bar = ttk.Scrollbar(pane, orient=side, command=command)
            self.table.configure(**{('x' if side == 'horizontal' else 'y') + 'scrollcommand': bar.set})
            bar.grid(**placement)
        self.table.tag_configure('header', background='#e7edf4', foreground='#172538')
        self.table.tag_configure('up', background='#d4e9ff', foreground='#143454')
        self.table.tag_configure('down', background='#eadff8', foreground='#40245b')
        self.indicator.current(0)
        self.reset_topic()
        self.reload()

    def combo(self, frame, column, title, values, width):
        ttk.Label(frame, text=title).grid(row=0, column=column, sticky='w', padx=4)
        widget = ttk.Combobox(frame, values=values, width=width, state='readonly')
        widget.grid(row=1, column=column, sticky='ew', padx=4)
        widget.bind('<<ComboboxSelected>>', lambda _: self.render())
        return widget

    def choose(self, field):
        name = filedialog.askopenfilename(parent=self, filetypes=[('CSV', '*.csv')])
        if name:
            self.reload(**{field: Path(name)})

    def set_news(self, path):
        self.reload(news_path=Path(path))

    def reset_news(self):
        self.reload(use_default_news=True)

    def reload(self, stat_path=None, news_path=None, use_default_news=False):
        stat_path = stat_path or self.stat_path
        news_path = None if use_default_news else news_path or self.news_path
        pfo = COMBINED_NEWS if COMBINED_NEWS.is_file() else DEFAULT_NEWS
        regional = V3_NEWS if V3_NEWS.is_file() else SZFO_NEWS
        unified = next((p for p in (V5_NEWS, V4_NEWS) if p.is_file()), None)
        defaults = (unified,) if unified else (pfo, regional, CFO_NEWS)
        news_paths = [p for p in defaults if p.is_file()] if news_path is None else [news_path]
        try:
            stats, names = load_statistics(stat_path) if stat_path.is_file() else ({}, {})
            news = load_news_panels(news_paths)
        except (OSError, ValueError, ArithmeticError) as error:
            self.status.set(f'Не удалось открыть таблицу: {error}')
            return
        self.stats, self.news = stats, news
        self.stat_path, self.news_path = stat_path, news_path
        self.names = {**{k[0]: row['region'] for k, row in news.items()}, **names}
        regions = sorted(self.names.values())
        available = {k[1] for k in stats} | {k[1] for k in news}
        years = list(map(str, range(min(available), max(available) + 1))) if available else []
        for widget, choices, default in [(self.region, regions, 'Саратовская область'),
                                         (self.first, years, years[0] if years else ''),
                                         (self.last, years, years[-1] if years else '')]:
            value = widget.get()
            widget['values'] = choices
            widget.set(value if value in choices else default if default in choices else next(iter(choices), ''))
        stats_name = stat_path.name if stats else 'не загружен'
        scopes = {'pilot_four_regions': 'исходный пилот',
                  'gpu_region_extension': 'ПФО, проверка пересечений с обучением по региону',
                  'gpu_szfo': 'СЗФО, проверка пересечений с обучением по региону',
                  'gpu_cfo': 'ЦФО, проверка пересечений с обучением по региону',
                  'unified_v5_all_nonempty': 'датасет v5, все непустые публикации; возможны пересечения с обучением',
                  'unified_v4_all_nonempty': 'датасет v4, все непустые публикации; возможны пересечения с обучением',
                  'unified_v3_observed_predictions': 'датасет v3, все имеющиеся предсказания; '
                                                    'исключение пересечений с обучением неоднородно'}
        self.news_scopes = {key[0]: scopes.get(row.get('dataset_scope'), '')
                            for key, row in news.items()}
        labels = {COMBINED_NEWS: 'ПФО — 14 регионов', DEFAULT_NEWS: 'ПФО — пилот (4 региона)',
                  SZFO_NEWS: 'СЗФО — 11 регионов', CFO_NEWS: 'ЦФО — 18 регионов',
                  V3_NEWS: 'СЗФО, ЮФО, УрФО, ДФО, СФО и СКФО — v3', V4_NEWS: '8 округов — v4',
                  V5_NEWS: '8 округов — v5'}
        news_name = ' + '.join(labels.get(p, p.name) for p in news_paths) if news else 'не загружена'
        self.source_label.configure(text=f'Росстат: {stats_name} · RuBERT: {news_name}')
        self.render()

    def reset_topic(self, _event=None):
        idx = self.indicator.current()
        if idx >= 0:
            self.topic.set(TOPICS[list(INDICATORS.values())[idx][1]])
        self.render()

    def render(self):
        if not hasattr(self, 'table'):
            return
        table = self.table
        table.configure(state='normal')
        table.delete('1.0', 'end')
        self.overview.delete(*self.overview.get_children())
        self.note.configure(text='')
        try:
            if not self.region.get() or not self.first.get():
                self.status.set('Откройте сводку RuBERT или подготовленный CSV Росстата.')
                return
            first, last = int(self.first.get()), int(self.last.get())
            if not 1900 <= first <= last <= 2200:
                self.status.set('Укажите допустимый диапазон лет.')
                return
            stat = list(INDICATORS)[self.indicator.current()]
            topic = list(TOPICS)[self.topic.current()]
            active_lag = self.lag.get()
            by_lag = {lag: annual_rows(self.stats, self.news, self.region.get(), stat, topic,
                                       first, last, lag=lag) for lag in LAGS}
            rows = by_lag[active_lag]
            shown = [m for m in METRICS if self.visible[m].get()]
            for lag, title in zip(LAGS, ('0 лет', '1 год', '2 года')):
                self.overview.heading(f'lag{lag}', text=title + (' •' if lag == active_lag else ''))
            self.overview.configure(height=max(1, len(shown)))
            for key in shown:
                counts = [match_counts(by_lag[lag], key) for lag in LAGS]
                self.overview.insert('', 'end', values=(METRICS[key], *(f'{hits} / {total}' if total else '—'
                                                                     for hits, total in counts)))
            matches = [r for r in rows if any(m in r['matches'] for m in shown)]
            displayed = matches if self.matches_only.get() else rows
            titles = ['Год новостей', 'Год Росстата', 'Росстат', 'Δ Росстат',
                      *[METRICS[m] + (' %' if m != 'sum_R_topic' else '') for m in shown],
                      'Мин. текстов темы у источника', 'Примечания']
            widths = [max(len(title), 8) + 2 for title in titles[:-1]]
            table.insert('end', ''.join(t.ljust(w) for t, w in zip(titles, widths)) + titles[-1] + '\n', 'header')
            for row in displayed:
                table.insert('end', str(row['year']).ljust(widths[0]))
                table.insert('end', str(row['stat_year']).ljust(widths[1]))
                for i, key in enumerate(['stat', 'stat_delta', *shown], 2):
                    value = row['stat_delta'] if key == 'stat_delta' else row['values'][key]
                    mark = row['matches'].get(key)
                    cell = ('—' if value is None else ('+' if key == 'stat_delta' and value > 0 else '')
                            + str(value).replace('.', ',')) + (f' {mark}' if mark else '')
                    table.insert('end', cell.ljust(widths[i]), ('up' if mark == '↑↑' else 'down',) if mark else ())
                item = row['news_record']
                denom = (item['minimum_source_R_topic'] or '—') if item else '—'
                table.insert('end', denom.ljust(widths[-1]) + '; '.join(row['notes']) + '\n')
            if not displayed:
                table.insert('end', 'Нет совпадений по видимым колонкам для выбранного лага.\n')
            self.status.set(f'Лаг +{active_lag}: показано лет {len(displayed)} из {len(rows)}; '
                            f'лет с совпадениями: {len(matches)}.')
            region_scope = self.news_scopes.get(region_key(self.region.get()), '')
            units = sorted({r['stat_record']['unit'] for r in rows if r['stat_record'] and r['stat_record']['unit']})
            self.note.configure(text=(
                (f'Единицы Росстата: {", ".join(units)}. ' if units else '') +
                ('Для выбранного региона и показателя нет проверенного ряда Росстата в загруженном CSV. '
                 if not any(r['values']['stat'] is not None for r in rows) else '') +
                'Оба ряда ограничены выбранным интервалом. Равенство входит в число сопоставимых переходов, '
                'но не считается совпадением. ' +
                ('ИПЦ: декабрь к декабрю, стрелки сравнивают темп, а не уровень цен. '
                 if stat == 'consumer_price_index_december' else
                 'Индекс к предыдущему году = 100: стрелки показывают изменение темпа, а не уровня. '
                 if INDICATORS[stat][2] else
                 'Расходы в текущих ценах: изменения не скорректированы на инфляцию. '
                 if stat == 'environmental_spending_nominal' else '') +
                (f'Выборка RuBERT: {region_scope}. ' if region_scope else '') +
                'Доли — среднее по источникам; оценка относится ко всей публикации. '
                'Сравнение по отображаемой точности (0,01 для долей и Росстата).'))
        except (ValueError, ArithmeticError) as error:
            self.status.set(f'Ошибка данных: {error}')
        finally:
            table.configure(state='disabled')

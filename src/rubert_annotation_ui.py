"""Run local inference in a separate Python process, never on the Tk thread."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, ttk
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / 'scripts/annotate_rubert_corpus.py'


class RubertAnnotationPanel(ttk.Frame):
    def __init__(self, parent, open_summary):
        super().__init__(parent, padding=10)
        self.open_summary = open_summary
        self.files = ()
        self.process = None
        self.output = None
        self.stop_requested = False
        self.complete = False
        self.columnconfigure(1, weight=1)
        self.inputs = tk.StringVar(self, 'Файлы не выбраны')
        self.fields = {}
        ttk.Label(self, text='Локальная разметка VK: модель A → модель B. Без обучения и сетевых запросов.',
                  wraplength=780).grid(row=0, column=0, columnspan=3, sticky='w', pady=6)
        ttk.Label(self, text='Входные JSONL').grid(row=1, column=0, sticky='w')
        ttk.Label(self, textvariable=self.inputs, wraplength=570).grid(row=1, column=1, sticky='w')
        ttk.Button(self, text='Выбрать…', command=self.choose_files).grid(row=1, column=2, padx=5)
        for i, (key, label, default, file) in enumerate([
            ('region', 'Регион для строк без региона', '', None),
            ('python', 'Python с PyTorch', sys.executable, True),
            ('a', 'Чекпойнт модели A', '', False),
            ('b', 'Чекпойнт модели B', '', False),
            ('output', 'Папка для новых запусков', str(ROOT / 'data/raw'), False),
        ], 2):
            ttk.Label(self, text=label).grid(row=i, column=0, sticky='w', padx=(0, 8), pady=4)
            self.fields[key] = tk.StringVar(self, default)
            ttk.Entry(self, textvariable=self.fields[key]).grid(row=i, column=1, sticky='ew')
            if file is not None:
                ttk.Button(self, text='Выбрать…', command=lambda k=key, f=file: self.choose(k, f)).grid(
                    row=i, column=2, padx=5)
        ttk.Label(self, text='CPU или CUDA').grid(row=7, column=0, sticky='w')
        self.device = ttk.Combobox(self, state='readonly', values=('cpu', 'cuda'), width=10)
        self.device.current(0)
        self.device.grid(row=7, column=1, sticky='w')
        ttk.Label(self, text=('Для выгрузок без поля региона выбирайте файлы одного региона и укажите его '
                              'официальное название. Сводка описывает выбранный набор, а не проверенный '
                              'полный корпус; пересечения с обучением автоматически не удаляются.'),
                  wraplength=780).grid(row=8, column=0, columnspan=3, sticky='w', pady=6)
        controls = ttk.Frame(self)
        controls.grid(row=9, column=0, columnspan=3, sticky='w')
        self.start_button = ttk.Button(controls, text='Начать разметку', command=self.start)
        self.start_button.pack(side='left', padx=3)
        self.stop_button = ttk.Button(controls, text='Остановить', command=self.stop, state='disabled')
        self.stop_button.pack(side='left', padx=3)
        self.show_button = ttk.Button(controls, text='Открыть годовую сводку', command=self.show, state='disabled')
        self.show_button.pack(side='left', padx=3)
        self.progress = ttk.Progressbar(self, maximum=100)
        self.progress.grid(row=10, column=0, columnspan=3, sticky='ew', pady=8)
        self.status = tk.StringVar(self, 'Ожидание запуска')
        ttk.Label(self, textvariable=self.status, wraplength=820).grid(
            row=11, column=0, columnspan=3, sticky='w')
        self.bind('<Destroy>', self.on_destroy, add='+')

    def choose_files(self):
        result = filedialog.askopenfilenames(parent=self, filetypes=[('VK JSONL', '*.jsonl')])
        if result:
            self.files = result
            self.inputs.set(f'{len(result)} файл(ов): {Path(result[0]).name}')

    def choose(self, key, file):
        result = (filedialog.askopenfilename if file else filedialog.askdirectory)(parent=self)
        if result:
            self.fields[key].set(result)

    def start(self):
        if self.process is not None:
            return
        fields = {key: value.get().strip() for key, value in self.fields.items()}
        if not WORKER.is_file():
            self.status.set('Скрипт разметки не найден. Запустите приложение из исходников.')
            return
        if not self.files or not all(fields[k] for k in ('a', 'b', 'python', 'output')):
            self.status.set('Выберите входные файлы, Python, оба чекпойнта и папку результатов.')
            return
        if not all(Path(fields[k]).is_dir() for k in ('a', 'b', 'output')):
            self.status.set('Папки чекпойнтов и результатов должны существовать.')
            return
        output = Path(fields['output']).resolve() / (
            f'rubert_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}')
        try:
            self.process = subprocess.Popen([
                fields['python'], str(WORKER), '--input', *self.files, '--output', str(output),
                '--model-a', str(Path(fields['a']).resolve()), '--model-b', str(Path(fields['b']).resolve()),
                '--region=' + fields['region'], '--device', self.device.get(),
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as error:
            self.status.set(f'Не удалось запустить Python: {error}')
            return
        self.output, self.complete, self.stop_requested = output, False, False
        self.start_button.configure(state='disabled')
        self.stop_button.configure(state='normal')
        self.show_button.configure(state='disabled')
        self.progress['value'] = 0
        self.status.set('Подготовка корпуса…')
        self.after(250, self.refresh)

    def stop(self):
        self.stop_requested = True
        self.status.set('Остановка после текущей операции…')
        self.stop_button.configure(state='disabled')

    def refresh(self):
        code = self.process.poll()
        try:
            if self.stop_requested and code is None and self.output.is_dir():
                (self.output / 'cancel.request').touch(exist_ok=True)
            state = json.loads((self.output / 'status.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            state = {}
        total, processed = state.get('total', 0), state.get('processed', 0)
        self.progress['value'] = 100 * processed / total if total else 0
        if code is None:
            if not self.stop_requested:
                phase = {'preparing': 'Проверка входов и загрузка моделей',
                         'running': 'Разметка', 'aggregating': 'Сохранение сводки'}.get(
                    state.get('status'), 'Запуск')
                self.status.set(f'{phase}: {processed} / {total or "—"}')
            self.after(250, self.refresh)
            return
        self.process = None
        self.start_button.configure(state='normal')
        self.stop_button.configure(state='disabled')
        self.complete = code == 0 and state.get('status') == 'completed'
        if self.complete:
            self.show_button.configure(state='normal')
            self.status.set(f'Готово: {processed} записей, включено {state["included"]}. {self.output}')
        elif state.get('status') == 'cancelled':
            self.status.set(f'Остановлено. Незавершённые файлы: {self.output}')
        else:
            self.status.set(f'Разметка не завершена: {state.get("error", f"код процесса {code}")}. {self.output}')

    def show(self):
        if self.complete:
            self.open_summary(self.output / 'region_year_indicators.csv')

    def on_destroy(self, event):
        if event.widget is self and self.process is not None and self.process.poll() is None:
            try:
                if not self.output.is_dir():
                    self.process.terminate()
                else:
                    (self.output / 'cancel.request').touch(exist_ok=True)
            except OSError:
                pass

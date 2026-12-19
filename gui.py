"""LangDetector V4 • interfejs do ręcznej analizy i sprawdzania modeli."""
import os
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from clipboard_ui import bind_clipboard, clipboard_action, set_clipboard
from config import language_name
from models import MODEL_REGISTRY
from predict import LanguageDetector, format_score, read_test_cases
from runs import candidates, list_runs

BG, PAPER, INK, SOFT = '#f2f5fa', '#ffffff', '#15243a', '#536681'
NAVY, LINE = '#12233e', '#dce4ef'
BLUE, TINT, GREEN = '#3458dc', '#eaf0ff', '#007d6c'
FONT = 'Segoe UI'
COLORS = [(BLUE, '#e1e9ff'), ('#087966', '#d4f4e9'), ('#995007', '#ffedcf'),
          ('#7f47b2', '#f0dfff'), ('#ac335e', '#fce2ed'), ('#116789', '#dcf5ff')]
NAMES = dict(unknown='Poza zakresem', en='Angielski', pl='Polski', ru='Rosyjski', uk='Ukraiński', it='Włoski',
             de='Niemiecki', es='Hiszpański', cs='Czeski', fr='Francuski', ja='Japoński',
             zh='Chiński', ko='Koreański', pt='Portugalski', ar='Arabski', hi='Hindi',
             tr='Turecki', nl='Niderlandzki', be='Białoruski', sk='Słowacki')
EXAMPLES = [
    ('Trzy języki', 'Dzień dobry! How are you today? Привет, как дела?'),
    ('Jedno słowo', 'Dziękuję!'),
    ('Wspólny alfabet', 'To jest tekst po polsku and this is a sentence in English.'),
]


def name(code):
    return NAMES.get(code, language_name(code))


def label(box, text, size=10, color=INK, bold=False, **kwargs):
    return tk.Label(box, text=text, fg=color, bg=box['bg'], anchor='w', bd=0,
                    font=(FONT, size, 'bold' if bold else 'normal'), **kwargs)


def button(parent, title, action, primary=False, **kw):
    return tk.Button(parent, text=title, command=action, bg=BLUE if primary else TINT,
                     fg=PAPER if primary else BLUE, font=(FONT, 10, 'bold'), relief='flat',
                     cursor='hand2', activebackground='#2546c7' if primary else '#dee6ff',
                     activeforeground=PAPER if primary else BLUE, bd=0, padx=13, pady=7, **kw)


def box(parent, **kw):
    return tk.Frame(parent, bg=PAPER, highlightbackground=LINE, highlightcolor='#aabcfc', highlightthickness=1, **kw)


def text_field(parent, editable=False, mono=False):
    wrap = tk.Frame(parent, bg=PAPER)
    wrap.pack(fill='both', expand=True, padx=15, pady=10)
    field = tk.Text(wrap, font=('Consolas', 11) if mono else (FONT, 12 if editable else 11),
                    foreground=INK, insertbackground=BLUE, relief='flat', bg=PAPER, wrap='word',
                    width=1, height=2, padx=4, pady=3, undo=editable, maxundo=80, spacing3=4,
                    selectbackground=BLUE, selectforeground=PAPER, inactiveselectbackground='#c8d7ff',
                    exportselection=False, state='normal' if editable else 'disabled')
    style = ttk.Style(parent)
    style.configure('Slim.Vertical.TScrollbar', troughcolor=PAPER, background=LINE,
                    bordercolor=PAPER, lightcolor=LINE, darkcolor=LINE, arrowsize=11)
    bar = ttk.Scrollbar(wrap, orient='vertical', command=field.yview, style='Slim.Vertical.TScrollbar')

    def scroll(first, last):
        if float(first) <= 0 and float(last) >= 1:
            bar.pack_forget()
        elif not bar.winfo_manager():
            bar.pack(side='right', fill='y', before=field)
        bar.set(first, last)

    field['yscrollcommand'] = scroll
    field.pack(side='left', fill='both', expand=True)
    bind_clipboard(field, editable)
    return field


def replace(field, content):
    field.config(state='normal')
    field.delete('1.0', 'end')
    field.insert('end', content)
    field.config(state='disabled')


def row(parent, pady=(16, 4)):
    line = tk.Frame(parent, bg=parent['bg'])
    line.pack(fill='x', padx=19, pady=pady)
    return line


class LanguageDetectorGUI:
    def __init__(self, root):
        self.root = root
        root.title('LangDetector V4')
        root.configure(bg=BG)
        root.geometry('1120x735')
        root.minsize(940, 600)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TCombobox', padding=7, bordercolor=LINE, arrowsize=14,
                        arrowcolor=BLUE, background=PAPER)
        style.map('TCombobox', fieldbackground=[('readonly', PAPER)],
                  foreground=[('readonly', INK)], selectbackground=[('readonly', PAPER)],
                  selectforeground=[('readonly', INK)])
        root.option_add('*TCombobox*Listbox.font', (FONT, 10))
        self.done = queue.Queue()
        self.busy = False
        self.detector = self.run = self.last = None
        self.test_cases = read_test_cases()
        self.choices = []
        self.build()
        self.refresh()
        self.root.after(50, self.poll)

    def build(self):
        top = tk.Frame(self.root, bg=NAVY)
        top.pack(fill='x')
        logo = tk.Canvas(top, width=34, height=34, highlightthickness=0, bg=NAVY)
        logo.pack(side='left', padx=(24, 8), pady=15)
        for i, h in enumerate([8, 19, 28, 16, 9]):
            x = 4 + 6*i
            logo.create_line(x, 17-h/2, x, 17+h/2, fill='#6ee0cd' if i < 3 else '#99b5ff',
                             width=4, capstyle='round')
        label(top, 'LangDetector', 15, PAPER, True).pack(side='left')
        label(top, 'V4', 10, '#7ce4d0', True).pack(side='left', padx=(5, 28))
        self.nav = []
        self.pages = []
        for i, title in enumerate(('Analiza', 'Testy', 'Modele', 'Dziennik')):
            tab = tk.Button(top, text=title, font=(FONT, 10, 'bold'), bd=0, relief='flat',
                            activebackground='#243958', activeforeground=PAPER, cursor='hand2',
                            padx=15, pady=8, command=lambda j=i: self.show(j))
            tab.pack(side='left', padx=2)
            self.nav.append(tab)
            self.pages.append(tk.Frame(self.root, bg=BG))
        self.status = label(top, '●  Ładowanie', 10, '#85e9d8', True)
        self.status.pack(side='right', padx=24)

        strip = box(self.root)
        strip.pack(fill='x', padx=24, pady=(20, 14))
        settings = row(strip, (13, 13))
        label(settings, 'Model', 10, INK, True).pack(side='left', padx=(0, 15))
        self.combo = ttk.Combobox(settings, state='readonly', font=(FONT, 11), width=35)
        self.combo.pack(side='left', fill='x', expand=True)
        self.combo.bind('<<ComboboxSelected>>', self.select)
        self.enhance = tk.BooleanVar(value=True)
        self.check = tk.Checkbutton(settings, text='Wsparcie słownika', variable=self.enhance,
                                    font=(FONT, 10), bg=PAPER, fg=INK, activebackground=PAPER,
                                    command=self.toggle, cursor='hand2')
        self.check.pack(side='left', padx=(14, 12))
        self.reload = button(settings, 'Odśwież', self.refresh)
        self.reload.pack(side='right')

        page = self.pages[0]
        page.rowconfigure(0, weight=1)
        for col in (0, 1):
            page.columnconfigure(col, weight=1, uniform='columns')
        left, right = box(page), box(page)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 7))
        right.grid(row=0, column=1, sticky='nsew', padx=(7, 0))

        head = row(left)
        label(head, 'Twój tekst', 14, INK, True).pack(side='left')
        self.count = label(head, '0 znaków', 10, SOFT)
        self.count.pack(side='right')
        tip = row(left, (5, 8))
        button(tip, 'Wklej', self.paste).pack(side='left')
        button(tip, 'Przykłady', self.examples).pack(side='left', padx=7)
        button(tip, 'Wyczyść', self.clear).pack(side='right')
        foot = row(left, (4, 17))
        foot.pack_configure(side='bottom')
        self.go = button(foot, 'Rozpoznaj język', self.detect_language, True)
        self.go.pack(side='right')
        label(foot, 'Ctrl + Enter', 10, SOFT).pack(side='left')
        self.text_input = text_field(left, True)
        self.text_input.bind('<<Modified>>', self.edited)
        self.text_input.bind('<Control-Return>', self.detect_language)
        self.text_input.focus_set()
        head = row(right)
        label(head, 'Wynik', 14, INK, True).pack(side='left')
        self.copy = button(head, 'Kopiuj wynik', self.copy_result, state='disabled')
        self.copy.pack(side='right')
        self.output = text_field(right)
        self.output.tag_config('big', font=(FONT, 19, 'bold'), foreground=INK, spacing3=9)
        self.output.tag_config('title', font=(FONT, 11, 'bold'), foreground=INK, spacing1=10)
        self.output.tag_config('sub', font=(FONT, 10), foreground=SOFT)
        self.output.tag_config('warning', font=(FONT, 10, 'bold'), foreground='#994810')
        for i, (fg, bg) in enumerate(COLORS):
            self.output.tag_config(f't{i}', foreground=fg, font=(FONT, 11, 'bold'))
            self.text_input.tag_config(f't{i}', background=bg, foreground=fg)
        self.text_input.tag_raise('sel')
        self.placeholder()
        fields = []
        for i, title in enumerate(('Testy na zapisanych tekstach', 'Wyniki treningu', 'Dziennik sesji'), 1):
            pane = box(self.pages[i])
            pane.pack(fill='both', expand=True)
            head = row(pane)
            label(head, title, 14, INK, True).pack(side='left')
            if i == 1:
                self.auto = button(head, 'Uruchom test', self.autotest, True)
                self.auto.pack(side='right')
                button(head, 'Zapisz raport', self.save_report).pack(side='right', padx=9)
            if i == 2:
                button(head, 'Folder wyników', self.open_results).pack(side='right')
            if i == 3:
                button(head, 'Zapisz dziennik', lambda: self.save(self.logs.get('1.0', 'end'), 'log')).pack(side='right')
            fields.append(text_field(pane, mono=True))
        self.tests, self.models, self.logs = fields
        self.show(0)

    def show(self, index):
        for i, tab in enumerate(self.nav):
            tab.config(bg='#2b4267' if index == i else NAVY, fg=PAPER if index == i else '#b6c6df')
            self.pages[i].pack_forget()
        self.pages[index].pack(fill='both', expand=True, padx=24, pady=(0, 22))

    def log(self, msg):
        self.logs.config(state='normal')
        self.logs.insert('end', f'{datetime.now():%H:%M:%S}   {msg}\n')
        self.logs.see('end')
        self.logs.config(state='disabled')

    def lock(self, message=None):
        self.busy = bool(message)
        self.status.config(text='●  ' + (message or ('Gotowy' if self.detector else 'Brak modelu')))
        state = 'disabled' if self.busy else 'normal'
        self.combo.config(state='disabled' if self.busy else 'readonly')
        for widget in (self.go, self.auto, self.check):
            widget.config(state=state if self.detector else 'disabled')
        self.reload.config(state=state)

    def task(self, title, work, result):
        if self.busy:
            return
        self.lock(title)
        def run():
            try:
                self.done.put((result, work(), None))
            except Exception as error:
                self.done.put((None, None, error))
        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        try:
            callback, data, error = self.done.get_nowait()
            if error is not None:
                self.log(str(error))
                messagebox.showerror('LangDetector', str(error))
            else:
                callback(data)
            self.lock()
        except queue.Empty:
            pass
        finally:
            self.root.after(45, self.poll)

    def refresh(self):
        if self.busy:
            return
        self.choices.clear()
        labels = []
        for run in list_runs():
            info = run.metadata()
            winner = info['best_algorithm']
            for code in candidates(run.models, winner):
                spec = MODEL_REGISTRY.get(code)
                title = spec.label if spec else code
                selected = '  ★' if code == winner else ''
                count = info['n_languages']
                scope = info['source'] if count == 3 and run.root.name.endswith('words') else f"{info['source']}  ·  {count} jęz."
                date = datetime.strptime(run.root.name[:15], '%Y%m%d-%H%M%S')
                labels.append(f'{title}{selected}    /    {scope}    /    {date:%d.%m.%Y %H:%M:%S}')
                self.choices.append((run, code))
        self.combo['values'] = labels
        if labels:
            self.combo.current(0)
            self.select()
        else:
            self.detector = self.run = None
            self.lock()
            self.log('Brak ukończonego treningu.')
            replace(self.output, 'Brak modeli. Uruchom python main.py train --words i kliknij Odśwież.')

    def select(self, event=None):
        if self.busy or self.combo.current() < 0:
            return
        self.detector = None
        self.run, code = self.choices[self.combo.current()]
        enhanced = self.enhance.get()
        self.placeholder()
        replace(self.models, '')
        replace(self.tests, '')
        self.task('Wczytywanie', lambda: LanguageDetector(self.run.models, code, enhanced), self.loaded)

    def loaded(self, detector):
        self.detector = detector
        self.log(f'Wczytano {detector.algorithm} • {self.run.root.name}')
        self.toggle()
        meta = detector.metadata
        data = meta.get('comparison', [])
        split = 'walidacja' if meta.get('selection_split') == 'validation' else 'test historyczny V3'
        lines = [self.run.root.name, f"Porównanie modeli · {split}",
                 f"★  Zwycięzca treningu  ·  {meta.get('label', '-')}",
                 f"   Wybrany do analizy ·  {detector.algorithm}", '',
                 f"{'Algorytm':31} {'Accuracy':>9} {'F1 ważony':>11} {'F1 makro':>11}   Plik"]
        for r in data:
            yes = 'tak' if r['model'] in detector.available else 'brak'
            lines.append(f"{r['label']:31} {r['accuracy']:>9.2%} {r['f1_weighted']:>11.2%} "
                         f"{r['f1_macro']:>11.2%}   {yes}")
        if meta.get('metrics'):
            lines += ['', f"Test zwycięzcy bez słownika · accuracy {meta['metrics']['accuracy']:.2%}"]
        lines += ['', 'Lista u góry zawiera wyłącznie zapisane modele.',
                  'Wyniki dotyczą zbioru użytego w danym treningu.']
        replace(self.models, '\n'.join(lines))

    def toggle(self):
        if self.detector:
            self.detector.evidence.enabled = self.enhance.get()
        self.placeholder()
        replace(self.tests, 'Uruchom test, aby sprawdzić wybrany model na tekstach z test_languages.txt.')

    def placeholder(self):
        self.last = None
        self.copy.config(state='disabled', text='Kopiuj wynik')
        for i in range(len(COLORS)):
            self.text_input.tag_remove(f't{i}', '1.0', 'end')
        f = self.output
        replace(f, '')
        f.config(state='normal')
        f.insert('end', '\nWypróbuj analizę\n', 'big')
        f.insert('end', 'Wpisz tekst po lewej lub kliknij jeden z przykładów.\n\n', 'sub')
        for i, (title, value) in enumerate(EXAMPLES):
            tag = f'example{i}'
            f.tag_bind(tag, '<Button-1>', lambda e, v=value: self.fill(v))
            f.tag_bind(tag, '<Enter>', lambda e: f.config(cursor='hand2'))
            f.tag_bind(tag, '<Leave>', lambda e: f.config(cursor='xterm'))
            f.insert('end', title + '  ↗\n', (f't{i}', tag))
            f.insert('end', value + '\n\n', ('sub', tag))
        f.config(state='disabled')

    def edited(self, event=None):
        if self.text_input.edit_modified():
            self.text_input.edit_modified(False)
            length = len(self.text_input.get('1.0', 'end-1c'))
            self.count.config(text=f'{length} znaków')
            if self.last is not None:
                self.placeholder()

    def paste(self):
        self.text_input.focus_set()
        clipboard_action(self.text_input, 'paste')

    def fill(self, content):
        self.text_input.delete('1.0', 'end')
        self.text_input.insert('1.0', content)
        self.text_input.focus_set()

    def clear(self):
        self.fill('')
        self.placeholder()

    def examples(self):
        win = tk.Toplevel(self.root)
        win.title('Wybierz tekst')
        win.geometry('600x470')
        win.configure(bg=BG)
        win.transient(self.root)
        options = EXAMPLES + [(name(code), t) for code, t in sorted(self.test_cases)]
        view = tk.Listbox(win, font=(FONT, 11), bd=0, bg=PAPER, fg=INK, selectbackground=BLUE)
        bar = ttk.Scrollbar(win, command=view.yview)
        view.config(yscrollcommand=bar.set)
        for key, text in options:
            view.insert('end', f'  {key}    /    {text[:50]}')
        def choose(event=None):
            if view.curselection():
                self.fill(options[view.curselection()[0]][1])
                win.destroy()
        button(win, 'Wstaw tekst', choose, True).pack(side='bottom', pady=12)
        bar.pack(side='right', fill='y')
        view.pack(fill='both', expand=True)
        view.bind('<Double-Button-1>', choose)
        view.bind('<Return>', choose)
        view.focus_set()

    def detect_language(self, event=None):
        text = self.text_input.get('1.0', 'end-1c')
        if not self.busy and self.detector and text.strip():
            self.task('Analiza', lambda: self.detector.analyze(text), lambda a: self.render(text, a))
        return 'break'

    def render(self, text, analysis):
        if self.text_input.get('1.0', 'end-1c') != text:
            return
        self.placeholder()
        self.last = analysis
        f = self.output
        replace(f, '')
        f.config(state='normal')
        def put(s, tag='sub'):
            f.insert('end', s, tag)
        if not analysis['language']:
            put('Brak rozpoznania\n', 'big')
            put('Dodaj kilka liter lub wybierz model obsługujący to pismo.')
        elif analysis['mixed']:
            put(f"Języki w tekście · {len(analysis['shares'])}\n", 'big')
            put('Udział liter przypisanych do każdego języka\n')
            palette = {}
            for i, item in enumerate(analysis['shares']):
                code = item['language']
                tag = palette[code] = f't{i % len(COLORS)}'
                share = f"{item['share']:.1%}".replace('.', ',')
                put(f"{code.upper()}   {name(code)}    {share}\n", tag)
            put('\nFragmenty w kolejności tekstu\n', 'title')
            for part in analysis['segments']:
                code = part['language']
                tag = palette[code]
                start = self.text_input.index(f"1.0 + {part['start']} chars")
                end = self.text_input.index(f"1.0 + {part['end']} chars")
                self.text_input.tag_add(tag, start, end)
                put(f"{code.upper()}   {format_score(part['confidence'])}   ", tag)
                put(part['text'] + '\n', 'body')
        else:
            main = analysis['predictions'][0]
            code = main['language']
            put(f'{name(code)}   ·   {code.upper()}\n', 'big')
            put(f"Wynik rozpoznania    {format_score(analysis['confidence'])}\n", 't0')
            if analysis['only_script_candidate']:
                put('W tym zestawie tylko jeden język używa tego pisma.\n', 'sub')
            if analysis['uncertain']:
                put('Wynik niejednoznaczny. Dodaj więcej kontekstu.\n', 'warning')
            put('Pismo\n', 'title')
            put(analysis['script']['name'] + '\n', 'body')
            put('Rodzina językowa\n', 'title')
            family = {'Slavic': 'Słowiańska', 'Germanic': 'Germańska', 'Romance': 'Romańska',
                      'Sino-Tibetan': 'Chińsko-tybetańska', 'Turkic': 'Turkijska',
                      'Semitic': 'Semicka', 'Baltic': 'Bałtycka'}.get(main['family'], main['family'])
            put(family + '\n', 'body')
            if len(analysis['predictions']) > 1:
                put('Inne hipotezy\n', 'title')
                for item in analysis['predictions'][1:]:
                    put(f"{name(item['language'])}   {format_score(item['confidence'])}\n")
        mode = 'model + słownik' if analysis['mode'] == 'hybrid' else 'sam model'
        put(f"\n{analysis['algorithm']}   ·   {mode}\n")
        put('Wynik to ocena dopasowania, nie gwarancja poprawności.')
        f.config(state='disabled')
        self.copy.config(state='normal')
        self.log(f"Analiza {len(text)} znaków • " + ', '.join(p['language'] for p in analysis['shares']))

    def copy_result(self):
        set_clipboard(self.output, self.output.get('1.0', 'end-1c'))
        self.copy.config(text='Skopiowano')
        self.root.after(1200, lambda: self.copy.config(text='Kopiuj wynik'))

    def autotest(self):
        def work():
            d = self.detector
            rows = []
            hits = 0
            supported = set(d.languages)
            for code, text in self.test_cases:
                if code not in supported:
                    continue
                pred, score, _ = d.predict(text)
                hits += pred == code
                rows.append(f"{code:5} → {pred or '?':5} {score:7.1%}   "
                            f"{'OK' if pred == code else 'BŁĄD':6}   {text[:50]}")
            total = len(rows)
            mode = 'model + słownik' if d.evidence.enabled else 'sam model'
            header = [f'{d.algorithm} · {mode}', self.run.root.name, 'test_languages.txt',
                      f'Poprawne {hits}/{total} · {hits/total:.1%}' if total else 'Brak pasujących tekstów',
                      f'Pominięto {len(self.test_cases)-total} tekstów spoza zestawu języków.', '']
            return '\n'.join(header + rows)
        def done(content):
            replace(self.tests, content)
            self.log('Zakończono test.')
        self.task('Testowanie', work, done)

    def save(self, data, prefix):
        folder = self.run.root / 'checks' if self.run else Path.cwd()
        folder.mkdir(exist_ok=True)
        filename = filedialog.asksaveasfilename(initialdir=str(folder), defaultextension='.txt',
                    initialfile=f'{prefix}_{datetime.now():%Y%m%d_%H%M%S}.txt', filetypes=[('Tekst', '*.txt')])
        if filename:
            try:
                Path(filename).write_text(data, encoding='utf-8')
                self.log(f'Zapisano {filename}')
            except OSError as err:
                messagebox.showerror('Nie udało się zapisać', str(err))

    def save_report(self):
        self.save('\n\n'.join(field.get('1.0', 'end') for field in (self.tests, self.models, self.logs)),
                  'raport')

    def open_results(self):
        if self.run and hasattr(os, 'startfile'):
            os.startfile(str(self.run.root))
        elif self.run:
            messagebox.showinfo('Folder wyników', str(self.run.root))


def launch():
    root = tk.Tk()
    LanguageDetectorGUI(root)
    root.mainloop()


if __name__ == '__main__':
    launch()

"""Build the read-only local lexicon from the wordfreq 3.1.1 wheel (msgpack required)."""
import gzip
import sqlite3
import sys
import zipfile
from pathlib import Path

import msgpack

OUT = Path(__file__).resolve().parents[1] / 'resources'


def build(wheel):
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(wheel) as source, sqlite3.connect(OUT / 'words.db') as db:
        meta = source.read('wordfreq-3.1.1.dist-info/METADATA').decode()
        (OUT / 'SOURCES.md').write_text(
            '# Dane o częstości słów\n\n'
            'Baza words.db zawiera wybrane słowa z pakietu [wordfreq 3.1.1]'
            '(https://pypi.org/project/wordfreq/3.1.1/) autorstwa Robyn Speer. '
            'Dane pochodzą m.in. z OpenSubtitles. Zachowano litery i wartości '
            'częstości w centybelach, zmieniono format na SQLite i ujednolicono kody języków. '
            'Baza jest dostępna na licencji [CC BY-SA 4.0]'
            '(https://creativecommons.org/licenses/by-sa/4.0/). '
            'Poniżej oryginalne informacje o źródłach danych i licencjach.\n\n'
            + meta[meta.index('## License'):], encoding='utf-8')
        db.execute('CREATE TABLE freq(word TEXT, lang TEXT, cost INTEGER, '
                   'PRIMARY KEY(word, lang)) WITHOUT ROWID')
        for path in sorted(source.namelist()):
            if not path.startswith('wordfreq/data/small_'):
                continue
            code = Path(path).name.split('.')[0][6:]
            if code in ('en', 'pl', 'ru', 'uk', 'cs', 'fr', 'es', 'de', 'it', 'pt', 'zh', 'ja'):
                path = path.replace('small_', 'large_')
            code = {'nb': 'no', 'fil': 'tl'}.get(code, code)
            bins = msgpack.unpackb(gzip.decompress(source.read(path)), raw=False)
            if bins[0] != {'format': 'cB', 'version': 1}:
                raise ValueError(path)
            db.executemany('INSERT OR IGNORE INTO freq VALUES (?, ?, ?)',
                           ((w.lower(), code, cost) for cost, words in enumerate(bins[1:571])
                            for w in words if len(w) <= 35 and w.isalpha()))
        db.commit()
        db.execute('VACUUM')
        print(db.execute('SELECT count(distinct lang), count(*) FROM freq').fetchone())


if __name__ == '__main__':
    build(sys.argv[1])

"""Powtarzalny, lokalny trening na słowach EN, PL i RU z bazy wordfreq."""
import sqlite3
from contextlib import closing

from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from audit import write_json
from config import RANDOM_STATE, language_script
from runs import BASE_DIR, Run
from train import train_complete_model


def samples(limit):
    with closing(sqlite3.connect((BASE_DIR / 'resources/words.db').as_uri() + '?mode=ro',
                                 uri=True)) as db:
        db.execute("""CREATE TEMP TABLE shortlist AS SELECT word, lang, cost FROM freq
                      WHERE lang IN ('en','pl','ru') AND length(word) BETWEEN 3 AND 18""")
        db.execute("CREATE INDEX word_index ON shortlist(word)")
        for lang in ('en', 'pl', 'ru'):
            yield from db.execute("""
                SELECT word,lang FROM shortlist AS s WHERE lang=?
                AND NOT EXISTS (SELECT 1 FROM shortlist AS other WHERE other.word=s.word
                                AND other.lang!=s.lang AND other.cost < s.cost+100)
                ORDER BY cost, word LIMIT ?
            """, (lang, limit))


def train_words(model_names=None, limit=5000, keep_candidates=True, activate=False):
    if limit < 20:
        raise ValueError('Wybierz co najmniej 20 słów na język.')
    run = Run.create('words')
    words = [(w, code) for w, code in samples(limit)
             if (code != 'en' or w.isascii())
             and (code != 'pl' or all(c in 'abcdefghijklmnopqrstuvwxyzćąęłńóśźż' for c in w))
             and (code != 'ru' or all('а' <= c <= 'я' or c == 'ё' for c in w))]
    train, test = train_test_split(words, test_size=0.2, random_state=RANDOM_STATE,
                                   stratify=[code for w, code in words])

    def unpack(rows):
        return ([w for w, _ in rows], [c for _, c in rows],
                [language_script(c) for _, c in rows])

    info = {'dataset': 'wordfreq 3.1.1', 'unit': 'single word', 'limit_per_language': limit,
            'samples': len(words), 'evaluation': 'base model only, no frequency lookup'}
    write_json(info, run.reports / 'data/dataset_composition.json')
    with threadpool_limits(limits=2):
        metrics = train_complete_model(*unpack(train), *unpack(test), run=run,
                                       run_eda=False, model_names=model_names, feature_limits=(4000, 1000),
                                       keep_candidates=keep_candidates, leakage_report=info)
    run.finish('Słowa · PL / EN / RU', metrics, activate=activate)
    return metrics

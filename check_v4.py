"""Reproducible regression checks on project examples. No fitting or downloads."""
from datetime import datetime
from pathlib import Path

from audit import write_json
from predict import LanguageDetector, read_test_cases
from runs import resolve_run
from segments import tokenize

# Expected order, including returns to a language already seen.
MIXED = [
    ('ru en pl', 'Привет, как дела? Hello, how are you? Cześć, jak się masz?'),
    ('pl en ru', 'Jutro idę do pracy. Today I am at home. Вечером почитаю книгу.'),
    ('en pl', 'This is a simple test. To jest prosty test.'),
    ('pl en', 'Lubię czytać książki and I enjoy watching movies.'),
    ('ru en pl', 'Привет мир hello world cześć świecie'),
    ('en ru en', 'Hello from London привет из Москвы today'),
    ('en zh en', 'Machine learning 机器学习 is useful today'),
    ('de fr', 'Guten Morgen! Bonjour tout le monde.'),
    ('pl en ru', 'Dzień dobry! How are you today? Всё отлично!'),
    ('uk en pl', 'Доброго ранку! Good morning! Dzień dobry!'),
    ('en ru pl', 'HelloПриветCześć'),
    ('en pl ru', 'Hi, cześć! Привет'),
    ('pl ru en', 'To jest mój projekt. Это мой проект. This is my project.'),
    ('es fr', 'Buenos días, ¿cómo estás? Bonjour, comment ça va ?'),
    ('ru pl en ru', 'Москва сегодня. Warszawa jutro. London next week. Снова дома.'),
]


def excerpt(text, limit=24):
    chunk = text[:limit]
    if len(text) > limit and text[limit].isalpha() and ' ' in chunk:
        chunk = chunk.rsplit(' ', 1)[0]
    return chunk.strip()


def check(run, model=None):
    detector = LanguageDetector(run.models, model)
    supported = set(detector.languages)
    full, short, mixed = [], [], []
    for expected, text in read_test_cases():
        if expected not in supported:
            continue
        result = detector.analyze(text)
        full.append({'expected': expected, 'detected': result['language'],
                     'segments': [p['language'] for p in result['segments']]})
        phrase = excerpt(text)
        if not list(tokenize(phrase)):
            continue
        detector.evidence.enabled = False
        raw, base_score, _ = detector.predict(phrase)
        detector.evidence.enabled = True
        enhanced, score, _ = detector.predict(phrase)
        short.append({'expected': expected, 'text': phrase, 'base': raw, 'base_score': base_score,
                      'detected': enhanced, 'score': score})
    for codes, text in MIXED:
        if not set(codes.split()) <= supported:
            continue
        result = detector.analyze(text)
        detected = ' '.join(p['language'] for p in result['segments'])
        mixed.append({'expected': codes, 'detected': detected, 'text': text})

    def hits(rows, key='detected'):
        return sum(row['expected'] == row[key] for row in rows)

    return {
        'run': run.root.name, 'model': detector.model_name,
        'scope': 'Project regression cases. Not an independent estimate of generalization.',
        'summary': {
            'documents': len(full), 'documents_correct': hits(full),
            'single_label_cases_split': sum(len(row['segments']) > 1 for row in full),
            'excerpts': len(short), 'base_correct': hits(short, 'base'),
            'hybrid_correct': hits(short), 'mixed': len(mixed), 'exact_order': hits(mixed),
        },
        'documents': full, 'excerpts': short, 'mixed': mixed,
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--run')
    parser.add_argument('--model')
    args = parser.parse_args()
    run = resolve_run(args.run)
    report = check(run, args.model)
    path = Path(run.root, 'checks', f"check-{report['model']}-{datetime.now():%Y%m%d-%H%M%S}.json")
    write_json(report, path)
    print(report['summary'])
    print(path)

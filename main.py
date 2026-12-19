"""Interfejs wiersza polecen systemu detekcji jezyka i pisma.

Podkomendy:
    train      trening z porownaniem algorytmow uczenia maszynowego
    predict    rozpoznanie jezyka podanego tekstu (lub tryb interaktywny)
    autotest   ocena na zbiorze test_languages.txt
    report     tabela porownania algorytmow z ostatniego treningu
    audit      kontrola pisma i zestawu niezaleznego od OSCAR
    languages  lista skonfigurowanych jezykow wedlug pisma
    models     lista dostepnych algorytmow
    gui        uruchomienie interfejsu graficznego
"""

import argparse
import os
import sys
from collections import defaultdict

from config import (
    LANGUAGES,
    SAMPLE_OVERRIDES,
    SAMPLES_PER_LANGUAGE,
    language_name,
    language_script,
    languages_by_script,
    script_name,
)
from models import ALL_MODELS, DEFAULT_MODELS, MODEL_REGISTRY
from predict import TEST_FILE, read_test_cases
from runs import BASE_DIR, candidates, list_runs, resolve_run

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _load_detector(args=None):
    from predict import LanguageDetector, ModelsNotFoundError
    try:
        if args is None:
            return LanguageDetector()
        return LanguageDetector(resolve_run(args.run).models, args.model, not args.model_only)
    except (ModelsNotFoundError, ValueError) as exc:
        print(f"\n{exc}")
        return None


# --- Podkomendy --------------------------------------------------------------

def cmd_train(args):
    languages = args.languages.split(',') if args.languages else None
    models = args.models.split(',') if args.models else None
    if args.words:
        from short_train import train_words
        train_words(models, args.samples or 5000, args.keep_candidates)
        return 0
    from main_train import run_training
    run_training(
        languages=languages,
        samples=args.samples,
        model_names=models,
        keep_candidates=args.keep_candidates,
        run_eda=not args.no_eda,
    )
    return 0


def cmd_predict(args):
    detector = _load_detector(args)
    if detector is None:
        return 1

    from predict import _print_analysis
    from predict import main as interactive

    print(f"Algorytm: {detector.algorithm} | jezykow: {len(detector.languages)}")

    if args.file:
        with open(args.file, 'r', encoding='utf-8') as handle:
            text = handle.read()
    else:
        text = ' '.join(args.text).strip()

    if not text:
        interactive(detector)
        return 0

    _print_analysis(detector.analyze(text, top_k=args.top))
    return 0


def cmd_autotest(args):
    detector = _load_detector(args)
    if detector is None:
        return 1

    cases = read_test_cases(args.file)
    if not cases:
        print(f"Brak przypadkow testowych w pliku {args.file}")
        return 1

    print("=" * 78)
    print(f" AUTO-TEST: {len(cases)} przypadkow | algorytm: {detector.algorithm}")
    print("=" * 78)
    print(f"\n {'Oczek':<6} {'Wykryty':<8} {'Pewnosc':<10} {'Pismo':<12} {'Status':<7} Tekst")
    print("-" * 78)

    correct = 0
    per_script = defaultdict(lambda: [0, 0])
    unsupported = []

    for expected, text in cases:
        if expected not in detector.languages:
            unsupported.append(expected)
            continue

        analysis = detector.analyze(text, top_k=3)
        detected = analysis['language'] or '-'
        ok = detected == expected
        correct += ok

        script = language_script(expected)
        per_script[script][1] += 1
        per_script[script][0] += ok

        print(f" {expected:<6} {detected:<8} {analysis['confidence']:<9.1%} "
              f"{analysis['script']['script']:<12} {'OK' if ok else 'FAIL':<7} {text[:28]}...")

    tested = sum(count for _, count in per_script.values())
    print("-" * 78)
    if unsupported:
        print(f" Pominieto (jezyk nie ma modelu): {', '.join(unsupported)}")
    if not tested:
        print(" Brak przypadkow do oceny.")
        return 1

    print(f" WYNIK: {correct}/{tested} poprawnych ({correct / tested * 100:.1f}%)")
    print("\n Skutecznosc wedlug pisma:")
    for script in sorted(per_script, key=lambda s: -per_script[s][1]):
        hits, total = per_script[script]
        print(f"   {script_name(script):<24} {hits:>3}/{total:<3} ({hits / total * 100:5.1f}%)")
    print("=" * 78)
    return 0


def cmd_report(args):
    import joblib

    run = resolve_run(args.run)
    path = run.models / 'model_metadata.pkl'
    if not os.path.exists(path):
        print("Brak metadanych treningu. Uruchom najpierw: python main.py train")
        return 1

    meta = joblib.load(path)
    print("=" * 78)
    print(f" PORÓWNANIE ALGORYTMÓW • {run.root.name}")
    print(f" Zbiór porównania: {meta.get('selection_split', 'test (V3)')}")
    print(f" Test zwycięzcy: {meta['metrics']['accuracy']:.2%}")
    print("=" * 78)
    print(f" Data:              {meta.get('trained_at', 'n/d')}")
    print(f" Liczba jezykow:    {meta.get('n_classes', 'n/d')}")
    print(f" Wybrany algorytm:  {meta.get('label', 'n/d')}")
    print("-" * 78)
    print(f" {'Model':<28}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}"
          f"{'F1':>9}{'F1 makro':>10}")
    print("-" * 78)
    for row in meta.get('comparison', []):
        print(f" {row['label']:<28}{row['accuracy']:>10.4f}{row['precision_weighted']:>11.4f}"
              f"{row['recall_weighted']:>9.4f}{row['f1_weighted']:>9.4f}{row['f1_macro']:>10.4f}")
    leakage = meta.get("leakage") or {}
    if leakage:
        print(f" random_state:      {meta.get('random_state', leakage.get('random_state', 'n/d'))}")
        print(f" TF-IDF uczony na:  {meta.get('vectorizer_fit_on', 'n/d')}")
        print(f" Skala wyniku:      {meta.get('confidence_kind', 'stały mnożnik SVM')}")
        print(f" Usuniete kopie testu: dokladne {leakage.get('exact_removed', 0)}, "
              f"bliskie {leakage.get('near_removed', 0)}")
    confusions = meta.get("top_confusions") or []
    if confusions:
        print("-" * 78)
        print(" Najczestsze pomylki:")
        for row in confusions[:8]:
            print(f"   {row['true']} -> {row['predicted']}: {row['count']}")
    print("=" * 78)
    return 0


def _print_script_checks():
    from audit import script_gate_report
    from preprocess import clean_text, detect_script

    probes = [
        ("latin", "The language of London and New York is English today"),
        ("cyrillic", "Сегодня в Москве идёт снег и люди спешат домой"),
        ("devanagari", "आज दिल्ली में मौसम बहुत अच्छा है और लोग बाहर हैं"),
        ("han", "人工智能的快速发展改变了许多行业和技术"),
        ("japanese", "機械学習は東京で広く使われています"),
        ("arabic", "الذكاء الاصطناعي يغير العديد من الصناعات اليوم"),
        ("hangul", "안녕하세요 오늘 서울의 날씨가 정말 좋습니다"),
        ("thai", "วันนี้อากาศในกรุงเทพดีมากครับ"),
        ("mixed", "hello world today привет мир сегодня"),
    ]
    print("\n Pismo (heurystyka Unicode)")
    print("-" * 78)
    failed = 0
    for expected, text in probes:
        detected = detect_script(text, threshold=0.6 if expected == "mixed" else 0.5)
        ok = detected == expected
        failed += not ok
        print(f"  {expected:<12} wykryto {detected:<12} {'OK' if ok else 'FAIL'}")
    digits = detect_script("1234567890")
    emoji = detect_script("12345 😀😀 ###")
    cleaned = clean_text("hello 😀 world ### today")
    print(f"  liczby       wykryto {digits}")
    print(f"  emoji/znaki  wykryto {emoji}")
    print(f"  po czyszczeniu emoji: {cleaned}")
    gate = script_gate_report("人工智能的快速发展")
    print("  Krotki tekst han: "
          f"pismo={gate['script']}, przyjety={gate['accepted']}, "
          f"jako lacina bylby przyjety={gate['would_accept_as_latin']}")
    return failed == 0 and digits == "unknown" and emoji == "unknown" and "😀" not in cleaned


def cmd_audit(args):
    from audit import (
        REQUIRED_CATEGORIES,
        SIMILAR_PAIRS,
        evaluate_independent,
        load_independent_cases,
        summarize_independent,
    )

    cases = load_independent_cases(args.file)
    print("=" * 78)
    print(" AUDYT: PISMO I ZESTAW NIEZALEZNY OD OSCAR")
    print("=" * 78)
    by_category = {}
    for case in cases:
        by_category.setdefault(case["category"], set()).add(case["language"])
    missing = [name for name in REQUIRED_CATEGORIES if name not in by_category]
    print(f" Przypadki reczne: {len(cases)} w pliku {args.file}")
    for name in REQUIRED_CATEGORIES:
        langs = ", ".join(sorted(by_category.get(name, ()))) or "-"
        print(f"   {name:<10} {langs}")
    present = {case["language"] for case in cases if case["category"] == "similar"}
    pairs_ok = True
    for left, right in SIMILAR_PAIRS:
        ok = left in present and right in present
        pairs_ok = pairs_ok and ok
        print(f"   para {left}/{right}: {'OK' if ok else 'BRAK'}")
    scripts_ok = _print_script_checks()

    if not pairs_ok:
        print("\n Zestaw podobnych jezykow jest niepelny.")
        return 1
    if missing:
        print(f"\n Brak kategorii: {', '.join(missing)}")
        return 1
    if not scripts_ok:
        print("\n Heurystyka pisma nie przeszla probek kontrolnych.")
        return 1

    detector = _load_detector()
    if detector is None:
        print("\n Model jezyka nie jest wytrenowany, wiec przypadki reczne")
        print(" zostaly tylko sprawdzone strukturalnie.")
        print(" Uruchom: python main.py train")
        return 0

    rows = evaluate_independent(detector, cases)
    summary = summarize_independent(rows)
    print("\n Wynik na tekstach spoza OSCAR")
    print("-" * 78)
    for name in REQUIRED_CATEGORIES:
        bucket = summary.get(name, {"total": 0, "correct": 0, "rejected": 0})
        print(f"  {name:<10} {bucket['correct']}/{bucket['total']} "
              f"poprawnych, bez rozpoznania: {bucket['rejected']}")
    print("\n Szczegoly")
    for row in rows:
        status = "OK" if row["correct"] else ("KROTKI" if row["rejected"] else "FAIL")
        predicted = row["predicted"] or "-"
        print(f"  {row['category']:<8} {row['expected']:<6} -> {predicted:<6} "
              f"{row['script'] or '-':<10} {status}  {row['text'][:42]}")
    return 0


def cmd_languages(args):
    grouped = languages_by_script()
    print("=" * 78)
    print(f" SKONFIGUROWANE JEZYKI: {len(LANGUAGES)} w {len(grouped)} systemach pisma")
    print("=" * 78)
    for script in sorted(grouped, key=lambda s: (-len(grouped[s]), s)):
        codes = grouped[script]
        print(f"\n {script_name(script)} [{script}] - {len(codes)} jezykow")
        for code in codes:
            budget = SAMPLE_OVERRIDES.get(code, SAMPLES_PER_LANGUAGE)
            print(f"   {code:<5} {language_name(code):<24} probek: {budget}")
    return 0


def cmd_models(args):
    print("=" * 78)
    print(" DOSTEPNE ALGORYTMY")
    print("=" * 78)
    for name in ALL_MODELS:
        spec = MODEL_REGISTRY[name]
        default = ' (w domyslnym porownaniu)' if name in DEFAULT_MODELS else ''
        print(f"\n {name}{default}")
        print(f"   {spec.label} | rodzina: {spec.family}")
        print(f"   {spec.notes}")
    print("\n Zestawy: default, fast, all")
    print(" Przyklad: python main.py train --models random_forest,linear_svm,mlp")
    return 0


def cmd_runs(args):
    for i, run in enumerate(list_runs()):
        info = run.metadata()
        names = candidates(run.models, info['best_algorithm'])
        print('*' if i == 0 else ' ', run.root.name, info['source'], '·', info['n_languages'])
        print('    ' + ', '.join(names))
    return 0


def cmd_gui(args):
    from gui import launch
    launch()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog='main.py',
        description='System klasyfikacji jezykow naturalnych i pism (uczenie maszynowe).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest='command')

    train = sub.add_parser('train', help='trening z porownaniem algorytmow')
    train.add_argument('--samples', type=int, default=None,
                       help='liczba probek na jezyk (domyslnie wg konfiguracji)')
    train.add_argument('--languages', default=None,
                       help='lista kodow jezykow rozdzielona przecinkami')
    train.add_argument('--models', default=None,
                       help="algorytmy do porownania albo zestaw: default, fast, all")
    train.add_argument('--words', action='store_true', help='lokalny trening słów PL / EN / RU')
    storage = train.add_mutually_exclusive_group()
    storage.add_argument('--keep-candidates', dest='keep_candidates', action='store_true', default=True,
                         help='zapisz wszystkie modele (domyślnie)')
    storage.add_argument('--best-only', dest='keep_candidates', action='store_false',
                         help='zachowaj wyłącznie zwycięzcę')

    train.add_argument('--no-eda', action='store_true', help='pomin analize eksploracyjna')
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser('predict', help='rozpoznaj jezyk tekstu')
    predict.add_argument('text', nargs='*', help='tekst do analizy')
    predict.add_argument('--file', default=None, help='wczytaj tekst z pliku')
    predict.add_argument('--top', type=int, default=5, help='liczba hipotez do pokazania')
    predict.set_defaults(func=cmd_predict)

    autotest = sub.add_parser('autotest', help=f'ocena na zbiorze {TEST_FILE}')
    autotest.add_argument('--file', default=TEST_FILE)
    autotest.set_defaults(func=cmd_autotest)

    report = sub.add_parser('report', help='raport z wybranego treningu')
    report.set_defaults(func=cmd_report)
    for cmd in (predict, autotest, report):
        cmd.add_argument('--run', help='identyfikator z polecenia runs')
    for cmd in (predict, autotest):
        cmd.add_argument('--model', help='nazwa zapisanego algorytmu')
        cmd.add_argument('--model-only', action='store_true', help='bez słownika i filtru pisma')
    sub.add_parser('runs', help='zapisane treningi i modele').set_defaults(func=cmd_runs)
    audit = sub.add_parser('audit', help='kontrola pisma i zestawu spoza OSCAR')
    audit.add_argument('--file', default=str(BASE_DIR / 'independent_cases.txt'))
    audit.set_defaults(func=cmd_audit)
    sub.add_parser('languages', help='lista jezykow wedlug pisma').set_defaults(func=cmd_languages)
    sub.add_parser('models', help='lista algorytmow').set_defaults(func=cmd_models)
    sub.add_parser('gui', help='interfejs graficzny').set_defaults(func=cmd_gui)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, 'func', None):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

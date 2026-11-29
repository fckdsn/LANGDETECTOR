"""Orkiestracja treningu: podzial surowych danych, czyszczenie, trening."""

import os
import sys

from audit import (
    class_balance,
    dedupe_rows,
    purge_test_leaks,
    split_records,
    write_json,
)
from config import (
    LANGUAGES,
    MAX_TEXT_CHARS,
    OUTPUT_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    language_script,
    min_text_length,
)
from preprocess import clean_text, script_share
from train import train_complete_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Dokument musi zawierac przynajmniej tyle znakow pisma deklarowanego dla
# danego jezyka. Filtr usuwa z korpusu strony bedace w praktyce w innym jezyku
# (np. angielskie menu na stronie tajskiej) oraz smieciowe wpisy.
MIN_SCRIPT_SHARE = 0.3
SUSPICIOUS_SCRIPT_SHARE = 0.5


def prepare_samples(records, min_script_share=MIN_SCRIPT_SHARE):
    """Czysci teksty jednej czesci zbioru i odrzuca puste oraz zle metki.

    Etykieta pisma pochodzi z konfiguracji jezyka. Heurystyka Unicode sluzy
    wylacznie do odrzucenia dokumentow, ktore nie sa napisane deklarowanym
    pismem. Funkcja nie oglada drugiej czesci podzialu.
    """
    texts, labels, scripts = [], [], []
    dropped_empty = 0
    dropped_invalid = 0
    dropped_short = 0
    dropped_script = 0
    suspicious_script = 0

    for record in records:
        language = record["language"]
        script = language_script(language)
        raw = record.get("text") or ""
        if not str(raw).strip():
            dropped_empty += 1
            continue
        text = clean_text(str(raw)[:MAX_TEXT_CHARS])
        if not text:
            dropped_empty += 1
            continue
        if not any(char.isalpha() for char in text):
            dropped_invalid += 1
            continue
        if len(text) < min_text_length(script, training=True):
            dropped_short += 1
            continue
        share = script_share(text, script)
        if share < min_script_share:
            dropped_script += 1
            continue
        if share < SUSPICIOUS_SCRIPT_SHARE:
            suspicious_script += 1

        texts.append(text)
        labels.append(language)
        scripts.append(script)

    stats = {
        "kept": len(texts),
        "languages": len(set(labels)),
        "scripts": len(set(scripts)),
        "dropped_empty": dropped_empty,
        "dropped_invalid": dropped_invalid,
        "dropped_short": dropped_short,
        "dropped_script": dropped_script,
        "suspicious_script": suspicious_script,
    }
    print(f"\nPrzygotowano {stats['kept']} probek, {stats['languages']} jezykow, "
          f"{stats['scripts']} pism")
    print(f"  Odrzucono puste:               {dropped_empty}")
    print(f"  Odrzucono bez liter:           {dropped_invalid}")
    print(f"  Odrzucono zbyt krotkie:        {dropped_short}")
    print(f"  Odrzucono niezgodne z pismem:  {dropped_script}")
    print(f"  Podejrzana metka pisma (<{SUSPICIOUS_SCRIPT_SHARE:.0%}): {suspicious_script}")
    return texts, labels, scripts, stats


def load_records(languages=None, samples=None):
    from data_loader import load_multiple_languages

    print("=" * 70)
    print("POBIERANIE DANYCH")
    print("=" * 70)
    records = load_multiple_languages(languages or LANGUAGES, samples)
    if not records:
        raise RuntimeError(
            "Nie pobrano zadnych danych. Sprawdz token HF_TOKEN i polaczenie z siecia."
        )
    return records


def _filter_unseen_labels(texts, labels, scripts, known):
    kept = [
        (text, label, script)
        for text, label, script in zip(texts, labels, scripts)
        if label in known
    ]
    removed = len(texts) - len(kept)
    if not kept:
        return [], [], [], removed
    kept_texts, kept_labels, kept_scripts = zip(*kept)
    return list(kept_texts), list(kept_labels), list(kept_scripts), removed


def build_training_splits(records):
    """Dzieli surowe rekordy, potem niezaleznie czysci train i test."""
    train_raw, test_raw, split_info = split_records(records)
    print("\nPodzial przed czyszczeniem i TF-IDF "
          f"(random_state={split_info['random_state']})")
    print(f"  Surowe train/test: {split_info['n_train_raw']}/{split_info['n_test_raw']}")
    if split_info["dropped_rare_languages"]:
        print("  Jezyki ponizej progu liczebnosci: "
              + ", ".join(split_info["dropped_rare_languages"]))

    print("\n--- Czesc treningowa ---")
    train_texts, train_labels, train_scripts, train_stats = prepare_samples(train_raw)
    print("\n--- Czesc testowa ---")
    test_texts, test_labels, test_scripts, test_stats = prepare_samples(test_raw)

    train_texts, train_labels, train_scripts, train_dupes = dedupe_rows(
        train_texts, train_labels, train_scripts,
    )
    test_texts, test_labels, test_scripts, test_dupes = dedupe_rows(
        test_texts, test_labels, test_scripts,
    )
    test_texts, test_labels, test_scripts, leak_stats = purge_test_leaks(
        train_texts, test_texts, test_labels, test_scripts,
    )
    test_texts, test_labels, test_scripts, unseen = _filter_unseen_labels(
        test_texts, test_labels, test_scripts, set(train_labels),
    )
    balance = class_balance(train_labels)

    report = {
        "random_state": RANDOM_STATE,
        "split_before_processing": True,
        "vectorizer_fit_on": "train",
        "svm_calibration": "softmax_fixed_temperature",
        "split": split_info,
        "train_cleaning": train_stats,
        "test_cleaning": test_stats,
        "train_internal_dupes_removed": train_dupes,
        "test_internal_dupes_removed": test_dupes,
        "exact_removed": leak_stats["exact_removed"],
        "near_removed": leak_stats["near_removed"],
        "test_labels_missing_from_train": unseen,
        "n_train": len(train_texts),
        "n_test": len(test_texts),
        "balance": balance,
    }
    print("\nKontrola wycieku i balansu")
    print(f"  Duplikaty wewnatrz train: {train_dupes}")
    print(f"  Duplikaty wewnatrz test:  {test_dupes}")
    print(f"  Identyczne train/test usuniete z testu: {leak_stats['exact_removed']}")
    print(f"  Niemal identyczne usuniete z testu:     {leak_stats['near_removed']}")
    print(f"  Klasy: {balance['n_classes']}, "
          f"min/max probek: {balance['min']}/{balance['max']}")
    if balance["ratio_max_min"] and balance["ratio_max_min"] > 3:
        print(f"  Klasy niezbalansowane, stosunek max/min = {balance['ratio_max_min']:.2f}")

    if not train_texts or not test_texts:
        raise RuntimeError(
            "Po filtrach i usunieciu wyciekow train albo test jest pusty."
        )
    return (train_texts, train_labels, train_scripts,
            test_texts, test_labels, test_scripts, report)


def run_training(languages=None, samples=None, model_names=None,
                 keep_candidates=False, run_eda=True):
    records = load_records(languages, samples)
    (train_texts, train_labels, train_scripts,
     test_texts, test_labels, test_scripts, report) = build_training_splits(records)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(REPORTS_DIR, "leakage_audit.json")
    write_json(report, report_path)
    print(f"  Raport kontroli: {report_path}")

    results = train_complete_model(
        train_texts, train_labels, train_scripts,
        test_texts, test_labels, test_scripts,
        model_names=model_names,
        keep_candidates=keep_candidates,
        run_eda=run_eda,
        leakage_report=report,
    )
    print(f"\nWszystkie pliki wynikowe w katalogu '{OUTPUT_DIR}/'")
    return results


def main():
    run_training()


if __name__ == "__main__":
    main()

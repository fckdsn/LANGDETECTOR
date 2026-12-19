"""Kontrole wycieku danych, jakosci korpusu i niezaleznej ewaluacji.

Podzial na train i test odbywa sie na surowych dokumentach, zanim czyszczenie
albo TF-IDF zobacza tekst. Slownik n-gramow wolno uczyc tylko na train.
Kalibracja prawdopodobienstw SVM to staly softmax na marginesach
(``SoftmaxSVC``), bez dopasowania do etykiet testowych.
"""

import json
import os
from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE, TEST_SIZE, min_text_length
from preprocess import clean_text, detect_script, script_profile

MIN_CLASS_COUNT = 5
NEAR_PREFIX = 48
NEAR_JACCARD = 0.85
INDEPENDENT_FILE = "independent_cases.txt"

REQUIRED_CATEGORIES = ("short", "word", "typo", "similar", "mixed")
SIMILAR_PAIRS = (("ru", "uk"), ("pl", "cs"))


def split_records(records, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                  min_count=MIN_CLASS_COUNT):
    """Dzieli surowe dokumenty. Czyszczenie i wektoryzacja sa poza ta funkcja."""
    counts = Counter(record["language"] for record in records)
    dropped = sorted(lang for lang, count in counts.items() if count < min_count)
    kept = [record for record in records if counts[record["language"]] >= min_count]
    languages = {record["language"] for record in kept}
    if len(languages) < 2:
        raise RuntimeError(
            "Za malo klas z wystarczajaca liczba dokumentow, aby podzielic zbior."
        )

    labels = [record["language"] for record in kept]
    indices = np.arange(len(kept))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    train = [kept[int(i)] for i in train_idx]
    test = [kept[int(i)] for i in test_idx]
    info = {
        "random_state": random_state,
        "test_size": test_size,
        "min_class_count": min_count,
        "dropped_rare_languages": dropped,
        "n_train_raw": len(train),
        "n_test_raw": len(test),
        "split_before_processing": True,
    }
    return train, test, info


def dedupe_rows(texts, labels, scripts):
    """Zostawia pierwsze wystapienie identycznego tekstu w jednej czesci zbioru."""
    seen = set()
    kept_texts, kept_labels, kept_scripts = [], [], []
    removed = 0
    for text, label, script in zip(texts, labels, scripts):
        if text in seen:
            removed += 1
            continue
        seen.add(text)
        kept_texts.append(text)
        kept_labels.append(label)
        kept_scripts.append(script)
    return kept_texts, kept_labels, kept_scripts, removed


def _shingles(text, size=5):
    if len(text) <= size:
        return {text} if text else set()
    return {text[i:i + size] for i in range(len(text) - size + 1)}


def jaccard(left, right):
    left_set, right_set = _shingles(left), _shingles(right)
    union = left_set | right_set
    if not union:
        return 1.0
    return len(left_set & right_set) / len(union)


def purge_test_leaks(train_texts, test_texts, test_labels, test_scripts,
                     prefix_len=NEAR_PREFIX, threshold=NEAR_JACCARD):
    """Usuwa z testu kopie i niemal kopie dokumentow treningowych."""
    exact = set(train_texts)
    by_prefix = {}
    for text in train_texts:
        by_prefix.setdefault(text[:prefix_len], []).append(text)

    kept_texts, kept_labels, kept_scripts = [], [], []
    exact_removed = 0
    near_removed = 0
    for text, label, script in zip(test_texts, test_labels, test_scripts):
        if text in exact:
            exact_removed += 1
            continue
        near = False
        for other in by_prefix.get(text[:prefix_len], ()):
            if jaccard(text, other) >= threshold:
                near = True
                break
        if near:
            near_removed += 1
            continue
        kept_texts.append(text)
        kept_labels.append(label)
        kept_scripts.append(script)
    stats = {"exact_removed": exact_removed, "near_removed": near_removed}
    return kept_texts, kept_labels, kept_scripts, stats


def class_balance(labels):
    counts = Counter(labels)
    if not counts:
        return {
            "n_classes": 0,
            "min": 0,
            "max": 0,
            "ratio_max_min": None,
            "per_class": {},
        }
    values = list(counts.values())
    lowest, highest = min(values), max(values)
    return {
        "n_classes": len(counts),
        "min": lowest,
        "max": highest,
        "ratio_max_min": highest / lowest,
        "per_class": dict(sorted(counts.items())),
    }


def top_confusions(y_true, y_pred, classes, limit=15):
    """Pary (liczba, prawdziwa klasa, przewidziana klasa) bez przekatnej."""
    labels = list(range(len(classes)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pairs = []
    for row in labels:
        for col in labels:
            if row == col or matrix[row, col] == 0:
                continue
            pairs.append((int(matrix[row, col]), classes[row], classes[col]))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    return pairs[:limit]


def script_gate_report(text):
    """Pokazuje, jak bledne pismo zmieniloby prog dlugosci tekstu."""
    cleaned = clean_text(text)
    script = detect_script(cleaned) if cleaned else "unknown"
    length = len(cleaned)
    return {
        "script": script,
        "length": length,
        "minimum": min_text_length(script),
        "accepted": length >= min_text_length(script),
        "would_accept_as_latin": length >= min_text_length("latin"),
        "would_accept_as_han": length >= min_text_length("han"),
        "profile": script_profile(cleaned),
    }


def load_independent_cases(path=INDEPENDENT_FILE):
    """Zestaw reczny, spoza OSCAR. Format: kategoria|jezyk|tekst."""
    if not os.path.exists(path):
        return []
    cases = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or line.count("|") < 2:
                continue
            category, language, text = line.split("|", 2)
            category, language, text = category.strip(), language.strip(), text.strip()
            if category and language and text:
                cases.append({
                    "category": category,
                    "language": language,
                    "text": text,
                })
    return cases


def evaluate_independent(detector, cases, top_k=3):
    """Ocenia przypadki spoza korpusu treningowego. Mieszany tekst ma inny kontrakt."""
    rows = []
    for case in cases:
        analysis = detector.analyze(case["text"], top_k=top_k)
        script = analysis["script"]
        profile = script.get("profile") or {}
        predicted = analysis["language"]
        top = [item["language"] for item in analysis["predictions"]]
        if case["category"] == "mixed":
            correct = analysis.get("mixed", script.get("script") == "mixed" or len(profile) >= 2)
            if correct:
                predicted = "mixed"
        else:
            correct = predicted == case["language"]
        rows.append({
            "category": case["category"],
            "expected": case["language"],
            "predicted": predicted,
            "top": top,
            "script": script.get("script"),
            "correct": bool(correct),
            "rejected": predicted is None and case["category"] != "mixed",
            "text": case["text"],
        })
    return rows


def summarize_independent(rows):
    summary = {}
    for row in rows:
        bucket = summary.setdefault(row["category"], {"total": 0, "correct": 0, "rejected": 0})
        bucket["total"] += 1
        bucket["correct"] += bool(row["correct"])
        bucket["rejected"] += bool(row["rejected"])
    return summary


def write_json(report, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

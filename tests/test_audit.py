"""Kontrole wycieku, balansu klas i zestawu niezaleznego od OSCAR."""

import os

import path_setup  # noqa: F401

from audit import (
    REQUIRED_CATEGORIES,
    class_balance,
    dedupe_rows,
    jaccard,
    load_independent_cases,
    purge_test_leaks,
    script_gate_report,
    split_records,
    summarize_independent,
    top_confusions,
)
from config import RANDOM_STATE, min_text_length
from main import _print_script_checks, main
from main_train import build_training_splits, prepare_samples
from preprocess import clean_text, detect_script, script_profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEPENDENT = os.path.join(ROOT, "independent_cases.txt")


def _english(index):
    return (
        f"Hello, London! Document {index:02d} reports international news "
        "from the city today in detail."
    )


def _russian(index):
    return (
        f"Документ {index:02d} сегодня московская газета подробно сообщает "
        "новости города страны и области."
    )


def _records():
    rows = [{"text": _english(i), "language": "en"} for i in range(8)]
    rows += [{"text": _russian(i), "language": "ru"} for i in range(8)]
    rows += [
        {"text": (
            f"Hallo Berlin! Dokument {i:02d} berichtet heute ausfuhrlich "
            "ueber die Stadt und das Land."
        ), "language": "de"}
        for i in range(4)
    ]
    return rows


def test_split_happens_on_raw_text_before_cleaning():
    train, test, info = split_records(_records())
    assert info["split_before_processing"] is True
    assert info["random_state"] == RANDOM_STATE
    assert "de" in info["dropped_rare_languages"]
    combined = train + test
    assert all("," in record["text"] for record in combined if record["language"] == "en")
    assert {record["language"] for record in combined} == {"en", "ru"}
    again, _, _ = split_records(_records())
    assert [record["text"] for record in train] == [record["text"] for record in again]


def test_prepare_samples_drops_empty_invalid_and_wrong_script():
    english = _english(1)
    assert len(clean_text(english)) >= 50
    rows = [
        {"text": "   ", "language": "en"},
        {"text": "", "language": "en"},
        {"text": "12345 67890", "language": "en"},
        {"text": english, "language": "ru"},
        {"text": english, "language": "en"},
    ]
    texts, labels, _, stats = prepare_samples(rows)
    assert texts == [clean_text(english)]
    assert labels == ["en"]
    assert stats["dropped_empty"] == 2
    assert stats["dropped_invalid"] == 1
    assert stats["dropped_script"] == 1


def test_prepare_samples_flags_weak_oscar_script_share():
    chunk = "abcd абвгде"
    text = " ".join([chunk] * 8)
    assert len(clean_text(text)) >= 50
    texts, _, _, stats = prepare_samples([{"text": text, "language": "en"}])
    assert len(texts) == 1
    assert stats["suspicious_script"] == 1


def test_processing_order_and_disjoint_splits(monkeypatch):
    import main_train

    order = []
    real_split = main_train.split_records
    real_prepare = main_train.prepare_samples

    def spy_split(records):
        order.append("split")
        return real_split(records)

    def spy_prepare(records):
        order.append("prepare")
        return real_prepare(records)

    monkeypatch.setattr(main_train, "split_records", spy_split)
    monkeypatch.setattr(main_train, "prepare_samples", spy_prepare)
    train_texts, train_labels, _, test_texts, test_labels, _, report = (
        build_training_splits(_records())
    )
    assert order[0] == "split"
    assert order.count("prepare") == 2
    assert set(train_texts).isdisjoint(test_texts)
    assert "," not in "".join(train_texts + test_texts)
    assert report["vectorizer_fit_on"] == "train"
    assert report["random_state"] == RANDOM_STATE
    assert report["balance"]["per_class"]
    assert "de" not in train_labels + test_labels


def test_exact_and_near_duplicates_leave_the_test_split():
    base = "the quick brown fox jumps over the lazy dog " * 8
    near = base + " today"
    other = (
        "Dzisiaj w Warszawie pada silny deszcz i ludzie wracaja "
        "do domu po pracy z miasta."
    )
    assert jaccard(base, near) >= 0.85
    texts, labels, scripts, removed = dedupe_rows(
        ["same", "same", "other"],
        ["en", "en", "pl"],
        ["latin", "latin", "latin"],
    )
    assert removed == 1
    assert texts == ["same", "other"]
    assert labels == ["en", "pl"]
    assert scripts == ["latin", "latin"]

    kept, kept_labels, _, stats = purge_test_leaks(
        [base],
        [base, near, other],
        ["en", "en", "pl"],
        ["latin", "latin", "latin"],
    )
    assert stats == {"exact_removed": 1, "near_removed": 1}
    assert kept == [other]
    assert kept_labels == ["pl"]


def test_class_balance_and_top_confusions():
    balance = class_balance(["en"] * 9 + ["pl"] * 3)
    assert balance["min"] == 3
    assert balance["max"] == 9
    assert balance["ratio_max_min"] == 3
    assert balance["per_class"]["en"] == 9
    pairs = top_confusions([0, 0, 1, 1], [1, 1, 1, 0], ["en", "pl"])
    assert pairs[0] == (2, "en", "pl")


def test_independent_set_is_handwritten_and_covers_required_cases():
    source = open(INDEPENDENT, encoding="utf-8").read()
    assert "handwritten, not OSCAR" in source
    cases = load_independent_cases(INDEPENDENT)
    categories = {case["category"] for case in cases}
    assert set(REQUIRED_CATEGORIES) <= categories
    similar = {case["language"] for case in cases if case["category"] == "similar"}
    assert {"ru", "uk", "pl", "cs"} <= similar
    assert any(case["category"] == "word" and len(case["text"]) >= 30 for case in cases)
    assert any(case["category"] == "typo" for case in cases)
    assert any(case["language"] == "mixed" for case in cases)


def test_independent_evaluation_records_rejections_and_mixed_scripts():
    from audit import evaluate_independent

    class _Detector:
        def analyze(self, text, top_k=3):
            cleaned = clean_text(text)
            script = detect_script(cleaned) if cleaned else "unknown"
            accepted = bool(cleaned) and len(cleaned) >= min_text_length(script)
            return {
                "language": "en" if accepted else None,
                "predictions": [{"language": "en"}] if accepted else [],
                "script": {"script": script, "profile": script_profile(cleaned)},
            }

    rows = evaluate_independent(_Detector(), load_independent_cases(INDEPENDENT))
    summary = summarize_independent(rows)
    assert summary["short"]["rejected"] >= 1
    assert summary["word"]["rejected"] >= 1
    assert summary["similar"]["rejected"] == 0
    assert summary["mixed"]["correct"] == summary["mixed"]["total"]
    assert summary["typo"]["total"] >= 1


def test_script_probes_cover_latin_cyrillic_and_other_systems():
    assert _print_script_checks() is True
    assert detect_script("1234567890") == "unknown"
    assert detect_script("12345 😀😀 ###") == "unknown"
    assert "😀" not in clean_text("hello 😀 world ### today")
    profile = script_profile("hello world привет мир")
    assert {"latin", "cyrillic"} <= set(profile)
    gate = script_gate_report("人工智能的快速发展")
    assert gate["script"] == "han"
    assert gate["accepted"] is True
    assert gate["length"] < min_text_length("latin")
    assert gate["would_accept_as_latin"] is False


def test_audit_command_checks_structure_without_a_model(monkeypatch):
    monkeypatch.setattr("main._load_detector", lambda: None)
    assert main(["audit", "--file", INDEPENDENT]) == 0


def test_audit_command_rejects_an_incomplete_file(tmp_path):
    path = tmp_path / "cases.txt"
    path.write_text("short|en|It is raining in London today now\n", encoding="utf-8")
    assert main(["audit", "--file", str(path)]) == 1

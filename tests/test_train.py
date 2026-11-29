import numpy as np
import path_setup  # noqa: F401
from scipy.sparse import csr_matrix

from train import (
    _drop_rare_classes,
    _encode_fixed_split,
    _select_roc_languages,
    _stratified_subsample,
    compare_models,
    evaluate_predictions,
    extract_features,
    train_complete_model,
    train_language_model,
    transform_features,
)

MULTISCRIPT_TEXTS = [
    "machine learning algorithms analyse large amounts of data every single day",
    "algorytmy uczenia maszynowego analizuja ogromne ilosci danych kazdego dnia",
    "алгоритмы машинного обучения анализируют огромные объемы данных каждый день",
    "机器学习算法每天分析大量的数据并识别人类可能忽略的模式和趋势",
    "機械学習アルゴリズムは毎日膨大なデータを分析してパターンを特定します",
    "기계 학습 알고리즘은 매일 방대한 양의 데이터를 분석하고 패턴을 식별합니다",
    "मशीन लर्निंग एल्गोरिदम हर दिन बड़ी मात्रा में डेटा का विश्लेषण करते हैं",
    "خوارزميات التعلم الآلي تحلل كميات هائلة من البيانات كل يوم وتحدد الأنماط",
    "อัลกอริทึมการเรียนรู้ของเครื่องวิเคราะห์ข้อมูลจำนวนมากทุกวันและระบุรูปแบบ",
]
MULTISCRIPT_LABELS = ['en', 'pl', 'ru', 'zh', 'ja', 'ko', 'hi', 'ar', 'th']


# --- Ekstrakcja cech --------------------------------------------------------

def test_extract_features_returns_csr_matrix():
    X, vectorizers = extract_features(MULTISCRIPT_TEXTS, MULTISCRIPT_LABELS)
    assert isinstance(X, csr_matrix)
    assert X.shape[0] == len(MULTISCRIPT_TEXTS)
    assert X.shape[1] > 0
    assert len(vectorizers) == 2


def test_extract_features_gives_every_script_nonzero_features():
    """Kazdy tekst musi miec niepusta reprezentacje, takze w pismach CJK."""
    X, _ = extract_features(MULTISCRIPT_TEXTS, MULTISCRIPT_LABELS)
    nonzero_per_row = np.diff(X.indptr)
    assert (nonzero_per_row > 0).all()


def test_extract_features_word_vectorizer_tokenizes_cjk():
    """Bez wzorca dla pism bez spacji chinskie zdanie bylo jednym tokenem."""
    _, (_, word_vectorizer) = extract_features(MULTISCRIPT_TEXTS, MULTISCRIPT_LABELS)
    vocabulary = word_vectorizer.vocabulary_
    assert any(len(token) == 1 and '\u4e00' <= token <= '\u9fff' for token in vocabulary)


def test_extract_features_keeps_devanagari_words_whole():
    """Matry nie moga pociac slowa hinduskiego na fragmenty n-gramow."""
    text = "मशीन लर्निंग एल्गोरिदम बड़ी मात्रा में डेटा का विश्लेषण करते हैं"
    _, (_, word_vectorizer) = extract_features([text], ['hi'])
    vocabulary = word_vectorizer.vocabulary_
    assert 'मशीन' in vocabulary
    assert 'विश्लेषण' in vocabulary
    assert 'डेटा' in vocabulary


def test_extract_features_separates_scripts():
    """Teksty w roznych pismach nie moga dzielic cech znakowych."""
    X, _ = extract_features(MULTISCRIPT_TEXTS, MULTISCRIPT_LABELS)
    chinese = X[3].toarray()[0]
    thai = X[8].toarray()[0]
    assert float(np.dot(chinese, thai)) == 0.0


def test_transform_features_does_not_learn_test_tokens():
    """Slownik n-gramow powstaje wylacznie na train i nie rosnie przy tescie."""
    train = ["hello world from london and paris"]
    test = ["qwertyuiopasdf uniqueblob zzzyyy"]
    _, vectorizers = extract_features(train, ["en"])
    before = [set(vectorizer.vocabulary_) for vectorizer in vectorizers]
    transform_features(vectorizers, test)
    after = [set(vectorizer.vocabulary_) for vectorizer in vectorizers]
    assert after == before
    assert "uniqueblob" not in vectorizers[1].vocabulary_
    assert "qwer" not in vectorizers[0].vocabulary_


def test_top3_counts_true_class_when_argmax_is_wrong():
    y_true = np.array([0, 1, 2, 3])
    proba = np.zeros((4, 4))
    for index in range(4):
        proba[index, index] = 0.3
        proba[index, (index + 1) % 4] = 0.6
        proba[index, (index + 2) % 4] = 0.1
    y_pred = np.argmax(proba, axis=1)
    metrics = evaluate_predictions(y_true, y_pred, proba, n_classes=4)
    assert metrics["accuracy"] == 0.0
    assert metrics["top3_accuracy"] == 1.0


def test_encode_fixed_split_drops_labels_missing_from_train():
    _, _, y_test, mask = _encode_fixed_split(["en", "pl"], ["en", "de", "pl"])
    assert list(mask) == [True, False, True]
    assert list(y_test) == [0, 1] or set(y_test) <= {0, 1}
    assert len(y_test) == 2


def _redirect_training_output(monkeypatch, tmp_path):
    reports = tmp_path / "reports"
    candidates = tmp_path / "candidates"
    reports.mkdir()
    candidates.mkdir()
    stored = {}

    def dump(obj, path, compress=None):
        stored[path] = obj

    def load(path):
        return stored[path]

    monkeypatch.setattr("train.REPORTS_DIR", str(reports))
    monkeypatch.setattr("train.CANDIDATES_DIR", str(candidates))
    monkeypatch.setattr("train._plot_model_comparison", lambda *args, **kwargs: None)
    monkeypatch.setattr("train.joblib.dump", dump)
    monkeypatch.setattr("train.joblib.load", load)


def test_compare_models_fits_every_algorithm_on_the_same_matrix(tmp_path, monkeypatch):
    seen = []

    def wrapped(name, **kwargs):
        from models import build_model
        model = build_model(name, **kwargs)
        original = model.fit

        def fit(X, y, *args, **kw):
            seen.append(id(X))
            return original(X, y, *args, **kw)

        model.fit = fit
        return model

    _redirect_training_output(monkeypatch, tmp_path)
    monkeypatch.setattr("train.build_model", wrapped)

    matrix = csr_matrix(np.random.default_rng(0).random((40, 8)))
    X_train, X_test = matrix[:32], matrix[32:]
    y_train = ["en"] * 16 + ["pl"] * 16
    y_test = ["en"] * 4 + ["pl"] * 4
    compare_models(
        X_train, y_train, X_test, y_test,
        model_names=["naive_bayes", "complement_nb"],
    )
    assert seen == [id(X_train), id(X_train)]


def test_train_language_model_saves_confusion_matrix_and_errors(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    models = tmp_path / "models"
    candidates = models / "candidates"
    output = tmp_path / "out"
    for path in (reports, models, candidates, output):
        path.mkdir(parents=True)
    plotted = []

    def remember_matrix(*args, **kwargs):
        plotted.append(args[4])

    monkeypatch.setattr("train.REPORTS_DIR", str(reports))
    monkeypatch.setattr("train.MODELS_DIR", str(models))
    monkeypatch.setattr("train.CANDIDATES_DIR", str(candidates))
    monkeypatch.setattr("train.OUTPUT_DIR", str(output))
    monkeypatch.setattr("train._plot_model_comparison", lambda *args, **kwargs: None)
    monkeypatch.setattr("train._plot_confusion_matrix", remember_matrix)
    monkeypatch.setattr("train._plot_per_language_f1", lambda *args, **kwargs: None)
    monkeypatch.setattr("train._plot_roc_curves", lambda *args, **kwargs: None)

    matrix = csr_matrix(np.random.default_rng(2).random((24, 6)))
    train_language_model(
        matrix[:20], ["en"] * 10 + ["pl"] * 10,
        matrix[20:], ["en"] * 2 + ["pl"] * 2,
        model_names=["naive_bayes"],
        leakage_report={"exact_removed": 0, "near_removed": 0},
    )
    assert plotted == [str(output / "confusion_matrix_language.png")]
    summary = (reports / "top_confusions.txt").read_text(encoding="utf-8")
    assert "NAJCZESTSZE POMYLKI" in summary
    report = (reports / "classification_report_naive_bayes.txt").read_text(encoding="utf-8")
    assert "NAJCZESTSZE POMYLKI" in report
    import joblib
    metadata = joblib.load(models / "model_metadata.pkl")
    assert metadata["vectorizer_fit_on"] == "train"
    assert metadata["svm_calibration"] == "softmax_fixed_temperature"
    assert metadata["random_state"] == 42
    assert metadata["leakage"]["exact_removed"] == 0
    assert "top_confusions" in metadata


def test_complete_training_fits_tfidf_only_on_train(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    models = tmp_path / "models"
    candidates = models / "candidates"
    output = tmp_path / "out"
    for path in (reports, models, candidates, output):
        path.mkdir(parents=True)
    monkeypatch.setattr("train.REPORTS_DIR", str(reports))
    monkeypatch.setattr("train.MODELS_DIR", str(models))
    monkeypatch.setattr("train.CANDIDATES_DIR", str(candidates))
    monkeypatch.setattr("train.OUTPUT_DIR", str(output))
    for name in (
        "_plot_model_comparison",
        "_plot_confusion_matrix",
        "_plot_per_language_f1",
        "_plot_roc_curves",
    ):
        monkeypatch.setattr("train." + name, lambda *args, **kwargs: None)

    train_texts = [f"english news document number {i} from london" for i in range(6)]
    train_texts += [f"русские новости номер {i} из москвы сегодня" for i in range(6)]
    test_texts = [
        "english news document number 9 from london uniqueblob",
        "русские новости номер 9 из москвы сегодня",
    ]
    train_labels = ["en"] * 6 + ["ru"] * 6
    test_labels = ["en", "ru"]
    train_scripts = ["latin"] * 6 + ["cyrillic"] * 6
    test_scripts = ["latin", "cyrillic"]
    train_complete_model(
        train_texts, train_labels, train_scripts,
        test_texts, test_labels, test_scripts,
        model_names=["naive_bayes"],
        run_eda=False,
    )
    import joblib
    _, word_vectorizer = joblib.load(models / "vectorizers.pkl")
    assert "uniqueblob" not in word_vectorizer.vocabulary_


def test_compare_models_ignores_test_labels_absent_from_train(tmp_path, monkeypatch):
    _redirect_training_output(monkeypatch, tmp_path)
    matrix = csr_matrix(np.random.default_rng(1).random((23, 6)))
    result = compare_models(
        matrix[:20], ["en"] * 10 + ["pl"] * 10,
        matrix[20:], ["en", "de", "pl"],
        model_names=["naive_bayes"],
    )
    assert result["n_test"] == 2


# --- Podprobkowanie --------------------------------------------------------

def test_stratified_subsample_returns_all_when_under_limit():
    result = _stratified_subsample(MULTISCRIPT_TEXTS, MULTISCRIPT_LABELS, 100)
    assert len(result) == len(MULTISCRIPT_TEXTS)


def test_stratified_subsample_limits_size():
    texts = [f"tekst numer {i}" for i in range(200)]
    labels = ['a'] * 100 + ['b'] * 100
    result = _stratified_subsample(texts, labels, 40)
    assert len(result) <= 40


# --- Miary jakosci ---------------------------------------------------------

def test_evaluate_predictions_contains_all_required_metrics():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y_pred]

    metrics = evaluate_predictions(y_true, y_pred, proba, n_classes=3)

    for key in ('accuracy', 'balanced_accuracy', 'precision_weighted', 'recall_weighted',
                'f1_weighted', 'precision_macro', 'recall_macro', 'f1_macro',
                'top3_accuracy'):
        assert key in metrics
    assert metrics['accuracy'] == 1.0
    assert metrics['f1_weighted'] == 1.0


def test_evaluate_predictions_penalises_errors():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])
    metrics = evaluate_predictions(y_true, y_pred)
    assert metrics['accuracy'] == 0.5
    assert metrics['f1_macro'] < 1.0


def test_evaluate_predictions_macro_flags_weak_rare_class():
    """Miara makro musi silniej karac blad na klasie rzadkiej niz miara wazona."""
    y_true = np.array([0] * 18 + [1, 1])
    y_pred = np.array([0] * 18 + [0, 0])
    metrics = evaluate_predictions(y_true, y_pred)
    assert metrics['f1_macro'] < metrics['f1_weighted']


# --- Filtrowanie klas rzadkich ---------------------------------------------

def test_drop_rare_classes_removes_underpopulated_labels():
    X = csr_matrix(np.arange(20).reshape(10, 2).astype(float))
    y = ['a'] * 6 + ['b'] * 3 + ['c']

    X_filtered, y_filtered, dropped = _drop_rare_classes(X, y, min_count=5)

    assert dropped == ['b', 'c']
    assert set(y_filtered) == {'a'}
    assert X_filtered.shape[0] == 6


def test_drop_rare_classes_keeps_everything_when_balanced():
    X = csr_matrix(np.ones((10, 2)))
    y = ['a'] * 5 + ['b'] * 5
    _, y_filtered, dropped = _drop_rare_classes(X, y, min_count=5)
    assert dropped == []
    assert len(y_filtered) == 10


# --- Wybor jezykow na krzywe ROC -------------------------------------------

def test_select_roc_languages_prefers_script_diversity():
    classes = ['en', 'de', 'nl', 'sv', 'zh', 'ja', 'ko', 'th', 'ar', 'hi']
    selected = _select_roc_languages(classes, limit=6)
    assert len(selected) == 6
    assert 'en' in selected
    assert 'zh' in selected
    assert 'ja' in selected


def test_select_roc_languages_respects_limit_and_membership():
    classes = ['pl', 'cs', 'sk']
    selected = _select_roc_languages(classes, limit=10)
    assert set(selected) <= set(classes)
    assert len(selected) == 3

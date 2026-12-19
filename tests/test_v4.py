import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from scipy.special import softmax

from calibration import fit_temperature, scale
from predict import LanguageDetector, ModelsNotFoundError
from runs import Run, candidates, list_runs, resolve_run
from segments import tokenize


@pytest.mark.parametrize('text,expected', [
    ('Привет', 'ru'), ('HELLO!', 'en'), ('Guten Morgen', 'de'), ('你好', 'zh'),
    ('안녕하세요', 'ko'), ('Привет мир', 'ru'), ('добрый день', 'ru')
])
def test_short(minimal_models, text, expected):
    code, score, _ = minimal_models.predict(text)
    assert code == expected
    assert 0 < score <= 1


@pytest.mark.parametrize('text', ['', 'OK?@example.net', 'https://example.pl', '100%', '!!🙂', 'а'])
def test_empty_or_insufficient(minimal_models, text):
    result = minimal_models.analyze(text)
    assert result['language'] is None
    assert not result['segments']
    assert not result['mixed']


def test_ambiguous(minimal_models):
    assert minimal_models.analyze('ok')['uncertain']


def test_mixed_offsets_and_repeated_languages(minimal_models):
    text = '👋 Hello! Привет мир. Thank you.'
    a = minimal_models.analyze(text)
    assert a['mixed']
    assert [s['language'] for s in a['segments']] == ['en', 'ru', 'en']
    assert all(text[s['start']:s['end']] == s['text'] for s in a['segments'])
    assert len(a['shares']) == 2
    assert sum(s['share'] for s in a['shares']) == pytest.approx(1)


def test_two_languages_same_alphabet(minimal_models):
    result = minimal_models.analyze('Hello world! Guten Morgen!')
    assert [s['language'] for s in result['segments']] == ['en', 'de']


def test_original_offsets_ignore_links():
    text = '😀 HelloПривет http://example.de abc@example.pl dzień'
    words = list(tokenize(text))
    assert [w.value for w in words] == ['hello', 'привет', 'dzień']
    assert text[words[-1].start:words[-1].end] == 'dzień'


def test_unknown_candidate_cannot_be_loaded(minimal_models):
    with pytest.raises(ModelsNotFoundError):
        LanguageDetector(minimal_models.models_dir, '../other')


def test_registry_uses_files_not_historical_scores(minimal_models):
    base = Path(minimal_models.models_dir)
    assert candidates(base, 'naive_bayes') == ['naive_bayes']
    (base / 'candidates').mkdir()
    from sklearn.naive_bayes import ComplementNB
    x = minimal_models._vectorize(['hello'] * len(minimal_models.languages))
    model = ComplementNB().fit(x, np.arange(len(minimal_models.languages)))
    joblib.dump(model, base / 'candidates/complement_nb.pkl')
    selected = LanguageDetector(base, 'complement_nb')
    assert isinstance(selected.model, ComplementNB)
    assert 'Complement' in selected.algorithm
    assert selected.model_name == 'complement_nb'


def test_partial_run_does_not_replace_active(tmp_path):
    a = Run.create(base=tmp_path)
    for artifact in ('language_model', 'language_encoder', 'vectorizers', 'model_metadata'):
        (a.models / f'{artifact}.pkl').touch()
    a.finish('example', {'best_algorithm': 'mlp'})
    b = Run.create(base=tmp_path)
    with pytest.raises(FileNotFoundError):
        b.finish('incomplete', {})
    assert resolve_run(base=tmp_path) == a
    assert list_runs(tmp_path) == [a]
    assert json.loads(a.manifest.read_text())['best_algorithm'] == 'mlp'
    assert (b.reports / 'validation').is_dir()
    with pytest.raises(ValueError):
        resolve_run('../unknown', tmp_path)


def test_scaling_preserves_ranking_and_improves_validation_loss():
    raw = softmax(np.tile([[0.7, 0.3], [0.3, 0.7]], (40, 1)), axis=1)
    y = np.tile([0, 1], 40)
    y[::10] = 1
    temp = fit_temperature(raw, y)
    adjusted = scale(raw, temp)
    assert np.array_equal(adjusted.argmax(axis=1), raw.argmax(axis=1))
    assert np.log(adjusted[np.arange(len(y)), y]).mean() > np.log(raw[np.arange(len(y)), y]).mean()
    assert fit_temperature(raw[:10], y[:10]) == 1

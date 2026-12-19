"""Interfejs predykcji: rozpoznawanie jezyka oraz pisma pojedynczego tekstu."""

import os
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from calibration import scale
from config import (
    LANGUAGE_INFO,
    MODELS_DIR,
    language_family,
    language_name,
    language_script,
    min_text_length,
    script_name,
)
from preprocess import clean_text, detect_script, script_profile
from runs import BASE_DIR, candidates
from segments import HINTS, Evidence, covered_languages, lookup, summarize, tokenize

TEST_FILE = str(BASE_DIR / 'test_languages.txt')


class ModelsNotFoundError(RuntimeError):
    """Podnoszony, gdy w katalogu modeli brakuje wytrenowanych artefaktow."""


def read_test_cases(path=TEST_FILE):
    """Czyta zbior ewaluacyjny w formacie 'kod_jezyka|tekst'."""
    if not os.path.exists(path):
        return []

    cases = []
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith('#') or '|' not in line:
                continue
            code, text = line.split('|', 1)
            code, text = code.strip(), text.strip()
            if code and text:
                cases.append((code, text))
    return cases


class LanguageDetector:
    def __init__(self, models_dir=None, model_name=None, enhanced=True):
        base = Path(models_dir or MODELS_DIR)
        self.models_dir = str(base)
        self.metadata = self._load_optional('model_metadata.pkl') or {}
        winner = self.metadata.get('algorithm', 'best')
        self.model_name = model_name or winner
        self.available = candidates(base, winner)
        if self.model_name not in self.available:
            raise ModelsNotFoundError(f'Brak modelu {model_name}. Dostępne: {", ".join(self.available)}')
        path = (base / 'language_model.pkl' if self.model_name == winner
                else base / 'candidates' / f'{self.model_name}.pkl')
        if not all(p.is_file() for p in (path, base / 'language_encoder.pkl', base / 'vectorizers.pkl')):
            raise ModelsNotFoundError(f"Brak modeli w {base}. Uruchom python main.py train")
        self.model = joblib.load(path)
        self.encoder = joblib.load(base / 'language_encoder.pkl')
        self.char_vec, self.word_vec = joblib.load(base / 'vectorizers.pkl')
        dims = len(self.char_vec.vocabulary_) + len(self.word_vec.vocabulary_)
        if (getattr(self.model, 'n_features_in_', dims) != dims or
                not np.array_equal(self.model.classes_, np.arange(len(self.languages)))):
            raise ModelsNotFoundError('Model nie jest zgodny z wektoryzatorami lub kodami języków.')
        self.language_info = self._load_optional('language_info.pkl') or LANGUAGE_INFO
        self.script_model = self._load_optional('script_model.pkl')
        self.script_encoder = self._load_optional('script_encoder.pkl')
        self.row = next((r for r in self.metadata.get('comparison', [])
                         if r['model'] == self.model_name), {})
        self.temperature = self.row.get('temperature', 1.0)
        self.evidence = Evidence(self.languages, [self._info(c)['script'] for c in self.languages],
                                 enabled=enhanced)

    def _load_optional(self, filename):
        path = os.path.join(self.models_dir, filename)
        return joblib.load(path) if os.path.exists(path) else None

    @property
    def algorithm(self):
        """Nazwa algorytmu wybranego w porownaniu modeli."""
        from models import MODEL_REGISTRY
        if self.model_name in MODEL_REGISTRY:
            return MODEL_REGISTRY[self.model_name].label
        return self.row.get('label', self.metadata.get('label', type(self.model).__name__))

    @property
    def languages(self):
        return self.encoder.classes_.tolist()

    def _vectorize(self, batch):
        return csr_matrix(hstack([
            self.char_vec.transform(batch),
            self.word_vec.transform(batch),
        ]))

    def _info(self, code):
        info = self.language_info.get(code, {})
        return {
            'language': code,
            'name': info.get('name', language_name(code)),
            'family': info.get('family', language_family(code)),
            'script': info.get('script') or info.get('alphabet') or language_script(code),
        }

    def _batch(self, items):
        unique = list(dict.fromkeys(items))
        result = {}
        for start in range(0, len(unique), 512):
            batch = unique[start:start + 512]
            probs = self.model.predict_proba(self._vectorize(batch))
            result.update(zip(batch, scale(probs, self.temperature)))
        return result

    def predict(self, text, top_k=5, min_confidence=0.02):
        """One whole-text prediction. Use analyze() to also get code switches."""
        cleaned = clean_text(text)
        if not cleaned or top_k < 1:
            return None, 0.0, []
        words = list(tokenize(text))
        if not words or sum(ch.isalpha() for w in words for ch in w.value) < min_text_length(words[0].script):
            return None, 0.0, []
        raw = self._batch([cleaned])[cleaned]
        probs = self.evidence.score(raw, words)
        if not probs.any():
            return None, 0.0, []
        results = []
        for rank, idx in enumerate(np.argsort(probs)[::-1][:top_k]):
            if rank and probs[idx] <= min_confidence:
                continue
            entry = self._info(str(self.encoder.classes_[idx]))
            entry.update(confidence=float(probs[idx]), alphabet=entry['script'])
            results.append(entry)
        return results[0]['language'], results[0]['confidence'], results

    def _segments(self, text, language, confidence):
        words = list(tokenize(text))
        if not language or not words:
            return []
        def part(group, code, score):
            a, b = group[0].start, group[-1].end
            return dict(start=a, end=b, text=text[a:b], language=code, confidence=score,
                        letters=sum(c.isalpha() for w in group for c in text[w.start:w.end]))

        whole = [part(words, language, confidence)]
        if len(words) == 1:
            return whole
        if language == 'ja' and {w.script for w in words} <= {'han', 'japanese'}:
            # Treat attached kanji as Japanese unless an explicit separator
            # marks a potential Chinese sentence.
            if not any(w.script == 'han' and len(w.value) > 4 for w in words):
                return whole
        base = self._batch(w.value for w in words)
        spans = self.evidence.boundaries(text, words, base)
        if len(spans) == 1:
            return whole
        groups = [words[a:b] for a, b in spans]
        phrases = [' '.join(w.value for w in g) for g in groups]
        base.update(self._batch(t for t in phrases if t not in base))
        parts = []
        for group, phrase in zip(groups, phrases):
            probs = self.evidence.score(base[phrase], group)
            if not probs.any():
                parts.append(part(group, 'unknown', 0.0))
                continue
            idx = probs.argmax()
            code = str(self.encoder.classes_[idx])
            score = float(probs[idx])
            # A common loanword is not enough to split a long document. Check
            # that the proposed switch is supported by its local classifier or
            # by multiple lexical hits, especially outside dictionary coverage.
            if len(text) > 65 and code != language and group[0].script == self._info(language)['script']:
                hits = sum(any(c == code for c, _ in lookup(w.value)) for w in group)
                strong = (base[phrase].argmax() == idx and
                          base[phrase][idx] > 2 * base[phrase][self.evidence.ids[language]])
                supported = self.evidence.enabled and (
                    any(HINTS.get(w.value) == code for w in group) or
                    (hits >= 3 and hits >= 0.75 * len(group) and score > 0.85))
                if language not in covered_languages() and not any(w.value in HINTS for w in group):
                    supported = supported and strong
                if not supported and (len(group) < 3 or not strong):
                    code, score = language, confidence
            if parts and parts[-1]['language'] == code:
                last = parts[-1]
                extra = part(group, code, score)
                total = last['letters'] + extra['letters']
                last['confidence'] = (last['confidence'] * last['letters'] +
                                      extra['confidence'] * extra['letters']) / total
                last.update(letters=total, end=extra['end'], text=text[last['start']:extra['end']])
            else:
                parts.append(part(group, code, score))
        return parts if len(parts) > 1 else whole

    def predict_script(self, text):
        """Rozpoznaje pismo tekstu: modelem ML, z heurystyka Unicode jako rezerwa."""
        cleaned = clean_text(text)
        profile = script_profile(cleaned)
        if not profile:
            # Brak liter w tekscie (same cyfry lub interpunkcja) - nie ma czego
            # klasyfikowac, a model dostalby wektor bez cech pisma.
            return {'script': 'unknown', 'name': script_name('unknown'),
                    'confidence': 0.0, 'source': 'heurystyka Unicode', 'profile': {}}

        if self.script_model is not None and self.script_encoder is not None:
            probs = self.script_model.predict_proba(self._vectorize([cleaned]))[0]
            idx = int(np.argmax(probs))
            code = str(self.script_encoder.inverse_transform([idx])[0])
            if len(profile) == 1 and code not in profile:
                return {'script': next(iter(profile)), 'name': script_name(next(iter(profile))),
                        'confidence': 1.0, 'source': 'heurystyka Unicode', 'profile': profile}
            return {
                'script': code,
                'name': script_name(code),
                'confidence': float(probs[idx]),
                'source': 'model ML',
                'profile': profile,
            }

        heuristic = detect_script(cleaned)
        return {
            'script': heuristic,
            'name': script_name(heuristic),
            'confidence': profile.get(heuristic, 0.0),
            'source': 'heurystyka Unicode',
            'profile': profile,
        }

    def analyze(self, text, top_k=5):
        """Pelna analiza tekstu - jezyk, pismo i rozklad prawdopodobienstwa."""
        language, confidence, predictions = self.predict(text, top_k=top_k)
        parts = self._segments(text, language, confidence)
        shares = summarize(parts)
        return {
            'segments': parts, 'shares': shares, 'mixed': len(shares) > 1,
            'uncertain': not language or confidence < 0.55 or
                         (sum(c.isalpha() for c in text) <= 2 and text.isascii()),
            'only_script_candidate': bool(language and self.evidence.enabled and
                                          self.evidence.mask(detect_script(clean_text(text))).sum() == 1),
            'mode': 'hybrid' if self.evidence.enabled else 'model',
            'model_name': self.model_name,
            'text_length': len(text),
            'language': language,
            'confidence': confidence,
            'predictions': predictions,
            'script': self.predict_script(text),
            'algorithm': self.algorithm,
        }


def format_score(value):
    return '>99,9%' if value > 0.999 else f'{value:.1%}'.replace('.', ',')


def _print_analysis(analysis):
    if not analysis['language']:
        print("  Nie rozpoznano jezyka (tekst zbyt krotki lub bez liter).")
        return

    if analysis['mixed']:
        print('  Tekst wielojęzyczny. Udział liter w tekście:')
        for row in analysis['shares']:
            print(f"    {row['language'].upper():<5} {row['share']:.1%}")
        for part in analysis['segments']:
            print(f"  [{part['language'].upper()} {format_score(part['confidence'])}] {part['text']}")
        return
    if analysis['only_script_candidate']:
        print('  Wybrany zestaw zawiera tylko jeden język z tym pismem.')
    if analysis['uncertain']:
        print('  Niejednoznaczny wynik. Podaj więcej kontekstu.')
    script = analysis['script']
    top = analysis['predictions'][0]
    print(f"\n  JEZYK:    {analysis['language'].upper()} ({top['name']})")
    print(f"  WYNIK:    {format_score(analysis['confidence'])}")
    print(f"  RODZINA:  {top['family']}")
    print(f"  PISMO:    {script['name']} ({script['script']}) "
          f"- {script['confidence']:.1%}, zrodlo: {script['source']}")
    print("\n  Top przewidywania:")
    for i, item in enumerate(analysis['predictions'], 1):
        bar = '#' * int(item['confidence'] * 30)
        print(f"    {i}. {item['language']:<5} {item['name'][:22]:<23} "
              f"{format_score(item['confidence']):>6} {bar}")


def main(detector=None):
    print("=" * 60)
    print("DETEKTOR JEZYKA - TRYB INTERAKTYWNY")
    print("=" * 60)

    try:
        detector = detector or LanguageDetector()
    except ModelsNotFoundError as exc:
        print(f"\n{exc}")
        return

    print(f"Algorytm:      {detector.algorithm}")
    print(f"Liczba jezykow: {len(detector.languages)}")
    print("Wpisz 'exit', aby zakonczyc.\n")

    while True:
        text = input("\n>> Tekst: ").strip()
        if text.lower() in ('exit', 'quit'):
            break
        if not text:
            continue
        _print_analysis(detector.analyze(text))


if __name__ == "__main__":
    main()

"""Word evidence and a language sequence decoder. All offsets refer to original text."""
import math
import re
import sqlite3
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import softmax

from preprocess import _SCRIPT_PATTERNS, normalize_text
from runs import BASE_DIR

_LINK = re.compile(r'https?://\S+|www\.\S+|\S+@\S+', re.I)
_DB = BASE_DIR / 'resources/words.db'
_local = threading.local()

# A greeting can occur in many foreign corpora as a loanword ("hello" in particular).
# Include its conventional language as an extra hint, never a fixed prediction.
_GREETINGS = {
    'en': 'hello hi hey goodbye thanks welcome',
    'pl': 'cześć czesc witaj witam siema hejka dziękuję dziekuje dzięki dzieki',
    'ru': 'привет здравствуйте здравствуй спасибо пока пожалуйста',
    'uk': 'привіт дякую вітаю', 'de': 'hallo danke tschüss',
    'es': 'hola gracias adiós', 'fr': 'bonjour merci bonsoir',
    'it': 'ciao grazie buongiorno', 'pt': 'obrigado obrigada olá',
    'zh': '你好 谢谢', 'ja': 'こんにちは ありがとう', 'ko': '안녕하세요',
}
HINTS = {form: lang for lang, words in _GREETINGS.items() for form in words.split()}


@dataclass(frozen=True)
class Word:
    start: int
    end: int
    value: str
    script: str


@lru_cache(maxsize=8192)
def char_script(ch):
    return next((name for name, regex in _SCRIPT_PATTERNS.items()
                 if regex.match(normalize_text(ch))), '')


def _raw_words(text):
    """Split at punctuation and script boundaries without splitting kanji from kana."""
    masked = _LINK.sub(lambda m: ' ' * len(m[0]), text)
    start, group = 0, ''
    for i, char in enumerate(masked + ' '):
        if group and (unicodedata.category(char).startswith('M') or char in '\u200c\u200d'):
            continue
        script = char_script(char) if char.isalpha() else ''
        if group in ('han', 'kana') and script in ('han', 'kana'):
            if script == 'kana':
                group = 'kana'
            continue
        if group and script != group:
            yield Word(start, i, normalize_text(text[start:i]).lower(),
                       'japanese' if group == 'kana' else group)
        if script != group:
            start, group = i, script


def tokenize(text):
    """Treat isolated foreign letters embedded in a word as part of that word."""
    tokens = list(_raw_words(text))
    current = None
    for i, word in enumerate(tokens):
        if word.script == 'latin' and (len(word.value) == 1 or not any(c.isascii() for c in word.value)):
            left = current and current.script == 'cyrillic' and current.end == word.start
            right = (i + 1 < len(tokens) and tokens[i+1].script == 'cyrillic'
                     and tokens[i+1].start == word.end)
            if (left or right) and len(word.value) <= 3:
                word = Word(word.start, word.end, word.value, 'cyrillic')
        if current and current.end == word.start and current.script == word.script:
            current = Word(current.start, word.end, current.value + word.value, word.script)
        else:
            if current:
                yield current
            current = word
    if current:
        yield current


@lru_cache(maxsize=32000)
def lookup(word):
    if not _DB.is_file() or len(word) > 35:
        return ()
    if not hasattr(_local, 'db'):
        _local.db = sqlite3.connect(_DB.as_uri() + '?mode=ro&immutable=1', uri=True)
    return tuple(_local.db.execute('SELECT lang,cost FROM freq WHERE word=?', (word,)))


@lru_cache(maxsize=1)
def covered_languages():
    if not _DB.is_file():
        return frozenset()
    from contextlib import closing
    with closing(sqlite3.connect(_DB.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        return frozenset(code for code, in db.execute('SELECT DISTINCT lang FROM freq'))


class Evidence:
    def __init__(self, languages, scripts, enabled=True):
        self.ids = {code: i for i, code in enumerate(languages)}
        self.codes = languages
        self.scripts = np.array(scripts)
        self.enabled = enabled

    def lexical(self, word):
        values = np.zeros(len(self.ids))
        if not self.enabled:
            return values
        # cost = -100 log10(frequency). Smooth unseen forms and reduce the
        # contribution of shared short function words. Non-covered languages
        # keep their classifier scores and can still win on unknown forms.
        entries = lookup(word)
        floor = min(685, min((cost for _, cost in entries), default=685) + 325)
        for code, cost in entries:
            if code in self.ids:
                values[self.ids[code]] = max(0, (floor - cost) * math.log(10) / 100)
        if len(word) < 3:
            values *= 0.32 if word.isascii() or len(word) == 1 else 0.65
        hint = HINTS.get(word)
        if hint in self.ids:
            values[self.ids[hint]] += 4.5 if len(word) > 2 else 3.0
        return values

    def mask(self, script):
        known = self.scripts == script
        if script == 'han':
            known |= self.scripts == 'japanese'
        return known

    def score(self, probs, words):
        """Posterior-like score for a short phrase. Long documents keep the base model."""
        if not words or not self.enabled:
            return probs
        length = sum(len(w.value) for w in words)
        scripts = {w.script for w in words}
        if len(scripts) != 1:
            return probs
        mask = self.mask(words[0].script)
        if not mask.any():
            return np.zeros_like(probs)
        if length > 60:
            return probs
        scores = np.log(np.maximum(probs, 1e-12))
        lex = np.zeros_like(scores)
        hits = 0
        counts = np.zeros_like(lex)
        types = set(w.value for w in words)
        for word in sorted(types):
            values = self.lexical(word)
            if np.any(values[mask]):
                lex += values
                hits += 1
                counts += values > 0
        if hits:
            top = np.argmax(np.where(mask, probs, -1))
            proposed = np.argmax(np.where(mask, lex, -1))
            # The lexicon covers fewer languages than OSCAR. When a base
            # prediction is outside its coverage, a shared word alone is not
            # evidence against it. Demand broad support across the phrase.
            if (self.codes[top] not in covered_languages() and len(types) > 1
                    and (counts[proposed] / len(types) < 0.75 or
                         (probs[top] > 4 * probs[proposed] and counts[proposed] < len(types)))
                    and not any(w in HINTS for w in types)):
                return softmax(np.where(mask, scores, -np.inf))
            # One uncertain zero from a tree ensemble must not veto an attested word.
            scores = np.maximum(scores, scores[mask].max() - 3.5)
            scores += lex / math.sqrt(hits)
        return softmax(np.where(mask, scores, -np.inf))

    def boundaries(self, text, words, base_scores):
        """Viterbi with a constant switch cost, O(words × languages) time."""
        if not words:
            return []
        idx = np.arange(len(self.ids))
        history = []
        previous = np.zeros(len(idx))
        for i, w in enumerate(words):
            mask = self.mask(w.script)
            raw = np.log(np.maximum(base_scores[w.value], 1e-12))
            evidence = self.lexical(w.value)
            # Cap isolated word votes so context wins over a name or an abbreviation.
            emission = evidence + np.clip(raw - raw.max(), -2.0, 0)
            if mask.any():
                emission[~mask] = -np.inf
            prior = words[i - 1]
            gap = text[prior.end:w.start] if i else ''
            penalty = 5.2
            if re.search(r'[.!?。！？\n;|]', gap):
                penalty = 1.8
            elif re.search(r'[,/:—–]', gap):
                penalty = 3.6
            if i and w.script != prior.script:
                penalty = 0
            if w.value in HINTS:
                penalty = min(penalty, 2.3)
            best = previous.argmax()
            switch = previous[best] - penalty
            history.append(np.where(previous >= switch, idx, best))
            previous = np.maximum(previous, switch) + emission
        state = previous.argmax()
        path = []
        for back in reversed(history):
            path.append(state)
            state = back[state]
        path.reverse()
        starts = [0]
        for i in range(1, len(words)):
            if path[i] != path[i-1] or words[i].script != words[i-1].script:
                starts.append(i)
        return list(zip(starts, starts[1:] + [len(words)]))


def summarize(parts):
    counts = Counter()
    for part in parts:
        counts[part['language']] += part['letters']
    return [{'language': code, 'letters': count, 'share': count / sum(counts.values())}
            for code, count in counts.most_common()]

"""Deterministic text analysis pipeline for indexing and querying."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_VOWELS = frozenset("aeiou")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "she",
        "that",
        "the",
        "their",
        "they",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def _has_vowel(text: str) -> bool:
    return any(ch in _VOWELS for ch in text)


@lru_cache(maxsize=50_000)
def stem_token(word: str) -> str:
    """Apply lightweight, deterministic English suffix stemming."""
    if len(word) <= 3 or word.isdigit():
        return word

    # Step 1: Plurals
    if word.endswith(("sses", "ches", "shes", "xes", "zes")) and len(word) > 4:
        word = word[:-2]
    elif word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]

    # Step 2: Past tense and gerunds (-ied, -ing, -ed)
    if word.endswith("ied") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("ing") and len(word) > 5 and _has_vowel(word[:-3]):
        stem = word[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        word = stem
    elif (
        word.endswith("ed") and not word.endswith("eed") and len(word) > 4 and _has_vowel(word[:-2])
    ):
        stem = word[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        word = stem

    # Step 3: Silent trailing 'e'
    if word.endswith("e") and len(word) > 4 and not word.endswith(("ee", "ie", "ye")):
        word = word[:-1]

    return word


class TextAnalyzer:
    """Normalizes, tokenizes, filters, and stems text identically at index and query time."""

    def __init__(
        self,
        *,
        stopwords: frozenset[str] | None = None,
        remove_stopwords: bool = True,
        use_stemming: bool = True,
        min_token_length: int = 2,
    ) -> None:
        self.stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.min_token_length = min_token_length

    @staticmethod
    def _normalize(text: str) -> str:
        """Fold Unicode diacritics to ASCII and lowercase."""
        decomposed = unicodedata.normalize("NFKD", text)
        stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        return stripped.lower()

    def tokenize(self, text: str) -> list[str]:
        """Return normalized, unstemmed tokens (for autocomplete and snippets)."""
        if not text:
            return []
        normalized = self._normalize(text)
        return [
            tok for tok in _TOKEN_PATTERN.findall(normalized) if len(tok) >= self.min_token_length
        ]

    def analyze(self, text: str) -> list[str]:
        """Return index-ready tokens after stopword removal and stemming."""
        tokens = self.tokenize(text)
        if self.remove_stopwords:
            tokens = [tok for tok in tokens if tok not in self.stopwords]
        if self.use_stemming:
            tokens = [stem_token(tok) for tok in tokens]
        return tokens

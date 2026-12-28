import pytest

from search_engine.analyzer import TextAnalyzer, stem_token


def test_empty_and_punctuation_only() -> None:
    analyzer = TextAnalyzer()
    assert analyzer.analyze("") == []
    assert analyzer.analyze("   !!! --- ???  ") == []


def test_lowercasing_hyphens_and_possessives() -> None:
    analyzer = TextAnalyzer()
    assert analyzer.analyze("Google's Real-Time Search!") == [
        "googl",
        "real",
        "time",
        "search",
    ]


def test_unicode_diacritics_folding() -> None:
    analyzer = TextAnalyzer()
    assert analyzer.tokenize("Café naïve résumé") == ["cafe", "naive", "resume"]
    assert analyzer.analyze("Café") == ["cafe"]


def test_alphanumeric_tokens_preserved() -> None:
    analyzer = TextAnalyzer()
    assert analyzer.analyze("BM25 ranking v2 in 2026") == ["bm25", "rank", "v2", "2026"]


def test_stopword_filtering_and_toggle() -> None:
    default_analyzer = TextAnalyzer()
    assert default_analyzer.analyze("The quick fox is in the forest") == [
        "quick",
        "fox",
        "forest",
    ]

    keep_stopwords = TextAnalyzer(remove_stopwords=False, use_stemming=False)
    assert keep_stopwords.tokenize("The fox") == ["the", "fox"]
    assert keep_stopwords.analyze("The fox") == ["the", "fox"]


@pytest.mark.parametrize(
    ("variants", "expected_stem"),
    [
        (["search", "searches", "searched", "searching"], "search"),
        (["index", "indexes", "indexed", "indexing"], "index"),
        (["cache", "caches", "cached", "caching"], "cach"),
        (["query", "queries", "queried"], "query"),
        (["class", "classes"], "class"),
        (["run", "running"], "run"),
    ],
)
def test_stemming_collapses_variants(variants: list[str], expected_stem: str) -> None:
    for word in variants:
        assert stem_token(word) == expected_stem


@pytest.mark.parametrize("word", ["redis", "status", "class", "speed", "string", "bm25"])
def test_stemmer_preserves_tricky_words(word: str) -> None:
    assert stem_token(word) == word

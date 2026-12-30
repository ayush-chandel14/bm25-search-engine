from pathlib import Path

from search_engine.analyzer import TextAnalyzer
from search_engine.engine import SearchEngine
from search_engine.index import Document, InvertedIndex
from search_engine.snippets import generate_snippet


def test_snippet_highlights_stemmed_variants_and_centers_cluster() -> None:
    analyzer = TextAnalyzer()
    body = (
        "Introduction to general software systems and foundational architecture notes. "
        "Modern engines optimize searching and indexing with compact binary postings "
        "so queries stay fast under heavy concurrent traffic."
    )
    snippet = generate_snippet(body, "searched indexed", analyzer, max_chars=110)

    assert "<mark>searching</mark>" in snippet
    assert "<mark>indexing</mark>" in snippet
    assert snippet.startswith("...")
    assert snippet.endswith("...")


def test_snippet_falls_back_cleanly_when_only_title_matches() -> None:
    analyzer = TextAnalyzer()
    body = "A compact guide explaining foundational computer science theory in plain language."
    snippet = generate_snippet(body, "quantum", analyzer, max_chars=40)

    assert "<mark>" not in snippet
    assert snippet.endswith("...")
    assert len(snippet) <= 43


def test_engine_search_caching_and_invalidation_on_write() -> None:
    engine = SearchEngine(cache_capacity=16)
    engine.add_documents(
        [
            Document(
                doc_id="d1",
                title="BM25 Search Engine",
                body="Fast inverted index retrieval using packed arrays.",
            ),
            Document(
                doc_id="d2",
                title="Distributed Cache",
                body="Bounded LRU eviction keeps latency predictable.",
            ),
        ]
    )

    first = engine.search("inverted retrieval", top_k=5)
    assert first.cached is False
    assert len(first.hits) == 1
    assert first.hits[0].doc_id == "d1"
    assert "<mark>inverted</mark>" in first.hits[0].snippet

    # Whitespace/case normalization hits the same cache entry.
    second = engine.search("  INVERTED   retrieval ", top_k=5)
    assert second.cached is True
    assert second.hits == first.hits

    # Adding a new matching document invalidates both caches immediately.
    engine.add_document(
        Document(
            doc_id="d3",
            title="Inverted Index Deep Dive",
            body="Inverted retrieval with compact postings.",
        )
    )
    third = engine.search("inverted retrieval", top_k=5)
    assert third.cached is False
    assert {hit.doc_id for hit in third.hits} == {"d1", "d3"}


def test_engine_suggest_and_from_index_file_roundtrip(tmp_path: Path) -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="w1", title="Quantum Mechanics", body="Quantum physics basics"),
            Document(doc_id="w2", title="Quasar Discovery", body="Bright distant quasar"),
        ]
    )
    index_path = tmp_path / "engine.index.gz"
    index.save(index_path)

    engine = SearchEngine.from_index_file(index_path)
    suggestions = engine.suggest("qua", top_k=2)
    assert [s.term for s in suggestions] == ["quantum", "quasar"]

    # Second suggest call hits cache.
    cached_suggestions = engine.suggest("QUA", top_k=2)
    assert cached_suggestions == suggestions

    stats = engine.stats()
    assert stats["index"]["num_docs"] == 2
    assert stats["suggest_cache"]["hits"] == 1
    assert stats["suggest_cache"]["misses"] == 1

import math
from pathlib import Path

import pytest

from search_engine.analyzer import TextAnalyzer
from search_engine.index import Document, InvertedIndex
from search_engine.ranker import BM25Ranker


def test_invalid_hyperparameters_and_top_k() -> None:
    index = InvertedIndex()
    with pytest.raises(ValueError, match="k1"):
        BM25Ranker(index, k1=-0.1)
    with pytest.raises(ValueError, match="b must be"):
        BM25Ranker(index, b=1.2)

    ranker = BM25Ranker(index)
    with pytest.raises(ValueError, match="top_k"):
        ranker.search("python", top_k=0)


def test_empty_index_and_unmatched_queries() -> None:
    index = InvertedIndex()
    ranker = BM25Ranker(index)
    assert ranker.idf("python") == 0.0
    assert ranker.search("python") == []

    index.add_document(Document(doc_id="d1", title="Python", body="Search engine"))
    assert ranker.search("") == []
    assert ranker.search("the and of") == []
    assert ranker.search("nonexistent") == []


def test_exact_bm25_score_formula() -> None:
    analyzer = TextAnalyzer(use_stemming=False, remove_stopwords=False)
    index = InvertedIndex(analyzer=analyzer)
    index.add_documents(
        [
            Document(doc_id="d1", title="python", body="python search"),
            Document(doc_id="d2", title="rust", body="systems engine search"),
        ]
    )

    ranker = BM25Ranker(index, k1=1.5, b=0.75)
    results = ranker.search("python")

    assert len(results) == 1
    assert results[0].document.doc_id == "d1"

    # N=2, df("python")=1, tf=2, |D|=3, avgdl=3.5
    expected_idf = math.log(1.0 + (2 - 1 + 0.5) / (1 + 0.5))
    expected_denom = 2 + 1.5 * (1.0 - 0.75 + 0.75 * (3 / 3.5))
    expected_score = expected_idf * (2 * 2.5) / expected_denom

    assert ranker.idf("python") == pytest.approx(expected_idf)
    assert results[0].score == pytest.approx(expected_score)


def test_rare_term_outranks_common_term_idf() -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="common-only", title="Systems Guide", body="systems design"),
            Document(doc_id="rare-hit", title="BM25 Guide", body="bm25 ranking"),
            Document(doc_id="d3", title="Systems Intro", body="systems basics"),
            Document(doc_id="d4", title="Systems Notes", body="systems overview"),
        ]
    )

    ranker = BM25Ranker(index)
    results = ranker.search("systems bm25")

    assert results[0].document.doc_id == "rare-hit"
    assert ranker.idf("bm25") > ranker.idf("system")


def test_shorter_focused_doc_outranks_longer_noisy_doc() -> None:
    index = InvertedIndex()
    filler = " ".join(f"noise{i}" for i in range(40))
    index.add_documents(
        [
            Document(doc_id="long", title="Overview", body=f"latency {filler}"),
            Document(doc_id="short", title="Latency", body="guide"),
        ]
    )

    ranker = BM25Ranker(index)
    results = ranker.search("latency")

    assert [r.document.doc_id for r in results] == ["short", "long"]
    assert results[0].score > results[1].score


def test_tf_saturation_diminishing_returns() -> None:
    analyzer = TextAnalyzer(use_stemming=False, remove_stopwords=False)
    index = InvertedIndex(analyzer=analyzer)
    # Keep all documents the same length (12 tokens) so only TF varies.
    index.add_documents(
        [
            Document(doc_id="tf1", title="cache", body=" ".join(["pad"] * 11)),
            Document(doc_id="tf2", title="cache cache", body=" ".join(["pad"] * 10)),
            Document(doc_id="tf10", title=" ".join(["cache"] * 10), body="pad pad"),
            Document(doc_id="tf11", title=" ".join(["cache"] * 11), body="pad"),
            Document(doc_id="other", title="other", body=" ".join(["pad"] * 11)),
        ]
    )

    ranker = BM25Ranker(index)
    scores = {r.document.doc_id: r.score for r in ranker.search("cache", top_k=10)}

    gain_1_to_2 = scores["tf2"] - scores["tf1"]
    gain_10_to_11 = scores["tf11"] - scores["tf10"]
    assert gain_1_to_2 > 0
    assert gain_10_to_11 > 0
    assert gain_1_to_2 > gain_10_to_11


def test_multi_term_query_sums_scores_and_deduplicates() -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="both", title="Distributed Cache", body="Redis cluster"),
            Document(doc_id="one", title="Distributed Logs", body="Kafka stream"),
        ]
    )

    ranker = BM25Ranker(index)
    s_dist = {r.document.doc_id: r.score for r in ranker.search("distributed")}
    s_cache = {r.document.doc_id: r.score for r in ranker.search("cache")}
    s_both = {r.document.doc_id: r.score for r in ranker.search("distributed cache")}
    s_dup = {r.document.doc_id: r.score for r in ranker.search("distributed distributed cache")}

    assert s_both["both"] == pytest.approx(s_dist["both"] + s_cache["both"])
    assert s_dup["both"] == pytest.approx(s_both["both"])


def test_top_k_truncation_and_deterministic_tie_breaking() -> None:
    index = InvertedIndex()
    for i in range(5):
        index.add_document(Document(doc_id=f"doc-{i}", title="Exact Match", body="identical text"))

    ranker = BM25Ranker(index)
    results = ranker.search("exact match", top_k=3)

    assert len(results) == 3
    assert [r.document.doc_id for r in results] == ["doc-0", "doc-1", "doc-2"]
    assert results[0].score == pytest.approx(results[1].score)


def test_b_zero_disables_length_normalization() -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="short", title="Graph", body="search"),
            Document(doc_id="long", title="Graph", body="search alpha beta gamma delta epsilon"),
        ]
    )

    ranker = BM25Ranker(index, b=0.0)
    results = ranker.search("graph")
    assert results[0].score == pytest.approx(results[1].score)


def test_ranker_with_persisted_index(tmp_path: Path) -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="d1", title="Inverted Index", body="Compact postings arrays"),
            Document(doc_id="d2", title="BM25 Ranking", body="Information retrieval scoring"),
        ]
    )

    path = tmp_path / "persisted.index.gz"
    index.save(path)
    reloaded = InvertedIndex.load(path)

    results = BM25Ranker(reloaded).search("retrieval scoring")
    assert len(results) == 1
    assert results[0].document.doc_id == "d2"


def test_bm25f_title_boost_outranks_dense_body_match() -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(
                doc_id="body-heavy",
                title="Software Overview",
                body="Python programming language guides mentionpython programming language often.",
            ),
            Document(
                doc_id="exact-title",
                title="Python programming language",
                body="General purpose interpreted software tool building applications.",
            ),
        ]
    )

    classic_bm25 = BM25Ranker(index)
    assert classic_bm25.search("python programming language")[0].document.doc_id == "body-heavy"

    bm25f = BM25Ranker(index, title_weight=3.0, body_weight=1.0, b_title=0.5)
    results = bm25f.search("python programming language")

    assert results[0].document.doc_id == "exact-title"
    assert results[0].score > results[1].score


def test_bm25f_exact_formula_and_single_saturation() -> None:
    analyzer = TextAnalyzer(use_stemming=False, remove_stopwords=False)
    index = InvertedIndex(analyzer=analyzer)
    index.add_documents(
        [
            Document(doc_id="d1", title="solar system", body="solar orbits planets"),
            Document(doc_id="d2", title="milky way galaxy", body="stars gas dust"),
        ]
    )

    ranker = BM25Ranker(index, k1=1.5, b=0.75, title_weight=3.0, body_weight=1.0, b_title=0.5)
    results = ranker.search("solar")
    assert len(results) == 1

    # d1: title_len=2 (avg=2.5), body_len=3 (avg=3.0), title_tf=1, body_tf=1
    expected_idf = math.log(1.0 + (2 - 1 + 0.5) / (1 + 0.5))
    b_title_norm = 0.5 + 0.5 * (2 / 2.5)
    b_body_norm = 0.25 + 0.75 * (3 / 3.0)
    pseudo_tf = (3.0 * 1 / b_title_norm) + (1.0 * 1 / b_body_norm)
    expected_score = expected_idf * (pseudo_tf * 2.5) / (pseudo_tf + 1.5)

    assert results[0].score == pytest.approx(expected_score)


def test_bm25f_title_only_and_validation() -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="title-hit", title="Rust", body="Systems guide"),
            Document(doc_id="body-hit", title="Guide", body="Rust memory safety"),
        ]
    )

    title_only = BM25Ranker(index, title_weight=2.0, body_weight=0.0)
    results = title_only.search("rust")
    assert [r.document.doc_id for r in results] == ["title-hit"]

    with pytest.raises(ValueError, match="non-negative"):
        BM25Ranker(index, title_weight=-1.0)
    with pytest.raises(ValueError, match="positive"):
        BM25Ranker(index, title_weight=0.0, body_weight=0.0)
    with pytest.raises(ValueError, match="b_title"):
        BM25Ranker(index, b_title=1.5)


def test_bm25f_persisted_index_roundtrip(tmp_path: Path) -> None:
    index = InvertedIndex()
    index.add_documents(
        [
            Document(doc_id="small", title="Small solar system body", body="solar system rocks"),
            Document(doc_id="exact", title="Solar System", body="The sun and orbiting planets"),
        ]
    )

    path = tmp_path / "bm25f.index.gz"
    index.save(path)
    reloaded = InvertedIndex.load(path)

    results = BM25Ranker(reloaded, title_weight=3.0, b_title=0.5).search("solar system")
    assert results[0].document.doc_id == "exact"

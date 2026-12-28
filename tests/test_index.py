import gzip
from pathlib import Path

import msgpack
import pytest

from search_engine.analyzer import TextAnalyzer
from search_engine.index import Document, InvertedIndex


def test_empty_index_defaults() -> None:
    index = InvertedIndex()
    assert index.num_docs == 0
    assert index.vocab_size == 0
    assert index.avg_doc_length == 0.0
    assert index.document_frequency("python") == 0
    doc_ids, tfs = index.get_postings("python")
    assert list(doc_ids) == []
    assert list(tfs) == []


def test_add_and_lookup_documents() -> None:
    index = InvertedIndex()
    id0 = index.add_document(
        Document(
            doc_id="d1",
            title="BM25 Search",
            body="Search engine indexing search terms",
        )
    )
    id1 = index.add_document(
        Document(
            doc_id="d2",
            title="FastAPI Server",
            body="Serving search requests",
        )
    )

    assert (id0, id1) == (0, 1)
    assert index.num_docs == 2
    assert index.get_doc_length(0) == 7
    assert index.get_doc_length(1) == 5
    assert index.avg_doc_length == pytest.approx(6.0)
    assert index.document_frequency("search") == 2
    assert index.document_frequency("bm25") == 1

    doc_ids, tfs = index.get_postings("search")
    assert list(doc_ids) == [0, 1]
    assert list(tfs) == [3, 1]

    assert index.get_document(0).doc_id == "d1"
    fetched = index.get_document_by_id("d2")
    assert fetched is not None
    assert fetched.title == "FastAPI Server"
    assert index.get_document_by_id("missing") is None


def test_duplicate_and_empty_doc_id_rejected() -> None:
    index = InvertedIndex()
    with pytest.raises(ValueError, match="non-empty"):
        index.add_document(Document(doc_id="   ", title="Bad", body="ID"))

    index.add_document(Document(doc_id="d1", title="First", body="Doc"))
    with pytest.raises(ValueError, match="Duplicate"):
        index.add_document(Document(doc_id="d1", title="Second", body="Doc"))

    assert index.num_docs == 1


def test_empty_or_stopword_only_document() -> None:
    index = InvertedIndex()
    internal_id = index.add_document(Document(doc_id="empty-1", title="The and is", body="!!! ---"))
    assert internal_id == 0
    assert index.num_docs == 1
    assert index.vocab_size == 0
    assert index.get_doc_length(0) == 0
    assert index.avg_doc_length == 0.0


def test_streaming_bulk_ingestion() -> None:
    index = InvertedIndex()
    docs = (
        Document(doc_id=f"doc-{i}", title=f"Article {i}", body="distributed systems search")
        for i in range(50)
    )
    assert index.add_documents(docs) == 50
    assert index.num_docs == 50
    assert index.document_frequency("search") == 50


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    analyzer = TextAnalyzer(use_stemming=False, remove_stopwords=False)
    index = InvertedIndex(analyzer=analyzer)
    index.add_documents(
        [
            Document(doc_id="a1", title="Running Fast", body="The runners are running"),
            Document(doc_id="a2", title="Python Indexing", body="Fast search indexing"),
        ]
    )

    index_file = tmp_path / "nested" / "test.index.gz"
    index.save(index_file)
    assert index_file.exists()
    assert index_file.stat().st_size > 0

    reloaded = InvertedIndex.load(index_file)
    assert reloaded.analyzer.use_stemming is False
    assert reloaded.analyzer.remove_stopwords is False
    assert reloaded.stats() == index.stats()
    assert reloaded.get_document_by_id("a1") == index.get_document_by_id("a1")

    orig_ids, orig_tfs = index.get_postings("running")
    load_ids, load_tfs = reloaded.get_postings("running")
    assert list(load_ids) == list(orig_ids)
    assert list(load_tfs) == list(orig_tfs)


def test_scale_10k_documents_roundtrip(tmp_path: Path) -> None:
    topics = ["python", "distributed", "database", "latency", "compiler"]
    index = InvertedIndex()
    docs = (
        Document(
            doc_id=f"doc-{i}",
            title=f"Systems Note {i} on {topics[i % len(topics)]}",
            body=f"Benchmarking search retrieval and inverted index memory for record {i}",
        )
        for i in range(10_000)
    )
    index.add_documents(docs)

    index_file = tmp_path / "10k.index.gz"
    index.save(index_file)
    reloaded = InvertedIndex.load(index_file)

    assert reloaded.num_docs == 10_000
    assert reloaded.stats() == index.stats()
    assert reloaded.document_frequency("python") == 2_000

    orig_ids, orig_tfs = index.get_postings("python")
    load_ids, load_tfs = reloaded.get_postings("python")
    assert list(load_ids) == list(orig_ids)
    assert list(load_tfs) == list(orig_tfs)


def test_load_rejects_unsupported_version(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.index.gz"
    with gzip.open(bad_file, "wb") as fh:
        fh.write(msgpack.packb({"version": 999}, use_bin_type=True))

    with pytest.raises(ValueError, match="Unsupported index format version"):
        InvertedIndex.load(bad_file)

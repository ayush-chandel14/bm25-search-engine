from pathlib import Path

import pytest

from search_engine.corpus import iter_jsonl_documents, write_jsonl_documents
from search_engine.index import Document


def test_jsonl_roundtrip_and_limit(tmp_path: Path) -> None:
    docs = [
        Document(doc_id="d1", title="First", body="Alpha body"),
        Document(doc_id="d2", title="Second Café", body="Beta body"),
        Document(doc_id="d3", title="Third", body="Gamma body"),
    ]
    jsonl_path = tmp_path / "corpus.jsonl"

    assert write_jsonl_documents(docs, jsonl_path) == 3
    assert list(iter_jsonl_documents(jsonl_path)) == docs
    assert list(iter_jsonl_documents(jsonl_path, limit=2)) == docs[:2]
    assert list(iter_jsonl_documents(jsonl_path, limit=0)) == []


def test_iter_jsonl_skips_blank_lines_and_rejects_malformed(tmp_path: Path) -> None:
    good = tmp_path / "blanks.jsonl"
    good.write_text(
        '\n{"doc_id": "1", "title": "A", "body": "B"}\n\n',
        encoding="utf-8",
    )
    assert list(iter_jsonl_documents(good)) == [Document(doc_id="1", title="A", body="B")]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"doc_id": "1", "title": "Missing body"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        list(iter_jsonl_documents(bad))

    with pytest.raises(ValueError, match="non-negative"):
        list(iter_jsonl_documents(good, limit=-1))

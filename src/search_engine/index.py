"""Memory-efficient inverted index with MessagePack + Gzip persistence."""

from __future__ import annotations

import gzip
import sys
from array import array
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import msgpack

from search_engine.analyzer import DEFAULT_STOPWORDS, TextAnalyzer

INDEX_FORMAT_VERSION = 1
_EMPTY_ARRAY = array("I")


@dataclass(slots=True, frozen=True)
class Document:
    """Immutable document record stored inside the search index."""

    doc_id: str
    title: str
    body: str


class InvertedIndex:
    """Append-only inverted index backed by compact unsigned 32-bit arrays."""

    def __init__(self, analyzer: TextAnalyzer | None = None) -> None:
        self.analyzer = analyzer if analyzer is not None else TextAnalyzer()
        self._documents: list[Document] = []
        self._external_to_internal: dict[str, int] = {}
        self._doc_lengths: array = array("I")
        self._total_tokens: int = 0
        # term -> (internal_doc_ids, term_frequencies)
        self._postings: dict[str, tuple[array, array]] = {}

    @property
    def num_docs(self) -> int:
        return len(self._documents)

    @property
    def vocab_size(self) -> int:
        return len(self._postings)

    @property
    def avg_doc_length(self) -> float:
        if not self._documents:
            return 0.0
        return self._total_tokens / len(self._documents)

    def add_document(self, doc: Document) -> int:
        """Index a single document and return its internal integer ID."""
        if not doc.doc_id or not doc.doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        if doc.doc_id in self._external_to_internal:
            raise ValueError(f"Duplicate doc_id: {doc.doc_id!r}")

        tokens = self.analyzer.analyze(f"{doc.title} {doc.body}")
        doc_len = len(tokens)
        internal_id = len(self._documents)

        self._documents.append(doc)
        self._external_to_internal[doc.doc_id] = internal_id
        self._doc_lengths.append(doc_len)
        self._total_tokens += doc_len

        for term, tf in Counter(tokens).items():
            posting = self._postings.get(term)
            if posting is None:
                doc_ids = array("I")
                tfs = array("I")
                self._postings[term] = (doc_ids, tfs)
            else:
                doc_ids, tfs = posting
            doc_ids.append(internal_id)
            tfs.append(tf)

        return internal_id

    def add_documents(self, docs: Iterable[Document]) -> int:
        """Stream and index an iterable of documents; return count added."""
        added = 0
        for doc in docs:
            self.add_document(doc)
            added += 1
        return added

    def get_document(self, internal_id: int) -> Document:
        """Retrieve a document by its internal integer ID in O(1)."""
        return self._documents[internal_id]

    def get_document_by_id(self, doc_id: str) -> Document | None:
        """Retrieve a document by its external string doc_id."""
        internal_id = self._external_to_internal.get(doc_id)
        if internal_id is None:
            return None
        return self._documents[internal_id]

    def get_doc_length(self, internal_id: int) -> int:
        """Return the analyzed token count for a document in O(1)."""
        return self._doc_lengths[internal_id]

    def document_frequency(self, term: str) -> int:
        """Return the number of documents containing the analyzed term."""
        posting = self._postings.get(term)
        return 0 if posting is None else len(posting[0])

    def get_postings(self, term: str) -> tuple[array, array]:
        """Return parallel (internal_doc_ids, term_frequencies) arrays for a term."""
        posting = self._postings.get(term)
        if posting is None:
            return _EMPTY_ARRAY, _EMPTY_ARRAY
        return posting

    def stats(self) -> dict[str, int | float]:
        """Return summary statistics for health checks and benchmarking."""
        total_postings = sum(len(doc_ids) for doc_ids, _ in self._postings.values())
        return {
            "num_docs": self.num_docs,
            "vocab_size": self.vocab_size,
            "total_tokens": self._total_tokens,
            "avg_doc_length": self.avg_doc_length,
            "total_postings": total_postings,
        }

    def save(self, path: str | Path) -> None:
        """Serialize the index to disk using MessagePack compressed with Gzip."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        custom_stopwords = (
            None
            if self.analyzer.stopwords == DEFAULT_STOPWORDS
            else sorted(self.analyzer.stopwords)
        )
        payload: dict[str, Any] = {
            "version": INDEX_FORMAT_VERSION,
            "byteorder": sys.byteorder,
            "analyzer": {
                "remove_stopwords": self.analyzer.remove_stopwords,
                "use_stemming": self.analyzer.use_stemming,
                "min_token_length": self.analyzer.min_token_length,
                "stopwords": custom_stopwords,
            },
            "total_tokens": self._total_tokens,
            "documents": [[doc.doc_id, doc.title, doc.body] for doc in self._documents],
            "doc_lengths": self._doc_lengths.tobytes(),
            "postings": {
                term: [doc_ids.tobytes(), tfs.tobytes()]
                for term, (doc_ids, tfs) in self._postings.items()
            },
        }

        packed = msgpack.packb(payload, use_bin_type=True)
        with gzip.open(output_path, "wb", compresslevel=6) as fh:
            fh.write(packed)

    @classmethod
    def load(cls, path: str | Path) -> InvertedIndex:
        """Load a serialized index from a Gzip-compressed MessagePack file."""
        with gzip.open(Path(path), "rb") as fh:
            payload = msgpack.unpackb(fh.read(), raw=False)

        version = payload.get("version")
        if version != INDEX_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported index format version: {version!r} (expected {INDEX_FORMAT_VERSION})"
            )

        analyzer_cfg = payload["analyzer"]
        stopwords_list = analyzer_cfg["stopwords"]
        analyzer = TextAnalyzer(
            stopwords=None if stopwords_list is None else frozenset(stopwords_list),
            remove_stopwords=analyzer_cfg["remove_stopwords"],
            use_stemming=analyzer_cfg["use_stemming"],
            min_token_length=analyzer_cfg["min_token_length"],
        )

        index = cls(analyzer=analyzer)
        needs_byteswap = payload.get("byteorder", "little") != sys.byteorder

        for internal_id, (doc_id, title, body) in enumerate(payload["documents"]):
            index._documents.append(Document(doc_id=doc_id, title=title, body=body))
            index._external_to_internal[doc_id] = internal_id

        doc_lengths = array("I")
        doc_lengths.frombytes(payload["doc_lengths"])
        if needs_byteswap:
            doc_lengths.byteswap()
        index._doc_lengths = doc_lengths
        index._total_tokens = payload["total_tokens"]

        for term, (raw_doc_ids, raw_tfs) in payload["postings"].items():
            doc_ids = array("I")
            doc_ids.frombytes(raw_doc_ids)
            tfs = array("I")
            tfs.frombytes(raw_tfs)
            if needs_byteswap:
                doc_ids.byteswap()
                tfs.byteswap()
            index._postings[term] = (doc_ids, tfs)

        return index

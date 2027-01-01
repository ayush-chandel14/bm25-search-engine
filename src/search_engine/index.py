"""Memory-efficient inverted index with fielded postings and MessagePack + Gzip persistence."""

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

INDEX_FORMAT_VERSION = 2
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
        self._title_lengths: array = array("I")
        self._body_lengths: array = array("I")
        self._total_tokens: int = 0
        self._total_title_tokens: int = 0
        self._total_body_tokens: int = 0
        # term -> (internal_doc_ids, combined_term_frequencies)
        self._postings: dict[str, tuple[array, array]] = {}
        # term -> (internal_doc_ids, title_term_frequencies) — sparse subset of _postings
        self._title_postings: dict[str, tuple[array, array]] = {}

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

    @property
    def avg_title_length(self) -> float:
        if not self._documents:
            return 0.0
        return self._total_title_tokens / len(self._documents)

    @property
    def avg_body_length(self) -> float:
        if not self._documents:
            return 0.0
        return self._total_body_tokens / len(self._documents)

    @staticmethod
    def _append_posting(
        table: dict[str, tuple[array, array]],
        term: str,
        internal_id: int,
        tf: int,
    ) -> None:
        posting = table.get(term)
        if posting is None:
            doc_ids = array("I")
            tfs = array("I")
            table[term] = (doc_ids, tfs)
        else:
            doc_ids, tfs = posting
        doc_ids.append(internal_id)
        tfs.append(tf)

    def add_document(self, doc: Document) -> int:
        """Index a single document (title + body fields) and return its internal ID."""
        if not doc.doc_id or not doc.doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        if doc.doc_id in self._external_to_internal:
            raise ValueError(f"Duplicate doc_id: {doc.doc_id!r}")

        title_tokens = self.analyzer.analyze(doc.title)
        body_tokens = self.analyzer.analyze(doc.body)
        title_len = len(title_tokens)
        body_len = len(body_tokens)
        doc_len = title_len + body_len
        internal_id = len(self._documents)

        self._documents.append(doc)
        self._external_to_internal[doc.doc_id] = internal_id
        self._doc_lengths.append(doc_len)
        self._title_lengths.append(title_len)
        self._body_lengths.append(body_len)
        self._total_tokens += doc_len
        self._total_title_tokens += title_len
        self._total_body_tokens += body_len

        title_counts = Counter(title_tokens)
        total_counts = Counter(body_tokens)
        total_counts.update(title_counts)

        for term, tf in total_counts.items():
            self._append_posting(self._postings, term, internal_id, tf)
        for term, title_tf in title_counts.items():
            self._append_posting(self._title_postings, term, internal_id, title_tf)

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
        """Return total analyzed token count (title + body) for a document in O(1)."""
        return self._doc_lengths[internal_id]

    def get_title_length(self, internal_id: int) -> int:
        """Return analyzed title token count for a document in O(1)."""
        return self._title_lengths[internal_id]

    def get_body_length(self, internal_id: int) -> int:
        """Return analyzed body token count for a document in O(1)."""
        return self._body_lengths[internal_id]

    def document_frequency(self, term: str) -> int:
        """Return the number of documents containing the analyzed term."""
        posting = self._postings.get(term)
        return 0 if posting is None else len(posting[0])

    def get_postings(self, term: str) -> tuple[array, array]:
        """Return parallel (internal_doc_ids, total_term_frequencies) arrays."""
        posting = self._postings.get(term)
        if posting is None:
            return _EMPTY_ARRAY, _EMPTY_ARRAY
        return posting

    def get_title_postings(self, term: str) -> tuple[array, array]:
        """Return parallel (internal_doc_ids, title_term_frequencies) arrays."""
        posting = self._title_postings.get(term)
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
            "avg_title_length": self.avg_title_length,
            "avg_body_length": self.avg_body_length,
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
            "total_title_tokens": self._total_title_tokens,
            "total_body_tokens": self._total_body_tokens,
            "documents": [[doc.doc_id, doc.title, doc.body] for doc in self._documents],
            "doc_lengths": self._doc_lengths.tobytes(),
            "title_lengths": self._title_lengths.tobytes(),
            "body_lengths": self._body_lengths.tobytes(),
            "postings": {
                term: [doc_ids.tobytes(), tfs.tobytes()]
                for term, (doc_ids, tfs) in self._postings.items()
            },
            "title_postings": {
                term: [doc_ids.tobytes(), tfs.tobytes()]
                for term, (doc_ids, tfs) in self._title_postings.items()
            },
        }

        packed = msgpack.packb(payload, use_bin_type=True)
        with gzip.open(output_path, "wb", compresslevel=6) as fh:
            fh.write(packed)

    @staticmethod
    def _decode_array(raw: bytes, needs_byteswap: bool) -> array:
        arr = array("I")
        arr.frombytes(raw)
        if needs_byteswap:
            arr.byteswap()
        return arr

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

        index._doc_lengths = cls._decode_array(payload["doc_lengths"], needs_byteswap)
        index._title_lengths = cls._decode_array(payload["title_lengths"], needs_byteswap)
        index._body_lengths = cls._decode_array(payload["body_lengths"], needs_byteswap)
        index._total_tokens = payload["total_tokens"]
        index._total_title_tokens = payload["total_title_tokens"]
        index._total_body_tokens = payload["total_body_tokens"]

        for term, (raw_doc_ids, raw_tfs) in payload["postings"].items():
            index._postings[term] = (
                cls._decode_array(raw_doc_ids, needs_byteswap),
                cls._decode_array(raw_tfs, needs_byteswap),
            )

        for term, (raw_doc_ids, raw_tfs) in payload["title_postings"].items():
            index._title_postings[term] = (
                cls._decode_array(raw_doc_ids, needs_byteswap),
                cls._decode_array(raw_tfs, needs_byteswap),
            )

        return index

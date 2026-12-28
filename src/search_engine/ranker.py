"""Okapi BM25 relevance ranker with heap-based Top-K retrieval."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from search_engine.index import Document, InvertedIndex


@dataclass(slots=True, frozen=True)
class SearchResult:
    """Single ranked document hit returned by the BM25 ranker."""

    document: Document
    score: float


class BM25Ranker:
    """Scores and ranks documents from an InvertedIndex using Okapi BM25."""

    def __init__(
        self,
        index: InvertedIndex,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 < 0.0:
            raise ValueError(f"k1 must be non-negative, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be between 0.0 and 1.0, got {b}")

        self.index = index
        self.k1 = k1
        self.b = b

    def idf(self, term: str) -> float:
        """Compute non-negative Lucene-style BM25 inverse document frequency."""
        num_docs = self.index.num_docs
        if num_docs == 0:
            return 0.0
        df = self.index.document_frequency(term)
        if df == 0:
            return 0.0
        return math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, *, top_k: int = 10) -> list[SearchResult]:
        """Return the top-k highest-scoring documents for a raw text query."""
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        avgdl = self.index.avg_doc_length
        if self.index.num_docs == 0 or avgdl == 0.0:
            return []

        # Deduplicate analyzed query terms so repeated words do not double-count.
        query_terms = list(dict.fromkeys(self.index.analyzer.analyze(query)))
        if not query_terms:
            return []

        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        base_norm = k1 * (1.0 - self.b)
        len_factor = (k1 * self.b) / avgdl
        get_doc_length = self.index.get_doc_length

        scores: dict[int, float] = {}
        for term in query_terms:
            term_idf = self.idf(term)
            if term_idf == 0.0:
                continue

            doc_ids, tfs = self.index.get_postings(term)
            for internal_id, tf in zip(doc_ids, tfs, strict=True):
                denom = tf + base_norm + len_factor * get_doc_length(internal_id)
                term_score = term_idf * (tf * k1_plus_1) / denom
                scores[internal_id] = scores.get(internal_id, 0.0) + term_score

        if not scores:
            return []

        # Tie-break equal scores by smaller internal_id for deterministic ordering.
        top_hits = heapq.nlargest(top_k, scores.items(), key=lambda item: (item[1], -item[0]))
        return [
            SearchResult(document=self.index.get_document(internal_id), score=score)
            for internal_id, score in top_hits
        ]

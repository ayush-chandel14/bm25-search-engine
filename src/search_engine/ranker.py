"""Okapi BM25 & fielded BM25F relevance ranker with heap-based Top-K retrieval."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from search_engine.index import Document, InvertedIndex


@dataclass(slots=True, frozen=True)
class SearchResult:
    """Single ranked document hit returned by the BM25/BM25F ranker."""

    document: Document
    score: float


class BM25Ranker:
    """Scores documents using classic Okapi BM25 or fielded BM25F (title + body)."""

    def __init__(
        self,
        index: InvertedIndex,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: float = 1.0,
        body_weight: float = 1.0,
        b_title: float | None = None,
        b_body: float | None = None,
    ) -> None:
        if k1 < 0.0:
            raise ValueError(f"k1 must be non-negative, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be between 0.0 and 1.0, got {b}")
        if title_weight < 0.0 or body_weight < 0.0:
            raise ValueError("title_weight and body_weight must be non-negative")
        if title_weight == 0.0 and body_weight == 0.0:
            raise ValueError("At least one of title_weight or body_weight must be positive")

        resolved_b_title = b if b_title is None else b_title
        resolved_b_body = b if b_body is None else b_body
        if not 0.0 <= resolved_b_title <= 1.0:
            raise ValueError(f"b_title must be between 0.0 and 1.0, got {resolved_b_title}")
        if not 0.0 <= resolved_b_body <= 1.0:
            raise ValueError(f"b_body must be between 0.0 and 1.0, got {resolved_b_body}")

        self.index = index
        self.k1 = k1
        self.b = b
        self.title_weight = title_weight
        self.body_weight = body_weight
        self.b_title = resolved_b_title
        self.b_body = resolved_b_body
        self._use_fielded = (
            title_weight != 1.0 or body_weight != 1.0 or b_title is not None or b_body is not None
        )

    def idf(self, term: str) -> float:
        """Compute non-negative Lucene-style BM25 inverse document frequency."""
        num_docs = self.index.num_docs
        if num_docs == 0:
            return 0.0
        df = self.index.document_frequency(term)
        if df == 0:
            return 0.0
        return math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))

    def _score_single_field(self, query_terms: list[str], avgdl: float) -> dict[int, float]:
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

        return scores

    def _score_fielded_bm25f(self, query_terms: list[str]) -> dict[int, float]:
        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        w_title = self.title_weight
        w_body = self.body_weight

        avg_title = self.index.avg_title_length
        avg_body = self.index.avg_body_length
        title_base = 1.0 - self.b_title
        title_scale = (self.b_title / avg_title) if avg_title > 0.0 else 0.0
        body_base = 1.0 - self.b_body
        body_scale = (self.b_body / avg_body) if avg_body > 0.0 else 0.0

        get_title_len = self.index.get_title_length
        get_body_len = self.index.get_body_length

        scores: dict[int, float] = {}
        for term in query_terms:
            term_idf = self.idf(term)
            if term_idf == 0.0:
                continue

            doc_ids, total_tfs = self.index.get_postings(term)
            title_doc_ids, title_tfs = self.index.get_title_postings(term)
            ti = 0
            title_postings_len = len(title_doc_ids)

            for internal_id, total_tf in zip(doc_ids, total_tfs, strict=True):
                if ti < title_postings_len and title_doc_ids[ti] == internal_id:
                    title_tf = title_tfs[ti]
                    ti += 1
                else:
                    title_tf = 0

                body_tf = total_tf - title_tf
                pseudo_tf = 0.0
                if title_tf > 0 and w_title > 0.0:
                    pseudo_tf += (w_title * title_tf) / (
                        title_base + title_scale * get_title_len(internal_id)
                    )
                if body_tf > 0 and w_body > 0.0:
                    pseudo_tf += (w_body * body_tf) / (
                        body_base + body_scale * get_body_len(internal_id)
                    )

                if pseudo_tf > 0.0:
                    term_score = term_idf * (pseudo_tf * k1_plus_1) / (pseudo_tf + k1)
                    scores[internal_id] = scores.get(internal_id, 0.0) + term_score

        return scores

    def search(self, query: str, *, top_k: int = 10) -> list[SearchResult]:
        """Return the top-k highest-scoring documents for a raw text query."""
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        avgdl = self.index.avg_doc_length
        if self.index.num_docs == 0 or avgdl == 0.0:
            return []

        query_terms = list(dict.fromkeys(self.index.analyzer.analyze(query)))
        if not query_terms:
            return []

        scores = (
            self._score_fielded_bm25f(query_terms)
            if self._use_fielded
            else self._score_single_field(query_terms, avgdl)
        )
        if not scores:
            return []

        # Tie-break equal scores by smaller internal_id for deterministic ordering.
        top_hits = heapq.nlargest(top_k, scores.items(), key=lambda item: (item[1], -item[0]))
        return [
            SearchResult(document=self.index.get_document(internal_id), score=score)
            for internal_id, score in top_hits
        ]

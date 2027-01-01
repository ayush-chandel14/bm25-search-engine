"""Unified thread-safe SearchEngine facade combining index, BM25, Trie, snippets, and cache."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from search_engine.cache import ThreadSafeLRUCache
from search_engine.index import Document, InvertedIndex
from search_engine.ranker import BM25Ranker
from search_engine.snippets import generate_snippet
from search_engine.trie import PrefixTrie, Suggestion


@dataclass(slots=True, frozen=True)
class SearchHit:
    """Client-ready ranked search result with highlighted body snippet."""

    doc_id: str
    title: str
    snippet: str
    score: float


@dataclass(slots=True, frozen=True)
class SearchResponse:
    """Structured response returned by SearchEngine.search()."""

    query: str
    hits: tuple[SearchHit, ...]
    took_ms: float
    cached: bool


class SearchEngine:
    """High-level search service facade with bounded LRU query and autocomplete caches."""

    def __init__(
        self,
        index: InvertedIndex | None = None,
        trie: PrefixTrie | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: float = 3.0,
        body_weight: float = 1.0,
        b_title: float | None = 0.5,
        b_body: float | None = None,
        cache_capacity: int = 1_024,
        cache_ttl_seconds: float | None = 300.0,
        snippet_max_chars: int = 160,
        trie_title_weight: int = 3,
        trie_body_weight: int = 1,
    ) -> None:
        self.index = index if index is not None else InvertedIndex()
        self.ranker = BM25Ranker(
            self.index,
            k1=k1,
            b=b,
            title_weight=title_weight,
            body_weight=body_weight,
            b_title=b_title,
            b_body=b_body,
        )
        self.snippet_max_chars = snippet_max_chars
        self._trie_title_weight = trie_title_weight
        self._trie_body_weight = trie_body_weight

        if trie is not None:
            self.trie = trie
        elif self.index.num_docs > 0:
            self.trie = PrefixTrie.from_index(
                self.index,
                title_weight=trie_title_weight,
                body_weight=trie_body_weight,
            )
        else:
            self.trie = PrefixTrie()

        self._lock = threading.RLock()
        self._search_cache: ThreadSafeLRUCache[tuple[str, int], tuple[SearchHit, ...]] = (
            ThreadSafeLRUCache(capacity=cache_capacity, ttl_seconds=cache_ttl_seconds)
        )
        self._suggest_cache: ThreadSafeLRUCache[tuple[str, int], tuple[Suggestion, ...]] = (
            ThreadSafeLRUCache(capacity=cache_capacity, ttl_seconds=cache_ttl_seconds)
        )

    @staticmethod
    def _normalize_cache_key(text: str) -> str:
        return " ".join(text.lower().split())

    def _index_doc_into_trie(self, doc: Document) -> None:
        analyzer = self.index.analyzer
        stopwords = analyzer.stopwords
        for tok in analyzer.tokenize(doc.title):
            if tok not in stopwords:
                self.trie.insert(tok, weight=self._trie_title_weight)
        for tok in analyzer.tokenize(doc.body):
            if tok not in stopwords:
                self.trie.insert(tok, weight=self._trie_body_weight)

    def add_document(self, doc: Document) -> int:
        """Index a document, update autocomplete weights, and invalidate stale caches."""
        with self._lock:
            internal_id = self.index.add_document(doc)
            self._index_doc_into_trie(doc)
            self._search_cache.clear()
            self._suggest_cache.clear()
            return internal_id

    def add_documents(self, docs: Iterable[Document]) -> int:
        """Bulk-index documents atomically and invalidate caches once at the end."""
        with self._lock:
            added = 0
            for doc in docs:
                self.index.add_document(doc)
                self._index_doc_into_trie(doc)
                added += 1
            if added > 0:
                self._search_cache.clear()
                self._suggest_cache.clear()
            return added

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        use_cache: bool = True,
    ) -> SearchResponse:
        """Execute a BM25 search with snippet generation and optional LRU caching."""
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        t0 = time.perf_counter_ns()
        cache_key = (self._normalize_cache_key(query), top_k)

        if use_cache:
            cached_hits = self._search_cache.get(cache_key)
            if cached_hits is not None:
                took_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                return SearchResponse(query=query, hits=cached_hits, took_ms=took_ms, cached=True)

        with self._lock:
            raw_results = self.ranker.search(query, top_k=top_k)
            hits = tuple(
                SearchHit(
                    doc_id=res.document.doc_id,
                    title=res.document.title,
                    snippet=generate_snippet(
                        res.document.body,
                        query,
                        self.index.analyzer,
                        max_chars=self.snippet_max_chars,
                    ),
                    score=round(res.score, 6),
                )
                for res in raw_results
            )

        if use_cache:
            self._search_cache.put(cache_key, hits)

        took_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return SearchResponse(query=query, hits=hits, took_ms=took_ms, cached=False)

    def suggest(
        self,
        prefix: str,
        *,
        top_k: int = 5,
        use_cache: bool = True,
    ) -> list[Suggestion]:
        """Return frequency-ranked autocomplete suggestions with optional LRU caching."""
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        cache_key = (self._normalize_cache_key(prefix), top_k)
        if use_cache:
            cached = self._suggest_cache.get(cache_key)
            if cached is not None:
                return list(cached)

        with self._lock:
            suggestions = tuple(self.trie.suggest(prefix, top_k=top_k))

        if use_cache:
            self._suggest_cache.put(cache_key, suggestions)
        return list(suggestions)

    def clear_caches(self) -> None:
        """Clear both search and autocomplete caches."""
        self._search_cache.clear()
        self._suggest_cache.clear()

    def stats(self) -> dict[str, Any]:
        """Return unified health and telemetry metrics across all engine layers."""
        with self._lock:
            return {
                "index": self.index.stats(),
                "trie": self.trie.stats(),
                "search_cache": self._search_cache.stats(),
                "suggest_cache": self._suggest_cache.stats(),
            }

    @classmethod
    def from_index_file(
        cls,
        path: str | Path,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        title_weight: float = 3.0,
        body_weight: float = 1.0,
        b_title: float | None = 0.5,
        b_body: float | None = None,
        cache_capacity: int = 1_024,
        cache_ttl_seconds: float | None = 300.0,
    ) -> SearchEngine:
        """Load a persisted index from disk and initialize a ready-to-serve SearchEngine."""
        index = InvertedIndex.load(path)
        trie = PrefixTrie.from_index(index)
        return cls(
            index=index,
            trie=trie,
            k1=k1,
            b=b,
            title_weight=title_weight,
            body_weight=body_weight,
            b_title=b_title,
            b_body=b_body,
            cache_capacity=cache_capacity,
            cache_ttl_seconds=cache_ttl_seconds,
        )

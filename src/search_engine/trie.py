"""Memory-efficient Prefix Trie with Best-First frequency-ranked autocomplete."""

from __future__ import annotations

import heapq
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from search_engine.analyzer import TextAnalyzer
from search_engine.index import Document, InvertedIndex


@dataclass(slots=True, frozen=True)
class Suggestion:
    """Single autocomplete suggestion ranked by corpus frequency weight."""

    term: str
    weight: int


class _TrieNode:
    """Compact Trie node tracking terminal weight and subtree upper bound."""

    __slots__ = ("children", "weight", "max_subtree_weight")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.weight: int = 0
        self.max_subtree_weight: int = 0


def _normalize_term(text: str) -> str:
    """Fold Unicode diacritics to ASCII, lowercase, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.lower().split())


class PrefixTrie:
    """Prefix tree supporting O(|prefix|) lookup and pruned top-K suggestions."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._num_terms: int = 0
        self._num_nodes: int = 1

    def __len__(self) -> int:
        return self._num_terms

    def __contains__(self, term: str) -> bool:
        return self.get_weight(term) > 0

    def insert(self, term: str, weight: int = 1) -> int:
        """Insert or increment a term's weight and return its updated weight."""
        if weight <= 0:
            raise ValueError(f"weight must be a positive integer, got {weight}")

        normalized = _normalize_term(term)
        if not normalized:
            return 0

        node = self._root
        path: list[_TrieNode] = [node]
        for ch in normalized:
            child = node.children.get(ch)
            if child is None:
                child = _TrieNode()
                node.children[ch] = child
                self._num_nodes += 1
            node = child
            path.append(node)

        if node.weight == 0:
            self._num_terms += 1
        node.weight += weight
        updated_weight = node.weight

        for ancestor in reversed(path):
            if updated_weight > ancestor.max_subtree_weight:
                ancestor.max_subtree_weight = updated_weight
            else:
                break

        return updated_weight

    def get_weight(self, term: str) -> int:
        """Return the stored weight for an exact term, or 0 if absent."""
        normalized = _normalize_term(term)
        if not normalized:
            return 0

        node = self._root
        for ch in normalized:
            child = node.children.get(ch)
            if child is None:
                return 0
            node = child
        return node.weight

    def suggest(self, prefix: str, *, top_k: int = 5) -> list[Suggestion]:
        """Return top-k completions ranked by (-weight, term) using Best-First Search."""
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        normalized = _normalize_term(prefix)
        if not normalized:
            return []

        node = self._root
        for ch in normalized:
            child = node.children.get(ch)
            if child is None:
                return []
            node = child

        # Heap item: (-priority, text, kind, node)
        # kind=0 marks a terminal suggestion; kind=1 marks a subtree to expand.
        # Ties break lexicographically by text, then terminal before deeper extensions.
        heap: list[tuple[int, str, int, _TrieNode | None]] = [
            (-node.max_subtree_weight, normalized, 1, node)
        ]
        results: list[Suggestion] = []

        while heap and len(results) < top_k:
            neg_priority, text, kind, cur = heapq.heappop(heap)
            if kind == 0:
                results.append(Suggestion(term=text, weight=-neg_priority))
                continue

            assert cur is not None
            if cur.weight > 0:
                heapq.heappush(heap, (-cur.weight, text, 0, None))
            for ch, child in cur.children.items():
                heapq.heappush(heap, (-child.max_subtree_weight, text + ch, 1, child))

        return results

    def stats(self) -> dict[str, int]:
        """Return summary statistics for health checks and benchmarking."""
        return {
            "num_terms": self._num_terms,
            "num_nodes": self._num_nodes,
        }

    @classmethod
    def from_documents(
        cls,
        docs: Iterable[Document],
        analyzer: TextAnalyzer | None = None,
        *,
        title_weight: int = 3,
        body_weight: int = 1,
        exclude_stopwords: bool = True,
    ) -> PrefixTrie:
        """Build a frequency-ranked Trie from unstemmed tokens across documents."""
        if title_weight <= 0 or body_weight <= 0:
            raise ValueError("title_weight and body_weight must be positive integers")

        text_analyzer = analyzer if analyzer is not None else TextAnalyzer()
        stopwords = text_analyzer.stopwords if exclude_stopwords else frozenset()
        tokenize = text_analyzer.tokenize

        counts: Counter[str] = Counter()
        for doc in docs:
            for tok in tokenize(doc.title):
                if tok not in stopwords:
                    counts[tok] += title_weight
            for tok in tokenize(doc.body):
                if tok not in stopwords:
                    counts[tok] += body_weight

        trie = cls()
        for term, freq in counts.items():
            trie.insert(term, weight=freq)
        return trie

    @classmethod
    def from_index(
        cls,
        index: InvertedIndex,
        *,
        title_weight: int = 3,
        body_weight: int = 1,
        exclude_stopwords: bool = True,
    ) -> PrefixTrie:
        """Build a PrefixTrie from all documents stored in an InvertedIndex."""
        docs = (index.get_document(i) for i in range(index.num_docs))
        return cls.from_documents(
            docs,
            analyzer=index.analyzer,
            title_weight=title_weight,
            body_weight=body_weight,
            exclude_stopwords=exclude_stopwords,
        )

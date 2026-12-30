"""BM25 Search & Retrieval Engine."""

from search_engine.analyzer import TextAnalyzer, stem_token
from search_engine.cache import ThreadSafeLRUCache
from search_engine.corpus import iter_jsonl_documents, write_jsonl_documents
from search_engine.engine import SearchEngine, SearchHit, SearchResponse
from search_engine.index import Document, InvertedIndex
from search_engine.ranker import BM25Ranker, SearchResult
from search_engine.snippets import generate_snippet
from search_engine.trie import PrefixTrie, Suggestion

__all__ = [
    "BM25Ranker",
    "Document",
    "InvertedIndex",
    "PrefixTrie",
    "SearchEngine",
    "SearchHit",
    "SearchResponse",
    "SearchResult",
    "Suggestion",
    "TextAnalyzer",
    "ThreadSafeLRUCache",
    "generate_snippet",
    "iter_jsonl_documents",
    "stem_token",
    "write_jsonl_documents",
    "__version__",
]
__version__ = "0.1.0"

# BM25 Search & Retrieval Engine

[![CI](https://github.com/ayush-chandel14/bm25-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ayush-chandel14/bm25-search-engine/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A high-performance full-text search and retrieval engine built from scratch in pure Python (no Elasticsearch, Lucene, or Whoosh). Implements a compact inverted index, Okapi BM25 ranking with heap-based Top-K selection, Best-First pruned Prefix Trie autocomplete, a thread-safe LRU query cache, snippet highlighting, and a containerized FastAPI serving layer.

---

## Architecture

Offline ingestion builds a compressed binary index on disk; online serving loads the index into memory in under 0.3 seconds and serves search and type-ahead queries concurrently.

```mermaid
flowchart LR
    subgraph Offline["Offline Indexing Pipeline"]
        A[JSONL / Wikimedia Stream] --> B[TextAnalyzer<br/>NFKD · Regex · LRU Stemmer]
        B --> C[InvertedIndex<br/>Packed array'I' Postings]
        C --> D[(MessagePack + Gzip<br/>.index.gz)]
    end

    subgraph Online["Online Serving Layer (FastAPI)"]
        D -->|0.29s Cold Load| E[SearchEngine Facade]
        Q[Client Query / Prefix] --> F[FastAPI + Pydantic<br/>X-Process-Time-Ms]
        F --> E
        E --> G[ThreadSafeLRUCache<br/>OrderedDict + RLock + TTL]
        G -->|Miss| H[BM25Ranker<br/>Lucene IDF + O-M log k Heap]
        H --> I[Snippet Highlighter<br/>O-m Sliding Window]
        G -->|Suggest Miss| J[PrefixTrie<br/>max_subtree_weight Pruning]
    end
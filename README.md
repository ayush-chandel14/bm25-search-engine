# BM25 Search & Retrieval Engine

[![CI](https://github.com/ayush-chandel14/bm25-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ayush-chandel14/bm25-search-engine/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A high-performance full-text search and retrieval engine built from scratch in pure Python (no Elasticsearch, Lucene, or Whoosh). Implements a compact fielded inverted index, Okapi BM25 / Robertson BM25F ranking with heap-based Top-K selection, Best-First pruned Prefix Trie autocomplete, a thread-safe LRU query cache, snippet highlighting, and a containerized FastAPI serving layer.

---

## Architecture

Offline ingestion builds a compressed binary index on disk; online serving loads the index into memory in under 0.3 seconds and serves search and type-ahead queries concurrently.

```mermaid
flowchart LR
    subgraph Offline["Offline Indexing Pipeline"]
        A[JSONL / Wikimedia Stream] --> B[TextAnalyzer<br/>NFKD · Regex · LRU Stemmer]
        B --> C[InvertedIndex v2<br/>Packed array'I' + Sparse Title Postings]
        C --> D[(MessagePack + Gzip<br/>.index.gz)]
    end

    subgraph Online["Online Serving Layer (FastAPI)"]
        D -->|0.29s Cold Load| E[SearchEngine Facade]
        Q[Client Query / Prefix] --> F[FastAPI + Pydantic<br/>X-Process-Time-Ms]
        F --> E
        E --> G[ThreadSafeLRUCache<br/>OrderedDict + RLock + TTL]
        G -->|Miss| H[BM25F Ranker<br/>Lucene IDF + O-M log k Heap]
        H --> I[Snippet Highlighter<br/>O-m Sliding Window]
        G -->|Suggest Miss| J[PrefixTrie<br/>max_subtree_weight Pruning]
    end
```

---

## Benchmarks (50,000 Wikipedia Articles)

Measured locally on Apple Silicon (Python 3.12) across 50,000 streamed Simple English Wikipedia articles (`141,287` unique stems, `2,827,065` postings, avg length `80.13` tokens) with 1,000 reproducible 1–3 term queries (`seed=42`, `top_k=10`).

| Metric | Verified Result |
| :--- | :--- |
| **Documents Indexed** | 50,000 (2,827,065 postings) |
| **Indexing Throughput** | **8,361 docs/sec** (5.98 s total) |
| **Index Heap RAM (Peak)** | **129.65 MB** (129.68 MB peak) |
| **Serialized Disk Size** | **20.52 MB** (1.79 s save · **0.29 s** cold load) |
| **BM25 Cold Latency (p50 / p95 / p99)** | **0.057 ms** / **0.622 ms** / **1.231 ms** |
| **BM25 Single-Thread Throughput** | **6,353 QPS** |
| **LRU Warm Query Latency** | **0.001–0.002 ms** (250x–770x speedup) |
| **Trie Autocomplete Latency** | **0.008–0.062 ms** (`161,909` terms, `433,269` nodes) |

---

## Engineering Design Decisions

* **Packed `array('I')` Postings (~8 bytes/posting):** Stores `(internal_doc_id, term_frequency)` in parallel unsigned 32-bit C arrays instead of Python tuples/objects (~100+ bytes each), cutting memory footprint by ~10x with near-zero peak allocation overhead (`129.65 MB` steady vs. `129.68 MB` peak).
* **Safe, Versioned MessagePack + Gzip Persistence:** Replaces `pickle` (arbitrary code execution risk) with `array.tobytes()` binary serialization, schema version checks (`v2`), endianness handling, and embedded `TextAnalyzer` settings to prevent index/query tokenization drift.
* **Fielded BM25F + Lucene Non-Negative IDF:** Normalizes `title` ($b_{\text{title}}=0.5, w_{\text{title}}=3.0$) and `body` ($b_{\text{body}}=0.75, w_{\text{body}}=1.0$) independently into a weighted pseudo-TF with single $k_1$ saturation via sparse `array('I')` title postings—moving exact title queries like `'python programming language'` and `'solar system'` to #1 while keeping $O(M \log k)$ `heapq.nlargest` retrieval.
* **Best-First Branch-and-Bound Prefix Trie:** Each `__slots__` Trie node stores `max_subtree_weight`, allowing `suggest()` to expand only the highest-weight branches with a max-heap—returning exact top-5 completions for single-letter prefixes (`"s"`) in **0.062 ms** without scanning tens of thousands of nodes.
* **Zipf-Aware Stemming & Bounded Thread-Safe Cache:** Caches deterministic suffix stemming (`@lru_cache(maxsize=50_000)`) and guards concurrent reads/writes with an `OrderedDict` + `RLock` + monotonic TTL cache that invalidates automatically on `POST /documents`.

---

## Quickstart

### 1. Local Setup & Tests

```bash
git clone https://github.com/ayush-chandel14/bm25-search-engine.git
cd bm25-search-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ruff check . && pytest -v
```

### 2. Stream Dataset & Reproduce Benchmarks

```bash
# Stream 50,000 clean Wikipedia articles directly from Wikimedia (constant RAM)
python benchmarks/download_dataset.py --limit 50000

# Build index, save data/benchmark.index.gz, and run latency/RAM benchmarks
python benchmarks/run_benchmarks.py --corpus data/wiki_50k.jsonl --queries 1000
```

### 3. Run the FastAPI Service

```bash
SEARCH_INDEX_PATH=data/benchmark.index.gz uvicorn search_engine.api:app --port 8000
```

Interactive OpenAPI docs are available at `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`.

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /search?q=quantum+mechanics&top_k=10` | BM25F ranked hits with `<mark>` highlighted snippets and cache status |
| `GET /suggest?prefix=quan&top_k=5` | Frequency-ranked Prefix Trie autocomplete suggestions |
| `POST /documents` | Runtime document ingestion (updates index & Trie, invalidates caches) |
| `GET /health` | Index, Trie, and LRU cache telemetry (`hit_rate`, `evictions`, `vocab_size`) |

### 4. Run with Docker

```bash
docker build -t bm25-search-engine:latest .
docker run --rm -p 8000:8000 -v "$(pwd)/data:/app/data:ro" bm25-search-engine:latest
```

---

## Project Layout

```text
src/search_engine/
├── analyzer.py   # Unicode NFKD folding, regex tokenization, LRU-cached stemmer
├── index.py      # Compact array('I') fielded inverted index & MessagePack+Gzip I/O
├── ranker.py     # Okapi BM25 & Robertson BM25F scorer with O(M log k) Top-K heap
├── trie.py       # Prefix Trie with max_subtree_weight Best-First pruning
├── cache.py      # Thread-safe bounded LRU cache with monotonic TTL & telemetry
├── snippets.py   # O(m) sliding-window query-focused snippet highlighter
├── engine.py     # Thread-safe SearchEngine facade coordinating all layers
├── corpus.py     # Streaming JSONL reader/writer
└── api.py        # FastAPI endpoints, Pydantic models & latency middleware
```

## Planned Next Improvements

* **Block-Max WAND Pruning:** Skip postings blocks whose upper-bound score cannot beat the current $k$-th heap threshold on high-frequency multi-term queries.
* **Soft Deletes & Compaction:** In-memory tombstone bitset for $O(1)$ deletes paired with background segment merging.
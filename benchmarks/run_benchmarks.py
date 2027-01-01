"""Benchmark indexing throughput, peak RAM, persistence, and BM25 query latency."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
import tracemalloc
from pathlib import Path

from search_engine.corpus import iter_jsonl_documents
from search_engine.index import InvertedIndex
from search_engine.ranker import BM25Ranker


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute the p-th percentile (0..100) via linear interpolation."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def build_query_workload(index: InvertedIndex, *, num_queries: int, seed: int) -> list[str]:
    """Generate a reproducible mix of 1-, 2-, and 3-term queries from indexed titles."""
    rng = random.Random(seed)
    num_docs = index.num_docs
    queries: list[str] = []

    while len(queries) < num_queries:
        doc = index.get_document(rng.randrange(num_docs))
        tokens = [
            tok for tok in index.analyzer.tokenize(doc.title) if tok not in index.analyzer.stopwords
        ]
        if not tokens:
            continue
        target_len = rng.choices([1, 2, 3], weights=[0.25, 0.50, 0.25], k=1)[0]
        if len(tokens) >= target_len:
            chosen = tokens[:target_len]
        else:
            extra_doc = index.get_document(rng.randrange(num_docs))
            extra_tokens = [
                tok
                for tok in index.analyzer.tokenize(extra_doc.title)
                if tok not in index.analyzer.stopwords
            ]
            chosen = (tokens + extra_tokens)[:target_len]
        queries.append(" ".join(chosen))

    return queries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/wiki_50k.jsonl"),
        help="Path to JSONL corpus (default: data/wiki_50k.jsonl)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on documents loaded from the corpus",
    )
    parser.add_argument(
        "--index-out",
        type=Path,
        default=Path("data/benchmark.index.gz"),
        help="Path to save and reload the benchmark index",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=1_000,
        help="Number of timed queries to execute (default: 1000)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-K results per query (default: 10)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for query generation")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to dump raw benchmark metrics as JSON",
    )
    parser.add_argument(
        "--title-weight",
        type=float,
        default=3.0,
        help="BM25F title field weight (use 1.0 with --b-title 0.75 for classic BM25)",
    )
    parser.add_argument(
        "--b-title",
        type=float,
        default=0.5,
        help="BM25F title length normalization parameter (default: 0.5)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.corpus.exists():
        raise SystemExit(
            f"Corpus not found at {args.corpus}. Run: python benchmarks/download_dataset.py"
        )

    # 1. Indexing + peak memory measurement
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()

    index = InvertedIndex()
    index.add_documents(iter_jsonl_documents(args.corpus, limit=args.limit))

    index_seconds = time.perf_counter() - t0
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stats = index.stats()
    docs_per_sec = stats["num_docs"] / index_seconds

    # 2. Persistence (save + cold-start reload)
    t_save = time.perf_counter()
    index.save(args.index_out)
    save_seconds = time.perf_counter() - t_save
    disk_mb = args.index_out.stat().st_size / (1024 * 1024)

    t_load = time.perf_counter()
    reloaded = InvertedIndex.load(args.index_out)
    load_seconds = time.perf_counter() - t_load
    assert reloaded.num_docs == index.num_docs

    # 3. Query latency benchmark (tracemalloc stopped for true latency)
    ranker = BM25Ranker(
        reloaded,
        title_weight=args.title_weight,
        b_title=args.b_title,
    )
    workload = build_query_workload(reloaded, num_queries=args.queries, seed=args.seed)

    # Warmup pass (populates stemmer cache & interpreter paths)
    for q in workload[: min(50, len(workload))]:
        ranker.search(q, top_k=args.top_k)

    latencies_ms: list[float] = []
    t_q_start = time.perf_counter()
    for q in workload:
        q0 = time.perf_counter_ns()
        ranker.search(q, top_k=args.top_k)
        latencies_ms.append((time.perf_counter_ns() - q0) / 1_000_000.0)
    total_q_seconds = time.perf_counter() - t_q_start

    latencies_ms.sort()
    metrics = {
        "corpus": str(args.corpus),
        "num_docs": stats["num_docs"],
        "vocab_size": stats["vocab_size"],
        "total_tokens": stats["total_tokens"],
        "avg_doc_length": round(float(stats["avg_doc_length"]), 2),
        "total_postings": stats["total_postings"],
        "index_seconds": round(index_seconds, 2),
        "docs_per_sec": round(docs_per_sec, 1),
        "index_ram_mb": round(current_bytes / (1024 * 1024), 2),
        "peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
        "save_seconds": round(save_seconds, 2),
        "disk_size_mb": round(disk_mb, 2),
        "load_seconds": round(load_seconds, 2),
        "num_queries": len(workload),
        "top_k": args.top_k,
        "qps": round(len(workload) / total_q_seconds, 1),
        "latency_mean_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "latency_p50_ms": round(percentile(latencies_ms, 50), 3),
        "latency_p95_ms": round(percentile(latencies_ms, 95), 3),
        "latency_p99_ms": round(percentile(latencies_ms, 99), 3),
        "latency_max_ms": round(latencies_ms[-1], 3),
    }

    print("\n=== BM25 Search Engine Benchmark v1 ===")
    print(f"Documents indexed : {metrics['num_docs']:,}")
    print(f"Vocabulary size   : {metrics['vocab_size']:,} unique stems")
    print(f"Total postings    : {metrics['total_postings']:,}")
    print(f"Avg doc length    : {metrics['avg_doc_length']} tokens")
    print(
        f"Indexing time     : {metrics['index_seconds']} s "
        f"({metrics['docs_per_sec']:,.1f} docs/sec)"
    )
    print(f"Index heap RAM    : {metrics['index_ram_mb']} MB (peak: {metrics['peak_ram_mb']} MB)")
    print(
        f"Serialized size   : {metrics['disk_size_mb']} MB "
        f"(save: {metrics['save_seconds']} s, load: {metrics['load_seconds']} s)"
    )
    print(
        f"Query latency     : mean={metrics['latency_mean_ms']} ms | "
        f"p50={metrics['latency_p50_ms']} ms | "
        f"p95={metrics['latency_p95_ms']} ms | "
        f"p99={metrics['latency_p99_ms']} ms | "
        f"max={metrics['latency_max_ms']} ms"
    )
    print(f"Throughput        : {metrics['qps']:,.1f} queries/sec (top_k={args.top_k})")

    print("\n=== Sample Query Sanity Check ===")
    for sample_q in ("quantum mechanics", "python programming language", "solar system"):
        hits = ranker.search(sample_q, top_k=3)
        top_titles = ", ".join(f"{h.document.title!r} ({h.score:.2f})" for h in hits)
        print(f"  {sample_q!r:30s} -> {top_titles or 'no hits'}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved metrics JSON to {args.json_out}")


if __name__ == "__main__":
    main()

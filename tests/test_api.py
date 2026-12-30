from pathlib import Path

from fastapi.testclient import TestClient

from search_engine.api import create_app
from search_engine.engine import SearchEngine
from search_engine.index import Document, InvertedIndex


def _build_test_engine() -> SearchEngine:
    engine = SearchEngine(cache_capacity=32)
    engine.add_documents(
        [
            Document(
                doc_id="d1",
                title="Quantum Mechanics",
                body="Quantum mechanics explains physics at atomic scales.",
            ),
            Document(
                doc_id="d2",
                title="Quasar Astronomy",
                body="A quasar is an extremely luminous active galactic nucleus.",
            ),
        ]
    )
    return engine


def test_health_endpoint_and_latency_header() -> None:
    app = create_app(engine=_build_test_engine())
    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    assert "x-process-time-ms" in resp.headers
    body = resp.json()
    assert body["status"] == "ok"
    assert body["index"]["num_docs"] == 2
    assert body["trie"]["num_terms"] > 0


def test_search_endpoint_cold_warm_and_validation() -> None:
    app = create_app(engine=_build_test_engine())
    with TestClient(app) as client:
        cold = client.get("/search", params={"q": "quantum physics", "top_k": 5})
        assert cold.status_code == 200
        cold_data = cold.json()
        assert cold_data["cached"] is False
        assert cold_data["total_hits"] == 1
        assert cold_data["hits"][0]["doc_id"] == "d1"
        assert "<mark>Quantum</mark>" in cold_data["hits"][0]["snippet"]

        warm = client.get("/search", params={"q": "QUANTUM physics", "top_k": 5})
        assert warm.status_code == 200
        assert warm.json()["cached"] is True

        assert client.get("/search", params={"q": ""}).status_code == 422
        assert client.get("/search", params={"q": "quantum", "top_k": 0}).status_code == 422
        assert client.get("/search", params={"q": "quantum", "top_k": 100}).status_code == 422


def test_suggest_endpoint() -> None:
    app = create_app(engine=_build_test_engine())
    with TestClient(app) as client:
        resp = client.get("/suggest", params={"prefix": "qua", "top_k": 2})
        assert resp.status_code == 200
        terms = [item["term"] for item in resp.json()["suggestions"]]
        assert terms == ["quantum", "quasar"]

        assert client.get("/suggest", params={"prefix": ""}).status_code == 422


def test_ingest_document_invalidates_cache_and_rejects_duplicates() -> None:
    app = create_app(engine=_build_test_engine())
    with TestClient(app) as client:
        first = client.get("/search", params={"q": "rust"})
        assert first.json()["total_hits"] == 0

        created = client.post(
            "/documents",
            json={
                "doc_id": "d3",
                "title": "Rust Systems Programming",
                "body": "Rust guarantees memory safety without garbage collection.",
            },
        )
        assert created.status_code == 201
        assert created.json()["total_docs"] == 3

        second = client.get("/search", params={"q": "rust"})
        assert second.json()["cached"] is False
        assert second.json()["hits"][0]["doc_id"] == "d3"

        dup = client.post(
            "/documents",
            json={"doc_id": "d3", "title": "Duplicate", "body": "Should fail"},
        )
        assert dup.status_code == 409


def test_lifespan_loads_persisted_index_file(tmp_path: Path) -> None:
    index = InvertedIndex()
    index.add_document(Document(doc_id="p1", title="BM25 Guide", body="Fast search ranking"))
    index_file = tmp_path / "api.index.gz"
    index.save(index_file)

    app = create_app(index_path=index_file)
    with TestClient(app) as client:
        resp = client.get("/search", params={"q": "bm25"})
        assert resp.status_code == 200
        assert resp.json()["hits"][0]["doc_id"] == "p1"

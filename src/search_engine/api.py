"""FastAPI HTTP serving layer for the BM25 search engine."""

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field

from search_engine.engine import SearchEngine
from search_engine.index import Document


class DocumentIn(BaseModel):
    """Payload for indexing a new document at runtime."""

    doc_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    body: str = Field(default="")


class IngestResponseOut(BaseModel):
    """Confirmation returned after indexing a document."""

    doc_id: str
    internal_id: int
    total_docs: int


class SearchHitOut(BaseModel):
    """Single ranked document hit with highlighted snippet."""

    doc_id: str
    title: str
    snippet: str
    score: float


class SearchResponseOut(BaseModel):
    """Response schema for GET /search."""

    query: str
    total_hits: int
    took_ms: float
    cached: bool
    hits: list[SearchHitOut]


class SuggestionOut(BaseModel):
    """Single autocomplete suggestion."""

    term: str
    weight: int


class SuggestResponseOut(BaseModel):
    """Response schema for GET /suggest."""

    prefix: str
    took_ms: float
    suggestions: list[SuggestionOut]


class HealthResponseOut(BaseModel):
    """Service health and telemetry response for GET /health."""

    status: str
    index: dict[str, Any]
    trie: dict[str, int]
    search_cache: dict[str, Any]
    suggest_cache: dict[str, Any]


def _get_engine(request: Request) -> SearchEngine:
    return request.app.state.engine


EngineDep = Annotated[SearchEngine, Depends(_get_engine)]


def create_app(
    engine: SearchEngine | None = None,
    *,
    index_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application backed by SearchEngine."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            app.state.engine = engine
        else:
            raw_path = index_path if index_path is not None else os.getenv("SEARCH_INDEX_PATH")
            if raw_path and Path(raw_path).exists():
                app.state.engine = SearchEngine.from_index_file(raw_path)
            else:
                app.state.engine = SearchEngine()
        yield

    app = FastAPI(
        title="BM25 Search & Retrieval Engine",
        version="0.1.0",
        description=(
            "High-performance BM25 search, snippet highlighting, and Trie autocomplete API."
        ),
        lifespan=lifespan,
    )

    if engine is not None:
        app.state.engine = engine

    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next: Any) -> Response:
        t0 = time.perf_counter_ns()
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        return response

    @app.get("/health", response_model=HealthResponseOut, tags=["system"])
    def health(eng: EngineDep) -> HealthResponseOut:
        stats = eng.stats()
        return HealthResponseOut(
            status="ok",
            index=stats["index"],
            trie=stats["trie"],
            search_cache=stats["search_cache"],
            suggest_cache=stats["suggest_cache"],
        )

    @app.get("/search", response_model=SearchResponseOut, tags=["search"])
    def search(
        eng: EngineDep,
        q: Annotated[str, Query(min_length=1, max_length=500, description="Search query text")],
        top_k: Annotated[int, Query(ge=1, le=50, description="Maximum results to return")] = 10,
        use_cache: Annotated[bool, Query(description="Use bounded LRU query cache")] = True,
    ) -> SearchResponseOut:
        result = eng.search(q, top_k=top_k, use_cache=use_cache)
        return SearchResponseOut(
            query=result.query,
            total_hits=len(result.hits),
            took_ms=round(result.took_ms, 4),
            cached=result.cached,
            hits=[
                SearchHitOut(
                    doc_id=hit.doc_id,
                    title=hit.title,
                    snippet=hit.snippet,
                    score=hit.score,
                )
                for hit in result.hits
            ],
        )

    @app.get("/suggest", response_model=SuggestResponseOut, tags=["search"])
    def suggest(
        eng: EngineDep,
        prefix: Annotated[str, Query(min_length=1, max_length=100, description="Prefix to match")],
        top_k: Annotated[int, Query(ge=1, le=20, description="Maximum suggestions")] = 5,
        use_cache: Annotated[bool, Query(description="Use bounded LRU suggestion cache")] = True,
    ) -> SuggestResponseOut:
        t0 = time.perf_counter_ns()
        suggestions = eng.suggest(prefix, top_k=top_k, use_cache=use_cache)
        took_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return SuggestResponseOut(
            prefix=prefix,
            took_ms=round(took_ms, 4),
            suggestions=[SuggestionOut(term=s.term, weight=s.weight) for s in suggestions],
        )

    @app.post(
        "/documents",
        response_model=IngestResponseOut,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    def ingest_document(payload: DocumentIn, eng: EngineDep) -> IngestResponseOut:
        doc = Document(doc_id=payload.doc_id, title=payload.title, body=payload.body)
        try:
            internal_id = eng.add_document(doc)
        except ValueError as exc:
            code = (
                status.HTTP_409_CONFLICT if "Duplicate" in str(exc) else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(status_code=code, detail=str(exc)) from exc

        return IngestResponseOut(
            doc_id=doc.doc_id,
            internal_id=internal_id,
            total_docs=eng.index.num_docs,
        )

    return app


app = create_app()

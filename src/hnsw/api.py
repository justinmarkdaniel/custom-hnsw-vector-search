"""HTTP wrapper around a single in-process index.

Run with ``uvicorn hnsw.api:app``. The index lives in memory and is lost on restart; this is
a demonstration surface for the algorithm, not a database.
"""

from __future__ import annotations

import threading

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from hnsw.distance import Metric
from hnsw.index import DimensionMismatchError, DuplicateIdError, HNSWIndex

_UNPROCESSABLE = 422  # Starlette renamed this constant between versions; the code is stable.


class VectorIn(BaseModel):
    id: int
    vector: list[float]


class SearchRequest(BaseModel):
    vector: list[float]
    k: int = Field(default=10, ge=1, le=1000)
    ef: int | None = Field(default=None, ge=1, le=10_000)


class Neighbour(BaseModel):
    id: int
    distance: float


class SearchResponse(BaseModel):
    results: list[Neighbour]


class IndexStatus(BaseModel):
    size: int
    dimension: int
    metric: Metric
    max_level: int


def create_app(index: HNSWIndex) -> FastAPI:
    app = FastAPI(title="HNSW vector search")
    # FastAPI runs sync endpoints on a thread pool. The graph is mutated in place during
    # inserts, so reads and writes share one lock.
    lock = threading.Lock()

    @app.post("/vectors", status_code=status.HTTP_201_CREATED)
    def add_vector(item: VectorIn) -> VectorIn:
        try:
            with lock:
                index.add(item.id, item.vector)
        except DuplicateIdError as error:
            raise HTTPException(
                status.HTTP_409_CONFLICT, f"id {item.id} already indexed"
            ) from error
        except (DimensionMismatchError, ValueError) as error:
            raise HTTPException(_UNPROCESSABLE, str(error)) from error
        return item

    @app.post("/search")
    def search(request: SearchRequest) -> SearchResponse:
        try:
            with lock:
                found = index.search(request.vector, k=request.k, ef=request.ef)
        except (DimensionMismatchError, ValueError) as error:
            raise HTTPException(_UNPROCESSABLE, str(error)) from error
        return SearchResponse(results=[Neighbour(id=r.id, distance=r.distance) for r in found])

    @app.get("/status")
    def get_status() -> IndexStatus:
        with lock:
            return IndexStatus(
                size=len(index),
                dimension=index.dimension,
                metric=index.metric,
                max_level=index.max_level,
            )

    return app


app = create_app(HNSWIndex(dimension=128))

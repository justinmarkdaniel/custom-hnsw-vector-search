"""Recall/latency benchmark: HNSW against exact (vectorised NumPy) search.

    python benchmarks/benchmark.py --n 10000 --dim 64

Prints build time, then one row per ``ef`` value: recall@k and median / p95 query latency
for HNSW, alongside the latency of an exact brute-force scan over the same data.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hnsw import HNSWIndex

Matrix = NDArray[np.float32]


@dataclass(frozen=True)
class Row:
    ef: int
    recall: float
    p50_ms: float
    p95_ms: float


def unit_vectors(n: int, dim: int, rng: np.random.Generator) -> Matrix:
    data = rng.standard_normal((n, dim)).astype(np.float32)
    return data / np.linalg.norm(data, axis=1, keepdims=True)


def exact_top_k(data: Matrix, query: NDArray[np.float32], k: int) -> NDArray[np.intp]:
    distances = 1.0 - data @ query
    top = np.argpartition(distances, k)[:k]
    return top[np.argsort(distances[top])]


def time_queries(fn: Callable[[NDArray[np.float32]], object], queries: Matrix) -> list[float]:
    timings = []
    for query in queries:
        start = time.perf_counter()
        fn(query)
        timings.append((time.perf_counter() - start) * 1000)
    return timings


def p95(values: Sequence[float]) -> float:
    return statistics.quantiles(values, n=20)[-1]


def run(
    n: int,
    dim: int,
    n_queries: int,
    k: int,
    m: int,
    ef_construction: int,
    ef_values: Sequence[int],
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    data, queries = unit_vectors(n, dim, rng), unit_vectors(n_queries, dim, rng)

    index = HNSWIndex(dimension=dim, m=m, ef_construction=ef_construction, seed=seed)
    start = time.perf_counter()
    for i, vector in enumerate(data):
        index.add(i, vector)
    build_s = time.perf_counter() - start

    truth = [set(exact_top_k(data, q, k).tolist()) for q in queries]
    exact_ms = time_queries(lambda q: exact_top_k(data, q, k), queries)

    rows = []
    for ef in ef_values:
        found = [{r.id for r in index.search(q, k, ef=ef)} for q in queries]
        recall = sum(len(f & t) for f, t in zip(found, truth, strict=True)) / (k * n_queries)
        timings = time_queries(lambda q, ef=ef: index.search(q, k, ef=ef), queries)
        rows.append(Row(ef, recall, statistics.median(timings), p95(timings)))

    print(f"n={n} dim={dim} k={k} M={m} ef_construction={ef_construction} queries={n_queries}")
    print(
        f"build: {build_s:.1f}s ({build_s / n * 1000:.2f} ms/vector), top layer {index.max_level}"
    )
    print(
        f"exact search (NumPy): p50 {statistics.median(exact_ms):.3f} ms, "
        f"p95 {p95(exact_ms):.3f} ms\n"
    )
    print(f"| ef | recall@{k} | p50 (ms) | p95 (ms) |")
    print("|---:|---:|---:|---:|")
    for row in rows:
        print(f"| {row.ef} | {row.recall:.3f} | {row.p50_ms:.3f} | {row.p95_ms:.3f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef", type=int, nargs="+", default=[10, 20, 50, 100, 200])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.n, args.dim, args.queries, args.k, args.m, args.ef_construction, args.ef, args.seed)


if __name__ == "__main__":
    main()

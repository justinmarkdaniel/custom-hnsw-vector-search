# HNSW from scratch

A readable implementation of Hierarchical Navigable Small World graphs
([Malkov & Yashunin, 2016](https://arxiv.org/abs/1603.09320)), the approximate
nearest-neighbour index behind FAISS's `IndexHNSW`, hnswlib, pgvector, Qdrant and Weaviate.
It's pure Python + NumPy, with a recall/latency benchmark against exact search and a small
FastAPI wrapper.

The goal is clarity, not speed. Comments name the paper's algorithms, the graph is plain
lists, and every design choice is visible. Use hnswlib or FAISS in production.

## What's implemented

| Paper | Here |
|---|---|
| Alg. 1, insert | `HNSWIndex.add`: random level with `mL = 1/ln(M)`, greedy descent, then linking on each layer |
| Alg. 2, search a layer | `_search_layer`: best-first search with an `ef`-bounded result heap |
| Alg. 4, neighbour heuristic | `_select_neighbours`: skips candidates already covered by a closer selected neighbour, then back-fills (`keepPrunedConnections`) |
| Alg. 5, k-NN search | `HNSWIndex.search`, with `ef` adjustable per query |

Also included: `M_max0 = 2M` on layer 0, back-link pruning with the same heuristic,
cosine / L2 / inner-product metrics (cosine vectors are normalised once on insert, so each
distance is one dot product), vectorised distance to each batch of neighbours, seeded level
assignment for reproducible builds, and typed errors for duplicate ids and wrong
dimensions. Deletion is not implemented.

## Usage

```python
from hnsw import HNSWIndex

index = HNSWIndex(dimension=384, metric="cosine", m=16, ef_construction=200, seed=0)
for doc_id, embedding in embeddings:
    index.add(doc_id, embedding)

for hit in index.search(query_embedding, k=10, ef=100):
    print(hit.id, hit.distance)
```

HTTP wrapper (in-memory, for experimenting):

```bash
pip install -e ".[api]"
uvicorn hnsw.api:app
curl -X POST localhost:8000/vectors -H 'content-type: application/json' \
     -d '{"id": 1, "vector": [0.1, 0.2, ...]}'
curl -X POST localhost:8000/search  -H 'content-type: application/json' \
     -d '{"vector": [0.1, 0.2, ...], "k": 5}'
```

## Benchmark

```bash
python benchmarks/benchmark.py --n 10000 --dim 64
```

The data is uniformly random unit vectors: 64 dimensions, `k=10`, `M=16`,
`ef_construction=200`, 200 queries, on an Apple M1 laptop (Python 3.14). "Exact" is a vectorised
NumPy scan (one matrix-vector product plus `argpartition`), which is the honest baseline. A
Python loop would make HNSW look far better than it is.

**n = 10,000** (build 24 s), exact search p50 **0.11 ms**:

| ef | recall@10 | p50 (ms) | p95 (ms) |
|---:|---:|---:|---:|
| 10 | 0.347 | 0.17 | 0.21 |
| 20 | 0.528 | 0.26 | 0.32 |
| 50 | 0.788 | 0.52 | 0.59 |
| 100 | 0.911 | 0.92 | 0.99 |
| 200 | 0.983 | 1.66 | 1.83 |

**n = 50,000** (build 143 s), exact search p50 **0.70 ms**:

| ef | recall@10 | p50 (ms) | p95 (ms) |
|---:|---:|---:|---:|
| 50 | 0.530 | 0.63 | 0.74 |
| 100 | 0.730 | 1.10 | 1.21 |
| 200 | 0.891 | 2.03 | 2.15 |

How to read this:

- **`ef` is the recall/latency dial.** Latency grows roughly linearly with `ef`, and recall
  saturates.
- **Exact search scales with n and HNSW mostly doesn't.** From 10k to 50k vectors the exact
  scan got 6× slower (0.11 → 0.70 ms). HNSW at `ef=50` went from 0.52 to 0.63 ms.
- **At these sizes, NumPy brute force wins.** One BLAS matrix-vector product beats
  interpreted Python graph traversal. At the `ef` needed for ~0.9 recall, extrapolating the
  linear growth of exact search puts the crossover at a few hundred thousand vectors for this
  implementation. Compiled implementations such as hnswlib are typically one to two orders of
  magnitude faster per query, which moves it far lower. For a few thousand vectors, skip the
  index.
- **Uniform random data is the hard case.** It has no cluster structure, so the intrinsic
  dimension equals the full 64 and recall at fixed `ef` falls as n grows. Real embeddings
  have far lower intrinsic dimension, so expect better recall at the same `ef` on real data.
  Raise `ef` (or `M`) as the index grows.

## Development

```bash
pip install -e ".[dev,api]"
pytest          # recall vs. exact search, graph invariants, validation, API
ruff check . && mypy
```

The tests check behaviour that matters for a graph index. They assert recall@10 ≥ 0.95
against brute force, that higher `ef` never lowers recall, that every vector finds itself,
that degree limits and no-self-loop invariants hold, that the entry point sits on the top
layer, and that seeded builds are deterministic.

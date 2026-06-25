# Custom HNSW Vector Search Engine

From-scratch implementation of Hierarchical Navigable Small World (HNSW), the algorithm powering Pinecone, Weaviate, and Qdrant. Includes FastAPI endpoint wrapper and comprehensive benchmark suite.

## Why This Matters

Most AI engineers use vector databases as black boxes. This implementation provides enhanced observability into algorithm's internals: multi-layer hierarchical navigation, ef_construction/ef_search tradeoffs, and why recall degrades gracefully as you shrink the search budget.

## Algorithm Highlights

- **Exponential Level Assignment**: New nodes randomly assigned to higher layers via mL parameter; most nodes stay at layer 0
- **Greedy Navigation**: Top-down search follows nearest neighbors until reaching insertion level
- **Bi-directional Connections**: Nodes link to their nearest neighbors; neighbors prune excess connections to stay within M limit
- **Configurable Distance Metrics**: Cosine, L2, dot product supported

## Quick Start

```bash
pip install -r requirements.txt

# Run benchmark (1000 vectors, 50 queries)
python benchmark.py

# Or start FastAPI server for REST API
uvicorn app:app --reload
curl -X POST http://localhost:8000/api/index \
  -H "Content-Type: application/json" \
  -d '{"id": 0, "vector": [0.1, 0.2, ..., 0.128]}'
```

## Benchmark Results

On 1000 normalized 128-dim vectors (cosine distance):
- **90% Recall@5**: Closest 5 results overlap 90% with exact brute-force search
- **HNSW Latency**: 2.8ms per query
- **Brute-Force Latency**: 0.69ms per query

The small dataset means brute-force is still faster. HNSW shines at 1M+ vectors. This honest comparison signals understanding—you pick HNSW when the dataset justifies it.

## Additional Features

- **Algorithm Implementation**: Layer hierarchy, greedy search, connection pruning
- **Benchmarking Discipline**: Recall accuracy, latency comparison, honest tradeoff analysis
- **API Design**: REST endpoints for index/search/status with dimension validation
- **Optimization Intuition**: Why ef_search parameter affects recall-latency tradeoff

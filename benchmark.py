import numpy as np
import time
from hnsw import HNSWIndex

def run_benchmark():
    num_vectors = 1000
    dimension = 128
    k = 5
    num_queries = 50

    print("====================================================")
    print("      CUSTOM HNSW VECTOR SEARCH ENGINE BENCHMARK      ")
    print("====================================================")
    print(f"Dataset Size: {num_vectors} vectors of {dimension} dimensions")
    print(f"Search K: {k}")
    print(f"Num Test Queries: {num_queries}")
    print("----------------------------------------------------")

    # Generate synthetic random vector database
    np.random.seed(42)
    data = np.random.randn(num_vectors, dimension).astype(np.float32)
    # Normalize for cosine similarity calculation convenience
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    data = data / norms

    # Instantiate our Custom HNSW index
    index = HNSWIndex(dimension=dimension, metric="cosine", M=16, ef_construction=64, ef_search=32)

    # 1. Measure Build/Insertion Latency
    print("Building HNSW Graph...")
    t0 = time.time()
    for i in range(num_vectors):
        index.insert(i, data[i])
    build_time = time.time() - t0
    print(f"HNSW Build Finished in {build_time:.4f} seconds ({build_time/num_vectors*1000:.3f} ms per vector)")
    print(f"Max Level Reached: {index.max_level}")
    print("----------------------------------------------------")

    # Generate search query vectors
    queries = np.random.randn(num_queries, dimension).astype(np.float32)
    q_norms = np.linalg.norm(queries, axis=1, keepdims=True)
    q_norms[q_norms == 0] = 1.0
    queries = queries / q_norms

    # 2. Benchmark HNSW Search
    print("Running queries on HNSW...")
    hnsw_results = []
    t_hnsw_start = time.time()
    for q in queries:
        res = index.search_knn(q, k=k)
        hnsw_results.append([node_id for node_id, _ in res])
    hnsw_latency = (time.time() - t_hnsw_start) / num_queries * 1000
    print(f"Average HNSW Search Latency: {hnsw_latency:.3f} ms per query")

    # 3. Benchmark Brute Force (Linear Scan)
    print("Running queries via exact Brute-Force (Linear Scan)...")
    exact_results = []
    t_bf_start = time.time()
    for q in queries:
        # Distance calculation over all vectors in database
        dists = []
        for i in range(num_vectors):
            # Cosine distance
            dist = 1.0 - float(np.dot(q, data[i]))
            dists.append((dist, i))
        # Sort and take top k
        dists.sort()
        exact_results.append([idx for _, idx in dists[:k]])
    bf_latency = (time.time() - t_bf_start) / num_queries * 1000
    print(f"Average Brute-Force Latency: {bf_latency:.3f} ms per query")
    print("----------------------------------------------------")

    # 4. Recall Evaluation
    # Recall = (count of overlapping elements in HNSW & Exact results) / k
    total_recall = 0.0
    for h_res, e_res in zip(hnsw_results, exact_results):
        overlap = set(h_res).intersection(set(e_res))
        total_recall += len(overlap) / k
    avg_recall = total_recall / num_queries
    
    speedup = bf_latency / hnsw_latency if hnsw_latency > 0 else float('inf')

    print("                    RESULTS SUMMARY                  ")
    print("----------------------------------------------------")
    print(f"Recall@K Accuracy  : {avg_recall*100:.2f}%")
    print(f"HNSW Latency       : {hnsw_latency:.3f} ms")
    print(f"Brute-Force Latency: {bf_latency:.3f} ms")
    print(f"Search Speedup     : {speedup:.2f}x faster")
    print("====================================================")

if __name__ == "__main__":
    run_benchmark()

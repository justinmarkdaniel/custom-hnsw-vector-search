from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Tuple, Dict, Any
import numpy as np
from hnsw import HNSWIndex

app = FastAPI(title="Custom HNSW Vector Search Engine")

# Initialize index for 128-dimensional vectors (standard for small models)
# We use Cosine distance as default
index = HNSWIndex(dimension=128, metric="cosine", M=16, ef_construction=64, ef_search=32)

class VectorItem(BaseModel):
    id: int
    vector: List[float]

class QueryItem(BaseModel):
    vector: List[float]
    k: int = 5

@app.post("/api/index")
def insert_vector(item: VectorItem):
    if len(item.vector) != index.dimension:
        raise HTTPException(
            status_code=400, 
            detail=f"Dimension mismatch. Expected {index.dimension}, got {len(item.vector)}"
        )
    try:
        index.insert(item.id, np.array(item.vector, dtype=np.float32))
        return {"status": "inserted", "id": item.id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
def search(query: QueryItem):
    if len(query.vector) != index.dimension:
        raise HTTPException(
            status_code=400, 
            detail=f"Dimension mismatch. Expected {index.dimension}, got {len(query.vector)}"
        )
    if index.enter_node is None:
        return {"results": []}
    
    results = index.search_knn(np.array(query.vector, dtype=np.float32), k=query.k)
    return {
        "results": [{"id": node_id, "distance": round(dist, 5)} for node_id, dist in results]
    }

@app.get("/api/status")
def get_status():
    return {
        "num_elements": len(index.vectors),
        "max_level": index.max_level,
        "entry_node": index.enter_node,
        "metric": index.metric,
        "dimension": index.dimension
    }

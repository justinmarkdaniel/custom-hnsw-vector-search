import numpy as np
import heapq
from typing import List, Dict, Set, Tuple, Optional

class HNSWIndex:
    def __init__(self, dimension: int, metric: str = "cosine", M: int = 16, ef_construction: int = 64, ef_search: int = 32):
        """
        Hierarchical Navigable Small World (HNSW) Vector Index.
        
        Args:
            dimension: Dimensionality of vectors.
            metric: 'cosine' or 'l2' or 'dot_product'.
            M: Max number of outgoing connections per node in a layer.
            ef_construction: Size of the dynamic candidate list during construction.
            ef_search: Size of the dynamic candidate list during search.
        """
        self.dimension = dimension
        self.metric = metric.lower()
        self.M = M
        self.M0 = 2 * M  # Max connections for layer 0
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        
        # mL parameter determines exponential decay of level distribution
        self.mL = 1.0 / np.log(M)
        
        # Graph representation: list of layers (from 0 up).
        # Each layer is a dict mapping node_id -> set of neighbor node_ids.
        self.layers: List[Dict[int, Set[int]]] = []
        
        # Vectors mapping node_id -> numpy array
        self.vectors: Dict[int, np.ndarray] = {}
        
        # Entry point node ID and the highest level of the graph
        self.enter_node: Optional[int] = None
        self.max_level: int = -1

    def _distance(self, u: np.ndarray, v: np.ndarray) -> float:
        """Calculate distance between two vectors based on chosen metric."""
        if self.metric == "cosine":
            norm_u = np.linalg.norm(u)
            norm_v = np.linalg.norm(v)
            if norm_u == 0 or norm_v == 0:
                return 1.0
            return 1.0 - float(np.dot(u, v) / (norm_u * norm_v))
        elif self.metric == "dot_product":
            return -float(np.dot(u, v))  # Negative dot product to minimize
        elif self.metric == "l2":
            return float(np.linalg.norm(u - v))
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def _search_layer(self, query: np.ndarray, enter_points: List[int], ef: int, level: int) -> List[Tuple[float, int]]:
        """
        Search a single layer for nearest neighbors using a greedy search with a candidate pool.
        """
        visited = set(enter_points)
        
        # Max-heap for keeping track of the ef closest elements found so far
        # Stored as (-dist, node_id) so the farthest of the closest elements is at the top
        v_results: List[Tuple[float, int]] = []
        
        # Min-heap for candidates to visit next, stored as (dist, node_id)
        candidates: List[Tuple[float, int]] = []
        
        for ep in enter_points:
            dist = self._distance(query, self.vectors[ep])
            heapq.heappush(v_results, (-dist, ep))
            heapq.heappush(candidates, (dist, ep))
            
        while candidates:
            c_dist, c_id = heapq.heappop(candidates)
            
            # If the candidate is further than the worst result in our result pool, we can stop
            worst_dist = -v_results[0][0]
            if c_dist > worst_dist:
                break
                
            neighbors = self.layers[level].get(c_id, set())
            for neighbor in neighbors:
                if neighbor not in visited:
                    visited.add(neighbor)
                    
                    n_dist = self._distance(query, self.vectors[neighbor])
                    worst_dist = -v_results[0][0]
                    
                    if n_dist < worst_dist or len(v_results) < ef:
                        heapq.heappush(candidates, (n_dist, neighbor))
                        heapq.heappush(v_results, (-n_dist, neighbor))
                        
                        if len(v_results) > ef:
                            heapq.heappop(v_results)
                            
        # Return sorted elements (dist, node_id)
        return sorted([(-dist, node_id) for dist, node_id in v_results])

    def insert(self, node_id: int, vector: np.ndarray):
        """Insert a vector into the HNSW graph."""
        vector = np.array(vector, dtype=np.float32)
        self.vectors[node_id] = vector
        
        # Choose a random level for the new node (exponential decay distribution)
        level = int(np.floor(-np.log(np.random.uniform(0, 1)) * self.mL))
        
        if self.enter_node is None:
            # First node in index
            self.enter_node = node_id
            self.max_level = level
            self.layers = [{} for _ in range(level + 1)]
            for l in range(level + 1):
                self.layers[l][node_id] = set()
            return

        # Prepare graph layers if new level exceeds max_level
        if level > self.max_level:
            for _ in range(level - self.max_level):
                self.layers.append({})
            for l in range(self.max_level + 1, level + 1):
                self.layers[l][node_id] = set()
            
        curr_obj = self.enter_node
        curr_dist = self._distance(vector, self.vectors[curr_obj])
        
        # 1. Greedy search from top down to the insertion level
        for l in range(self.max_level, level, -1):
            changed = True
            while changed:
                changed = False
                neighbors = self.layers[l].get(curr_obj, set())
                for neighbor in neighbors:
                    d = self._distance(vector, self.vectors[neighbor])
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = neighbor
                        changed = True

        # 2. Insert at all levels from min(level, max_level) down to 0
        enter_points = [curr_obj]
        for l in range(min(level, self.max_level), -1, -1):
            # Create node slot in current layer
            if node_id not in self.layers[l]:
                self.layers[l][node_id] = set()
                
            # Search layer to find candidates
            candidates = self._search_layer(vector, enter_points, self.ef_construction, l)
            
            # Select M nearest neighbors
            nearest_neighbors = [node_id_for_dist for dist, node_id_for_dist in candidates[:self.M]]
            
            # Connect them bi-directionally
            for neighbor in nearest_neighbors:
                self.layers[l][node_id].add(neighbor)
                self.layers[l][neighbor].add(node_id)
                
                # Shrink connections of neighbor if they exceed maximum limits
                max_conn = self.M0 if l == 0 else self.M
                if len(self.layers[l][neighbor]) > max_conn:
                    # Select worst to prune
                    sorted_neighbors = sorted(
                        self.layers[l][neighbor], 
                        key=lambda x: self._distance(self.vectors[neighbor], self.vectors[x])
                    )
                    self.layers[l][neighbor] = set(sorted_neighbors[:max_conn])
            
            # Set enter points for next level down
            enter_points = [dist_node[1] for dist_node in candidates]

        # Update entry point if new node is at a higher level than current max
        if level > self.max_level:
            self.max_level = level
            self.enter_node = node_id

    def search_knn(self, query: np.ndarray, k: int = 5) -> List[Tuple[int, float]]:
        """Search for the k nearest neighbors to a query vector."""
        if self.enter_node is None:
            return []
            
        query = np.array(query, dtype=np.float32)
        curr_obj = self.enter_node
        curr_dist = self._distance(query, self.vectors[curr_obj])
        
        # Greedy search top down
        for l in range(self.max_level, 0, -1):
            changed = True
            while changed:
                changed = False
                neighbors = self.layers[l].get(curr_obj, set())
                for neighbor in neighbors:
                    d = self._distance(query, self.vectors[neighbor])
                    if d < curr_dist:
                        curr_dist = d
                        curr_obj = neighbor
                        changed = True
                        
        # Final search at layer 0 using ef_search
        candidates = self._search_layer(query, [curr_obj], max(self.ef_search, k), 0)
        return [(node_id, dist) for dist, node_id in candidates[:k]]

"""Hierarchical Navigable Small World graph index.

Follows Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using
Hierarchical Navigable Small World graphs" (2016, arXiv:1603.09320). Algorithm numbers in
the comments refer to that paper.

Nodes are stored under dense internal ids (0..n-1) so their vectors can live in one
contiguous matrix and distances to a batch of neighbours are a single vectorised call.
Callers only ever see their own external ids.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hnsw.distance import Metric, Vector, distance_fn, prepare

_INITIAL_CAPACITY = 1024


class DimensionMismatchError(ValueError):
    """A vector's length does not match the index dimension."""


class DuplicateIdError(KeyError):
    """An id that is already in the index was inserted again."""


@dataclass(frozen=True, slots=True)
class SearchResult:
    id: int
    distance: float


class HNSWIndex:
    """Approximate k-nearest-neighbour index.

    Args:
        dimension: length of every vector in the index.
        metric: distance used for both construction and search.
        m: target out-degree on layers >= 1. Layer 0 allows ``2 * m``, as the paper recommends.
        ef_construction: candidate-list size while inserting. Higher builds a better graph, slower.
        ef_search: default candidate-list size while searching. Higher gives better recall, slower.
        seed: seeds level assignment so a build is reproducible.

    Not thread-safe: wrap calls in a lock if the index is shared between threads.
    """

    def __init__(
        self,
        dimension: int,
        metric: Metric | str = Metric.COSINE,
        m: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int | None = None,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if m < 2:
            raise ValueError("m must be >= 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef_construction and ef_search must be >= 1")

        self.dimension = dimension
        self.metric = Metric(metric)
        self.m = m
        self.m_max0 = 2 * m
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        self._distance = distance_fn(self.metric)
        self._level_multiplier = 1.0 / math.log(m)
        self._rng = np.random.default_rng(seed)

        self._vectors: NDArray[np.float32] = np.empty((_INITIAL_CAPACITY, dimension), np.float32)
        self._external_ids: list[int] = []
        self._node_of: dict[int, int] = {}
        # _links[node][level] -> neighbour node ids. A node exists on levels 0..len(_links[node])-1.
        self._links: list[list[list[int]]] = []
        self._entry_point: int | None = None
        self._max_level = -1

    def __len__(self) -> int:
        return len(self._external_ids)

    def __contains__(self, external_id: object) -> bool:
        return external_id in self._node_of

    @property
    def max_level(self) -> int:
        """Top layer of the graph; -1 while the index is empty."""
        return self._max_level

    def add(self, external_id: int, vector: ArrayLike) -> None:
        """Insert one vector (Algorithm 1).

        Raises:
            DuplicateIdError: if ``external_id`` is already indexed.
            DimensionMismatchError: if the vector has the wrong length.
        """
        if external_id in self._node_of:
            raise DuplicateIdError(external_id)
        query = self._as_vector(vector)
        node = self._store(external_id, query)
        level = self._random_level()
        self._links.append([[] for _ in range(level + 1)])

        if self._entry_point is None:
            self._entry_point, self._max_level = node, level
            return

        entry = self._entry_point
        for layer in range(self._max_level, level, -1):
            entry = self._greedy_closest(query, entry, layer)

        entries = [entry]
        for layer in range(min(level, self._max_level), -1, -1):
            candidates = self._search_layer(query, entries, self.ef_construction, layer)
            neighbours = self._select_neighbours(candidates, self.m)
            self._links[node][layer] = neighbours
            for neighbour in neighbours:
                self._link(neighbour, node, layer)
            entries = [candidate for _, candidate in candidates]

        if level > self._max_level:
            self._entry_point, self._max_level = node, level

    def search(self, vector: ArrayLike, k: int = 10, ef: int | None = None) -> list[SearchResult]:
        """Return up to ``k`` approximate nearest neighbours, closest first (Algorithm 5).

        Args:
            ef: candidate-list size for this query; defaults to ``ef_search``. Clamped to >= k.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        query = self._as_vector(vector)
        if self._entry_point is None:
            return []

        entry = self._entry_point
        for layer in range(self._max_level, 0, -1):
            entry = self._greedy_closest(query, entry, layer)

        found = self._search_layer(query, [entry], max(ef or self.ef_search, k), 0)
        return [SearchResult(self._external_ids[node], dist) for dist, node in found[:k]]

    # --- graph construction ------------------------------------------------------------

    def _random_level(self) -> int:
        # 1 - U is in (0, 1], so the log is always finite.
        return int(-math.log(1.0 - self._rng.random()) * self._level_multiplier)

    def _link(self, node: int, new_neighbour: int, layer: int) -> None:
        """Add a back-link and shrink the node's neighbour list if it is over capacity."""
        links = self._links[node][layer]
        links.append(new_neighbour)
        capacity = self.m_max0 if layer == 0 else self.m
        if len(links) <= capacity:
            return
        distances = self._distances_to(self._vectors[node], links)
        ranked = sorted(zip(distances.tolist(), links, strict=True))
        self._links[node][layer] = self._select_neighbours(ranked, capacity)

    def _select_neighbours(self, ranked: list[tuple[float, int]], m: int) -> list[int]:
        """Pick up to ``m`` neighbours, preferring diverse directions (Algorithm 4).

        A candidate is skipped when it is closer to an already-selected neighbour than to the
        base element: that neighbour already covers its direction. This is what keeps the graph
        navigable on clustered data, where taking the plain m-nearest produces cliques.
        Skipped candidates back-fill any spare slots (``keepPrunedConnections``).

        Args:
            ranked: ``(distance_to_base, node)`` pairs sorted closest first.
        """
        selected: list[int] = []
        skipped: list[int] = []
        for dist_to_base, candidate in ranked:
            if len(selected) == m:
                break
            if selected:
                dist_to_selected = self._distances_to(self._vectors[candidate], selected)
                if bool((dist_to_selected < dist_to_base).any()):
                    skipped.append(candidate)
                    continue
            selected.append(candidate)
        spare = m - len(selected)
        return selected + skipped[:spare]

    # --- search primitives -------------------------------------------------------------

    def _greedy_closest(self, query: Vector, entry: int, layer: int) -> int:
        return self._search_layer(query, [entry], 1, layer)[0][1]

    def _search_layer(
        self, query: Vector, entries: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Best-first search within one layer (Algorithm 2). Returns ``(distance, node)`` sorted."""
        visited = set(entries)
        entry_distances = self._distances_to(query, entries).tolist()
        to_visit = list(zip(entry_distances, entries, strict=True))  # min-heap on distance
        best = [(-d, node) for d, node in to_visit]  # max-heap of the ef closest so far
        heapq.heapify(to_visit)
        heapq.heapify(best)

        while to_visit:
            dist, node = heapq.heappop(to_visit)
            if dist > -best[0][0]:
                break  # every remaining candidate is farther than our worst result
            unvisited = [n for n in self._links[node][layer] if n not in visited]
            if not unvisited:
                continue
            visited.update(unvisited)
            for n_dist, neighbour in zip(
                self._distances_to(query, unvisited).tolist(), unvisited, strict=True
            ):
                if len(best) < ef or n_dist < -best[0][0]:
                    heapq.heappush(to_visit, (n_dist, neighbour))
                    heapq.heappush(best, (-n_dist, neighbour))
                    if len(best) > ef:
                        heapq.heappop(best)

        return sorted((-neg_dist, node) for neg_dist, node in best)

    # --- storage -----------------------------------------------------------------------

    def _distances_to(self, query: Vector, nodes: list[int]) -> NDArray[np.float32]:
        return self._distance(query, self._vectors[nodes])

    def _as_vector(self, vector: ArrayLike) -> Vector:
        array = np.asarray(vector, dtype=np.float32)
        if array.shape != (self.dimension,):
            raise DimensionMismatchError(
                f"expected a vector of shape ({self.dimension},), got {array.shape}"
            )
        return prepare(array, self.metric)

    def _store(self, external_id: int, vector: Vector) -> int:
        node = len(self._external_ids)
        if node == len(self._vectors):
            grown = np.empty((2 * len(self._vectors), self.dimension), np.float32)
            grown[:node] = self._vectors
            self._vectors = grown
        self._vectors[node] = vector
        self._external_ids.append(external_id)
        self._node_of[external_id] = node
        return node

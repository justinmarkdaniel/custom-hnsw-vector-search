"""Distance metrics.

Each metric is a function ``(query, candidates) -> distances`` where ``query`` has shape
``(d,)`` and ``candidates`` has shape ``(n, d)``. Smaller is always closer, so the index
never needs to know which metric it is using.

Cosine distance assumes both sides are already unit-normalised; the index normalises
vectors on the way in (see :func:`prepare`), which turns cosine into a single dot product.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]
Matrix = NDArray[np.float32]
DistanceFn = Callable[[Vector, Matrix], NDArray[np.float32]]


class Metric(StrEnum):
    COSINE = "cosine"
    L2 = "l2"
    DOT = "dot"


def _cosine(query: Vector, candidates: Matrix) -> NDArray[np.float32]:
    similarity: NDArray[np.float32] = candidates @ query
    return 1.0 - similarity


def _l2(query: Vector, candidates: Matrix) -> NDArray[np.float32]:
    diff = candidates - query
    squared: NDArray[np.float32] = np.einsum("ij,ij->i", diff, diff)
    return np.sqrt(squared)


def _negative_dot(query: Vector, candidates: Matrix) -> NDArray[np.float32]:
    return -(candidates @ query)


_DISTANCE_FNS: dict[Metric, DistanceFn] = {
    Metric.COSINE: _cosine,
    Metric.L2: _l2,
    Metric.DOT: _negative_dot,
}


def distance_fn(metric: Metric) -> DistanceFn:
    return _DISTANCE_FNS[metric]


def prepare(vector: Vector, metric: Metric) -> Vector:
    """Return the vector in the form the metric expects (unit length for cosine).

    Raises:
        ValueError: for a zero vector under cosine, which has no direction.
    """
    if metric is not Metric.COSINE:
        return vector
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError("cannot index a zero vector under cosine distance")
    return vector / norm

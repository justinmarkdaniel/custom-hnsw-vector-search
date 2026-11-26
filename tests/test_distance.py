import numpy as np
import pytest

from hnsw.distance import Metric, distance_fn, prepare


def test_cosine_distance_of_prepared_vectors_matches_definition() -> None:
    a, b = np.array([3.0, 4.0], np.float32), np.array([4.0, 3.0], np.float32)
    expected = 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

    got = distance_fn(Metric.COSINE)(prepare(a, Metric.COSINE), prepare(b, Metric.COSINE)[None])

    assert got[0] == pytest.approx(expected, abs=1e-6)


def test_l2_distance() -> None:
    got = distance_fn(Metric.L2)(np.zeros(2, np.float32), np.array([[3.0, 4.0]], np.float32))
    assert got[0] == pytest.approx(5.0)


def test_dot_distance_is_smaller_for_larger_inner_product() -> None:
    query = np.array([1.0, 0.0], np.float32)
    candidates = np.array([[2.0, 0.0], [1.0, 0.0]], np.float32)

    got = distance_fn(Metric.DOT)(query, candidates)

    assert got[0] < got[1]


def test_zero_vector_rejected_under_cosine() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        prepare(np.zeros(3, np.float32), Metric.COSINE)


def test_zero_vector_allowed_under_l2() -> None:
    assert prepare(np.zeros(3, np.float32), Metric.L2).tolist() == [0.0, 0.0, 0.0]

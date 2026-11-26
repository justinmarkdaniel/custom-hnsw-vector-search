import numpy as np
import pytest

from hnsw import DimensionMismatchError, DuplicateIdError, HNSWIndex, Metric


def build(data: np.ndarray, **kwargs: object) -> HNSWIndex:
    index = HNSWIndex(dimension=data.shape[1], seed=7, **kwargs)  # type: ignore[arg-type]
    for i, vector in enumerate(data):
        index.add(i, vector)
    return index


def exact_top_k(data: np.ndarray, query: np.ndarray, k: int) -> set[int]:
    return set(np.argsort(1 - data @ query)[:k].tolist())


def recall_at_k(index: HNSWIndex, data: np.ndarray, queries: np.ndarray, k: int) -> float:
    hits = sum(len({r.id for r in index.search(q, k)} & exact_top_k(data, q, k)) for q in queries)
    return hits / (k * len(queries))


class TestRecall:
    def test_recall_at_10_is_high_with_default_parameters(self, dataset, queries) -> None:
        index = build(dataset)
        assert recall_at_k(index, dataset, queries, k=10) >= 0.95

    def test_larger_ef_never_lowers_recall(self, dataset, queries) -> None:
        index = build(dataset, ef_search=10)
        low = recall_at_k(index, dataset, queries, k=10)
        index.ef_search = 200
        high = recall_at_k(index, dataset, queries, k=10)
        assert high >= low

    def test_every_indexed_vector_finds_itself(self, dataset) -> None:
        index = build(dataset[:300])
        for i, vector in enumerate(dataset[:300]):
            assert index.search(vector, k=1)[0].id == i


class TestSearchResults:
    def test_results_are_sorted_closest_first(self, dataset, queries) -> None:
        distances = [r.distance for r in build(dataset[:500]).search(queries[0], k=20)]
        assert distances == sorted(distances)

    def test_returns_at_most_index_size(self) -> None:
        index = HNSWIndex(dimension=2, seed=0)
        index.add(1, [1.0, 0.0])
        index.add(2, [0.0, 1.0])
        assert {r.id for r in index.search([1.0, 1.0], k=10)} == {1, 2}

    def test_uses_external_ids(self) -> None:
        index = HNSWIndex(dimension=2, seed=0)
        index.add(1000, [1.0, 0.0])
        index.add(-5, [0.0, 1.0])
        assert index.search([0.1, 1.0], k=1)[0].id == -5

    def test_empty_index_returns_nothing(self) -> None:
        assert HNSWIndex(dimension=3).search([1.0, 0.0, 0.0]) == []

    @pytest.mark.parametrize("metric", list(Metric))
    def test_exact_match_is_nearest_for_every_metric(self, metric, dataset) -> None:
        index = build(dataset[:300], metric=metric)
        assert index.search(dataset[42], k=1)[0].id == 42


class TestGraphInvariants:
    def test_degree_never_exceeds_limits(self, dataset) -> None:
        index = build(dataset, m=8)
        for links in index._links:
            assert len(links[0]) <= index.m_max0
            assert all(len(layer) <= index.m for layer in links[1:])

    def test_no_self_loops(self, dataset) -> None:
        index = build(dataset[:500])
        for node, links in enumerate(index._links):
            assert all(node not in layer for layer in links)

    def test_entry_point_sits_on_top_layer(self, dataset) -> None:
        index = build(dataset)
        assert index._entry_point is not None
        assert len(index._links[index._entry_point]) - 1 == index.max_level

    def test_same_seed_builds_same_graph(self, dataset) -> None:
        assert build(dataset[:300])._links == build(dataset[:300])._links

    def test_storage_grows_past_initial_capacity(self) -> None:
        data = np.random.default_rng(3).standard_normal((1500, 4)).astype(np.float32)
        index = build(data, metric=Metric.L2)
        assert len(index) == 1500
        assert index.search(data[1499], k=1)[0].id == 1499


class TestValidation:
    def test_duplicate_id_rejected_and_index_unchanged(self) -> None:
        index = HNSWIndex(dimension=2)
        index.add(1, [1.0, 0.0])
        with pytest.raises(DuplicateIdError):
            index.add(1, [0.0, 1.0])
        assert len(index) == 1

    @pytest.mark.parametrize("vector", [[1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]]])
    def test_wrong_shape_rejected(self, vector) -> None:
        index = HNSWIndex(dimension=2)
        with pytest.raises(DimensionMismatchError):
            index.add(1, vector)
        with pytest.raises(DimensionMismatchError):
            index.search(vector)

    def test_rejected_vector_leaves_index_unchanged(self) -> None:
        index = HNSWIndex(dimension=2)
        with pytest.raises(ValueError):
            index.add(1, [0.0, 0.0])  # zero vector under cosine
        assert 1 not in index
        assert len(index) == 0

    @pytest.mark.parametrize(
        "kwargs", [{"dimension": 0}, {"dimension": 2, "m": 1}, {"dimension": 2, "ef_search": 0}]
    )
    def test_bad_parameters_rejected(self, kwargs) -> None:
        with pytest.raises(ValueError):
            HNSWIndex(**kwargs)

    def test_k_must_be_positive(self) -> None:
        index = HNSWIndex(dimension=2)
        index.add(1, [1.0, 0.0])
        with pytest.raises(ValueError):
            index.search([1.0, 0.0], k=0)

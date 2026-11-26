import numpy as np
import pytest


def unit_vectors(n: int, dimension: int, seed: int) -> np.ndarray:
    data = np.random.default_rng(seed).standard_normal((n, dimension)).astype(np.float32)
    return data / np.linalg.norm(data, axis=1, keepdims=True)


@pytest.fixture
def dataset() -> np.ndarray:
    return unit_vectors(2000, 32, seed=0)


@pytest.fixture
def queries() -> np.ndarray:
    return unit_vectors(100, 32, seed=1)

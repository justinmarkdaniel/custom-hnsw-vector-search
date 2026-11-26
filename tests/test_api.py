import pytest
from fastapi.testclient import TestClient

from hnsw import HNSWIndex
from hnsw.api import create_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(HNSWIndex(dimension=2, seed=0)))


def test_insert_then_search(client: TestClient) -> None:
    assert client.post("/vectors", json={"id": 1, "vector": [1.0, 0.0]}).status_code == 201
    assert client.post("/vectors", json={"id": 2, "vector": [0.0, 1.0]}).status_code == 201

    response = client.post("/search", json={"vector": [0.9, 0.1], "k": 1})

    assert response.status_code == 200
    assert response.json()["results"][0]["id"] == 1


def test_duplicate_id_is_409(client: TestClient) -> None:
    client.post("/vectors", json={"id": 1, "vector": [1.0, 0.0]})
    assert client.post("/vectors", json={"id": 1, "vector": [0.0, 1.0]}).status_code == 409


def test_wrong_dimension_is_422(client: TestClient) -> None:
    assert client.post("/vectors", json={"id": 1, "vector": [1.0]}).status_code == 422
    assert client.post("/search", json={"vector": [1.0, 0.0, 0.0]}).status_code == 422


def test_k_bounds_are_enforced(client: TestClient) -> None:
    assert client.post("/search", json={"vector": [1.0, 0.0], "k": 0}).status_code == 422


def test_status(client: TestClient) -> None:
    client.post("/vectors", json={"id": 1, "vector": [1.0, 0.0]})
    body = client.get("/status").json()

    assert body["size"] == 1
    assert body["dimension"] == 2
    assert body["metric"] == "cosine"
    assert body["max_level"] >= 0

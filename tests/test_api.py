from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.db import get_db
from app.main import app

FAKE_PAYLOAD = {
    "query": "What is the termination clause?",
    "intent": "question",
    "response": "The agreement can be terminated with 30 days written notice.",
    "confidence": 0.91,
    "low_confidence": False,
    "cache_hit": False,
    "sources": ["nda_sample.txt"],
}


@pytest.fixture
def client():
    app.dependency_overrides[get_db] = lambda: MagicMock()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_check_no_auth_required(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_query_rejects_missing_api_key(client):
    response = client.post("/query", json={"query": "What is the NDA term?"})
    assert response.status_code == 401


def test_query_rejects_wrong_api_key(client):
    response = client.post(
        "/query",
        json={"query": "What is the NDA term?"},
        headers={"X-API-Key": "totally-wrong-key"},
    )
    assert response.status_code == 401


@patch("app.main.execute_query")
def test_query_success_with_valid_api_key(mock_execute_query, client):
    mock_execute_query.return_value = FAKE_PAYLOAD

    response = client.post(
        "/query",
        json={"query": "What is the termination clause?"},
        headers={"X-API-Key": "dev-local-api-key"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == FAKE_PAYLOAD["response"]
    assert body["confidence"] == 0.91
    assert body["sources"] == ["nda_sample.txt"]
    mock_execute_query.assert_called_once()

"""Smoke tests for the FastAPI app (no live Ollama required)."""

import sys
sys.path.insert(0, ".")

from fastapi.testclient import TestClient
from src.slm_bench.api.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert "ollama_reachable" in data


def test_extract_tasks():
    resp = client.get("/extract/tasks")
    assert resp.status_code == 200
    assert "ticket" in resp.json()


def test_models_list_returns_list():
    resp = client.get("/models")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)
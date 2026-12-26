"""Tests for the FastAPI health-check endpoint."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    """GET /health should confirm that the backend is running."""
    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "ResearchIQ Backend"
    assert "version" in data
    assert "running" in data["message"].lower()

from fastapi.testclient import TestClient

from app.main import app


def test_health_returns_ok() -> None:
    """Verify /health returns expected status payload and 200 OK."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "version": "0.1.0",
        "model_loaded": False,
    }

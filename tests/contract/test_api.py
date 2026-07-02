"""Contract tests for the FastAPI serving app using the loaded artifacts.

Requires that `python -m jobs.retrain` has produced artifacts. If not, the app
starts degraded and these tests assert the honest-degraded behavior instead.
"""

from fastapi.testclient import TestClient

from services.serving.main import app


def test_health_and_metrics():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] in {"ok", "starting"}

        m = client.get("/metrics")
        assert m.status_code == 200
        assert "recsys_request_latency_ms" in m.text


def test_recommend_shape():
    with TestClient(app) as client:
        # user_0 exists in the synthetic dataset.
        r = client.post("/recommend", json={"user_id": "user_0", "k": 5})
        assert r.status_code == 200
        body = r.json()
        assert body["user_id"] == "user_0"
        assert "variant" in body and "model_version" in body
        assert isinstance(body["items"], list)
        # When artifacts are loaded we expect real recommendations.
        if body["model_version"] != "none":
            assert len(body["items"]) <= 5


def test_feedback_accepted():
    with TestClient(app) as client:
        r = client.post(
            "/feedback",
            json={"user_id": "user_0", "item_id": "item_1", "event_type": "play"},
        )
        assert r.status_code == 202

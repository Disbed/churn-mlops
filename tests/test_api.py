from fastapi.testclient import TestClient

from scripts.load_test import BASE_PAYLOAD
from src.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True

def test_model_info():
    response = client.get("/model")
    assert response.status_code == 200
    assert "version" in response.json()

def test_predict():
    response = client.post("/predict", json=BASE_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_prediction"] in ("Yes", "No")
    assert 0.0 <= body["churn_probability"] <= 1.0

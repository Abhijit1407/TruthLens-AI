"""API tests. They use a stub classifier, so no PyTorch or model weights are needed."""
import pytest
from fastapi.testclient import TestClient

from src.api import app, get_classifier


class StubClassifier:
    def __init__(self):
        self.last_text = None

    def predict(self, text):
        self.last_text = text
        return {
            "label": "fake",
            "confidence": 0.9,
            "probabilities": {"fake": 0.9, "real": 0.1},
        }


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


def make_client(classifier):
    app.dependency_overrides[get_classifier] = lambda: classifier
    return TestClient(app)


def test_health_when_model_loaded():
    response = make_client(StubClassifier()).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_health_when_model_missing():
    response = make_client(None).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "model_not_loaded", "model_loaded": False}


def test_predict_returns_label_and_probabilities():
    response = make_client(StubClassifier()).post(
        "/predict", json={"text": "Scientists discover miracle cure"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "fake"
    assert body["confidence"] == 0.9
    assert set(body["probabilities"]) == {"fake", "real"}


def test_predict_strips_whitespace_before_scoring():
    stub = StubClassifier()
    make_client(stub).post("/predict", json={"text": "   Senate holds a hearing   "})
    assert stub.last_text == "Senate holds a hearing"


def test_predict_returns_503_when_model_missing():
    response = make_client(None).post("/predict", json={"text": "A valid headline"})
    assert response.status_code == 503


@pytest.mark.parametrize("text", ["", "   ", "hi", "abcd"])
def test_predict_rejects_short_text(text):
    response = make_client(StubClassifier()).post("/predict", json={"text": text})
    assert response.status_code == 422


def test_predict_rejects_long_text():
    response = make_client(StubClassifier()).post("/predict", json={"text": "a" * 501})
    assert response.status_code == 422


def test_predict_rejects_missing_field():
    response = make_client(StubClassifier()).post("/predict", json={})
    assert response.status_code == 422
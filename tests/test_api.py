"""Tests for the FastAPI app in main.py."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

HIGH_INCOME = {
    "age": 52,
    "workclass": "Self-emp-inc",
    "fnlgt": 287927,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 50,
    "native-country": "United-States",
}

LOW_INCOME = {
    "age": 23,
    "workclass": "Private",
    "fnlgt": 122272,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Never-married",
    "occupation": "Handlers-cleaners",
    "relationship": "Own-child",
    "race": "White",
    "sex": "Female",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 30,
    "native-country": "United-States",
}


def test_get_root_returns_welcome_message():
    """GET / returns 200 and the welcome message."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the Census Income Prediction API!"
    }


def test_post_predicts_above_50k():
    """POST /predict returns >50K for a high-income profile."""
    response = client.post("/predict", json=HIGH_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": ">50K"}


def test_post_predicts_at_most_50k():
    """POST /predict returns <=50K for a low-income profile."""
    response = client.post("/predict", json=LOW_INCOME)
    assert response.status_code == 200
    assert response.json() == {"prediction": "<=50K"}


def test_post_rejects_incomplete_record():
    """POST /predict returns 422 when a required field is missing."""
    record = {k: v for k, v in LOW_INCOME.items() if k != "marital-status"}
    response = client.post("/predict", json=record)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "marital-status"]

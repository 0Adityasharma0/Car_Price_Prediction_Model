"""FastAPI endpoints, validation errors and CORS."""
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.needs_model


@pytest.fixture(scope="module")
def client():
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_metadata_and_options(client):
    m = client.get("/metadata").json()
    assert "metrics" in m and "options" not in m
    o = client.get("/options").json()
    assert "Maruti" in o["brands"] and "Swift" in o["brands"]["Maruti"]["models"]
    assert o["input_schema"]["fuel_type"]["allowed"]


def test_analytics(client):
    a = client.get("/analytics").json()
    assert a["overview"]["listings"] > 15000


def test_predict_ok(client, sample_car):
    r = client.post("/predict", json=sample_car)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["price"] > 0 and body["interval"]["low"] < body["interval"]["high"]


def test_predict_minimal_payload(client):
    r = client.post("/predict", json={"brand": "Hyundai", "model": "Creta", "vehicle_age": 3, "km_driven": 30000,
                                      "fuel_type": "Diesel", "transmission_type": "Automatic", "seller_type": "Dealer"})
    assert r.status_code == 200


@pytest.mark.parametrize("patch", [{"vehicle_age": 99}, {"km_driven": -5}, {"fuel_type": "Steam"}, {"brand": ""},
                                   {"mileage": "abc"}])
def test_predict_rejects_invalid(client, sample_car, patch):
    r = client.post("/predict", json={**sample_car, **patch})
    assert r.status_code == 422
    assert r.json()["errors"][0]["field"] in patch


def test_predict_missing_required(client, sample_car):
    car = dict(sample_car)
    car.pop("km_driven")
    r = client.post("/predict", json=car)
    assert r.status_code == 422 and r.json()["errors"][0]["field"] == "km_driven"


def test_malformed_json(client):
    r = client.post("/predict", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_cors_allows_only_configured_origin(client):
    ok = client.options("/predict", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/predict", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers

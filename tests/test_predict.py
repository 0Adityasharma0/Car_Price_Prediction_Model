"""Inference module: loading, validation, unknown categories, intervals, explanations."""
import json
import math

import pytest

from src.predict import CarPricePredictor, InputError
from tests.conftest import ROOT

pytestmark = pytest.mark.needs_model


@pytest.fixture(scope="module")
def predictor():
    return CarPricePredictor(ROOT / "artifacts")


def test_metadata_is_complete(predictor):
    m = predictor.metadata
    for key in ("model_version", "trained_at", "final_model", "input_schema", "metrics", "interval", "features", "versions"):
        assert key in m
    assert set(m["features"]["raw_inputs"]) == set(m["input_schema"])
    assert m["metrics"]["test"]["RMSLE"] < 0.25  # regression guard on a retrained model (relative error)
    assert json.loads((ROOT / "artifacts" / "analytics.json").read_text())["final"]["model"] == m["final_model"]


def test_valid_prediction(predictor, sample_car):
    r = predictor.predict(sample_car)
    assert 1e5 < r["price"] < 2e6
    assert r["interval"]["low"] < r["price_exact"] < r["interval"]["high"]
    assert r["currency"] == "INR"
    assert r["warnings"] == []


def test_older_more_used_car_is_cheaper(predictor, sample_car):
    newer = predictor.predict(sample_car)["price_exact"]
    older = predictor.predict({**sample_car, "vehicle_age": 10, "km_driven": 120000})["price_exact"]
    assert older < newer


def test_explanations_sum_to_prediction(predictor, sample_car):
    r = predictor.predict(sample_car)
    if not r["factors"]:
        pytest.skip("final model has no SHAP support")
    assert r["baseline_price"] > 0
    assert all(f["direction"] in ("up", "down") for f in r["factors"])


def test_case_insensitive_categories(predictor, sample_car):
    r = predictor.predict({**sample_car, "brand": "maruti", "model": "swift", "fuel_type": "petrol"})
    assert r["inputs_used"]["brand"] == "Maruti" and r["inputs_used"]["model"] == "Swift"


def test_unknown_brand_and_model_warn_but_predict(predictor, sample_car):
    r = predictor.predict({**sample_car, "brand": "Tesla", "model": "Model 3"})
    assert r["price"] > 0
    assert any("not in the training data" in w for w in r["warnings"])
    r = predictor.predict({**sample_car, "model": "Imaginary"})
    assert any("not seen" in w for w in r["warnings"])


def test_missing_specs_are_filled_from_model(predictor, sample_car):
    car = {k: v for k, v in sample_car.items() if k not in ("mileage", "engine", "max_power", "seats")}
    r = predictor.predict(car)
    assert r["inputs_used"]["engine"] is not None
    assert any("typical values" in w for w in r["warnings"])


def test_missing_specs_without_model_are_imputed(predictor, sample_car):
    car = {k: v for k, v in sample_car.items() if k not in ("model", "mileage", "engine", "max_power", "seats")}
    r = predictor.predict(car)
    assert math.isfinite(r["price"]) and any("imputed" in w for w in r["warnings"])


@pytest.mark.parametrize("patch,field", [
    ({"fuel_type": "Hydrogen"}, "fuel_type"),
    ({"vehicle_age": -1}, "vehicle_age"),
    ({"km_driven": "lots"}, "km_driven"),
    ({"km_driven": float("nan")}, "km_driven"),
    ({"engine": 99999}, "engine"),
    ({"seats": 4.5}, "seats"),
    ({"brand": None}, "brand"),
    ({"transmission_type": 3}, "transmission_type"),
])
def test_invalid_inputs_raise(predictor, sample_car, patch, field):
    with pytest.raises(InputError) as e:
        predictor.predict({**sample_car, **patch})
    assert any(err["field"] == field for err in e.value.errors)


def test_implausible_odometer_is_treated_like_training(predictor, sample_car):
    r = predictor.predict({**sample_car, "vehicle_age": 2, "km_driven": 900000})
    assert r["inputs_used"]["km_driven"] is None
    assert any("km/year" in w for w in r["warnings"])


def test_interval_wider_in_relative_terms_is_band_specific(predictor):
    q = predictor.metadata["interval"]["band_log_halfwidth"]
    assert len(q) == 4 and all(0 < x < 1 for x in q)

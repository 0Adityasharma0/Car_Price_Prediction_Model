"""Data cleaning rules and leakage-safe preprocessing."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from src.metrics import regression_report, rmsle
from src.preprocessing import (RAW_FEATURES, TARGET, FeatureEngineer, build_pipeline, clean_dataset, load_raw,
                               make_preprocessor)
from tests.conftest import ROOT

DATA = ROOT / "data" / "cardekho_dataset.csv"


@pytest.fixture(scope="module")
def raw():
    return load_raw(DATA)


@pytest.fixture(scope="module")
def clean(raw):
    return clean_dataset(raw)


def test_dataset_schema_is_as_expected(raw):
    expected = {"car_name", "brand", "model", "vehicle_age", "km_driven", "seller_type", "fuel_type",
                "transmission_type", "mileage", "engine", "max_power", "seats", "selling_price"}
    assert expected <= set(raw.columns)
    assert raw[list(expected)].isna().sum().sum() == 0
    assert (raw.selling_price > 0).all()


def test_cleaning_report_counts(raw, clean):
    df, rep = clean
    assert rep.rows_raw == len(raw)
    assert rep.exact_duplicates_removed == 167
    assert rep.rows_final == len(raw) - 167
    assert not df.duplicated().any()
    assert "car_name" not in df.columns and "Unnamed: 0" not in df.columns
    assert "ISUZU" not in set(df.brand)


def test_invalid_values_become_missing_not_dropped(clean):
    df, rep = clean
    assert (df.seats.dropna() > 0).all()
    kpy = df.km_driven / np.maximum(df.vehicle_age, 1)
    assert (kpy.dropna() <= 75_000).all()
    assert not (df.km_driven == df.selling_price).any()
    assert df.km_driven.isna().sum() == rep.km_equal_to_price_set_missing + rep.km_implausible_set_missing
    assert df.selling_price.notna().all()  # rows kept, target intact


def test_cleaning_keeps_genuine_luxury_cars(clean):
    df, _ = clean
    assert df.selling_price.max() >= 3e7  # the Ferrari is a real listing, not removed as an "outlier"


def test_feature_engineer_is_stateless_and_handles_age_zero():
    X = pd.DataFrame({"vehicle_age": [0, 4], "km_driven": [5000, 40000], "max_power": [80.0, 100.0],
                      "engine": [1000.0, 2000.0]})
    out = FeatureEngineer().fit_transform(X)
    assert out.km_per_year.tolist() == [5000, 10000]
    assert out.bhp_per_litre.tolist() == [80.0, 50.0]
    assert list(FeatureEngineer(enabled=False).transform(X).columns) == list(X.columns)


def test_preprocessor_handles_missing_and_unseen_categories(clean):
    df, _ = clean
    X, y = df[RAW_FEATURES].head(3000), np.log1p(df[TARGET].head(3000))
    for kind in ("tree", "linear"):
        pre = make_preprocessor(kind)
        Xf = FeatureEngineer().fit_transform(X)
        pre.fit(Xf, y)
        weird = X.head(2).copy()
        weird.loc[weird.index[0], ["brand", "model", "fuel_type"]] = ["Tesla", "Model 3", "Hydrogen"]
        weird.loc[weird.index[1], ["mileage", "engine", "seats"]] = np.nan
        out = pre.transform(FeatureEngineer().transform(weird))
        assert np.isfinite(np.asarray(out, float)).all()


def test_split_then_fit_pipeline_uses_training_data_only(clean):
    """Imputer medians must come from the training split, not the full data."""
    df, _ = clean
    X, y = df[RAW_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = build_pipeline(Ridge(), kind="linear").fit(X_tr, y_tr)
    imputer = pipe.regressor_.named_steps["pre"].named_transformers_["num"].named_steps["impute"]
    assert imputer.statistics_[0] == pytest.approx(X_tr.vehicle_age.median())
    preds = pipe.predict(X_te)
    assert (preds > 0).all()


def test_metrics():
    y = np.array([100_000, 200_000, 400_000])
    r = regression_report(y, y)
    assert r["MAE"] == 0 and r["RMSLE"] == 0 and r["R2"] == 1
    assert rmsle([100], [-5]) == pytest.approx(np.log1p(100))  # negative predictions clipped
    r2 = regression_report(y, y * 1.1)
    assert r2["MAPE"] == pytest.approx(10)

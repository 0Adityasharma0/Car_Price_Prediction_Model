"""Per-prediction SHAP contributions, aggregated back to the original input features.

Uses the models' own exact TreeSHAP implementations (CatBoost `ShapValues`,
XGBoost `pred_contribs`), so the backend needs no extra `shap` dependency.
Contributions are in log-price space: exp(contribution) is a multiplicative
effect on the estimate relative to the model's average car.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import CATEGORICAL, ENGINEERED, LOW_CARD_CATS, NUMERIC

FEATURE_LABELS = {
    "brand": "Brand",
    "model": "Model",
    "seller_type": "Seller type",
    "fuel_type": "Fuel type",
    "transmission_type": "Transmission",
    "vehicle_age": "Vehicle age",
    "km_driven": "Kilometres driven",
    "mileage": "Fuel efficiency",
    "engine": "Engine size",
    "max_power": "Max power",
    "seats": "Seats",
    "km_per_year": "Usage (km per year)",
    "bhp_per_litre": "Power per litre",
}


def _group_of(name: str) -> str:
    """Map a transformed column name back to the raw/engineered feature it came from."""
    for prefix in ("num__", "cat__", "model_te__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if name in NUMERIC + ENGINEERED + CATEGORICAL:
        return name
    for c in LOW_CARD_CATS:  # one-hot columns like "brand_Maruti"
        if name.startswith(c + "_"):
            return c
    return name


def _unwrap(fitted):
    pipe = fitted.regressor_ if hasattr(fitted, "regressor_") else fitted
    return pipe.named_steps["features"], pipe.named_steps["pre"], pipe.named_steps["model"]


def supports_shap(fitted) -> bool:
    _, _, model = _unwrap(fitted)
    return type(model).__name__ in ("CatBoostRegressor", "CatBoostNative", "XGBRegressor")


def shap_contributions(fitted, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Returns (contributions per original feature [rows x features], base values)."""
    fe, pre, model = _unwrap(fitted)
    Xt = pre.transform(fe.transform(X))
    kind = type(model).__name__
    if kind == "CatBoostNative":
        model, kind = model.model_, "CatBoostRegressor"
    if kind == "CatBoostRegressor":
        from catboost import Pool
        if isinstance(Xt, pd.DataFrame):
            cats = [c for c in Xt.columns if c in CATEGORICAL]
            names = list(Xt.columns)
            pool = Pool(Xt, cat_features=cats)
        else:
            names = list(pre.get_feature_names_out())
            pool = Pool(np.asarray(Xt, dtype=float))
        vals = model.get_feature_importance(pool, type="ShapValues")
    elif kind == "XGBRegressor":
        import xgboost as xgb
        names = list(pre.get_feature_names_out())
        vals = model.get_booster().predict(xgb.DMatrix(np.asarray(Xt, dtype=float)), pred_contribs=True)
    else:
        raise ValueError(f"SHAP contributions not implemented for {kind}")
    contrib = pd.DataFrame(vals[:, :-1], columns=names)
    grouped = contrib.T.groupby([_group_of(n) for n in names]).sum().T
    return grouped, vals[:, -1]

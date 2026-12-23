"""Re-run the ORIGINAL notebook's recipe on the new train/test split, for a fair before/after.

The original `car_price_model.pkl` cannot be scored on the new test set: it was trained on an
80% split that overlaps the new test rows. Instead its recipe is reproduced exactly
(brand-only, model dropped, rare brands -> 'Other', top-1% price/km rows removed, one-hot +
StandardScaler, XGBoost with the notebook's tuned parameters) and trained on the new
training split. It is then evaluated two ways:
  * on the full new test set (which includes luxury cars), and
  * on the test set with the same top-1% filter, which is how the notebook reported its score.

    python -m src.baseline_original
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .metrics import regression_report
from .preprocessing import RANDOM_STATE, RAW_FEATURES, TARGET, clean_dataset, load_raw

ROOT = Path(__file__).resolve().parents[1]


def main():
    df, _ = clean_dataset(load_raw(ROOT / "data" / "cardekho_dataset.csv"))
    X, y = df[RAW_FEATURES], df[TARGET]
    bins = pd.qcut(np.log(y), 10, labels=False)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=bins)

    # original recipe, thresholds now computed on the training split only
    tr = X_tr.assign(selling_price=y_tr)
    counts = tr.brand.value_counts()
    rare = set(counts[counts < 50].index)
    p99, k99 = tr.selling_price.quantile(0.99), tr.km_driven.quantile(0.99)
    tr = tr[(tr.selling_price <= p99) & (tr.km_driven.fillna(0) <= k99)]

    def prep(X):
        X = X.drop(columns=["model"]).copy()
        X["brand"] = X["brand"].where(~X["brand"].isin(rare), "Other")
        X["km_driven"] = X["km_driven"].fillna(X_tr.km_driven.median())
        X["seats"] = X["seats"].fillna(5)
        return X

    cat = ["brand", "seller_type", "fuel_type", "transmission_type"]
    num = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
    pipe = Pipeline([
        ("pre", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)])),
        ("model", XGBRegressor(subsample=0.8, n_estimators=500, max_depth=5, learning_rate=0.05, colsample_bytree=0.8,
                               random_state=42, n_jobs=2)),
    ])
    pipe.fit(prep(tr.drop(columns=TARGET)), np.log1p(tr.selling_price))
    pred = np.expm1(pipe.predict(prep(X_te)))
    mask = (y_te <= y_te.quantile(0.99)).values & (X_te.km_driven.fillna(0) <= X_te.km_driven.quantile(0.99)).values
    out = {
        "description": "Original notebook recipe retrained on the new training split",
        "test_full": regression_report(y_te, pred),
        "test_top1pct_removed": regression_report(y_te[mask], pred[mask]),
        "n_test_full": int(len(y_te)), "n_test_filtered": int(mask.sum()),
    }
    (ROOT / "reports" / "original_recipe_baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()

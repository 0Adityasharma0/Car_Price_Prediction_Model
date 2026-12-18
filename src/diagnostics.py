"""Test-set diagnostics that explain the headline metrics (run after src.train and src.baseline_original).

    python -m src.diagnostics

Why: RMSE and R² in rupees are dominated by a handful of very expensive cars. This step quantifies that
(and evaluates the new model on the same filtered subset the original notebook reported on), then merges
the result into artifacts/model_metadata.json and the frontend analytics bundle.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from .metrics import regression_report
from .preprocessing import RANDOM_STATE, RAW_FEATURES, TARGET, clean_dataset, load_raw

ROOT = Path(__file__).resolve().parents[1]


def main():
    df, _ = clean_dataset(load_raw(ROOT / "data" / "cardekho_dataset.csv"))
    X, y = df[RAW_FEATURES], df[TARGET]
    bins = pd.qcut(np.log(y), 10, labels=False)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=bins)
    meta_p = ROOT / "artifacts" / "model_metadata.json"
    meta = json.loads(meta_p.read_text())
    model = joblib.load(ROOT / "artifacts" / "model.joblib")
    smear = meta["smearing"]["factor"] if meta["smearing"]["applied"] else 1.0
    p = np.clip(model.predict(X_te), 1, None) * smear

    sq = (p - y_te.values) ** 2
    unseen = ~X_te.brand.isin(set(X_tr.brand)).values
    worst = int(np.argmax(sq))
    mask_orig = (y_te <= y_te.quantile(0.99)).values & (X_te.km_driven.fillna(0) <= X_te.km_driven.quantile(0.99)).values
    diag = {
        "r2_log_scale": float(r2_score(np.log(y_te), np.log(p))),
        "largest_error": {"car": f"{X_te.brand.iloc[worst]} {X_te.model.iloc[worst]}", "actual": float(y_te.iloc[worst]),
                          "predicted": float(p[worst]), "share_of_squared_error_pct": float(sq[worst] / sq.sum() * 100),
                          "brand_in_training": bool(not unseen[worst])},
        "unseen_brand_rows": int(unseen.sum()),
        "unseen_brands": sorted(X_te.brand[unseen].unique().tolist()),
        "excluding_unseen_brands": regression_report(y_te[~unseen], p[~unseen]),
        "top1pct_removed_subset": regression_report(y_te[mask_orig], p[mask_orig]),
        "n_test": int(len(y_te)),
    }
    base_p = ROOT / "reports" / "original_recipe_baseline.json"
    if base_p.exists():
        diag["original_recipe"] = json.loads(base_p.read_text())
    (ROOT / "reports" / "test_diagnostics.json").write_text(json.dumps(diag, indent=2))

    meta["metrics"]["test_diagnostics"] = diag
    meta_p.write_text(json.dumps(meta, indent=2))
    for path in (ROOT / "artifacts" / "analytics.json", ROOT / "frontend" / "public" / "analytics.json"):
        a = json.loads(path.read_text())
        a["diagnostics"] = diag
        path.write_text(json.dumps(a, indent=1))
    print(json.dumps({k: v for k, v in diag.items() if k != "original_recipe"}, indent=2))


if __name__ == "__main__":
    main()

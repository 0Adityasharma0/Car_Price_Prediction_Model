"""Reusable inference module - used by the API, the tests and the CLI.

    python -m src.predict '{"brand":"Maruti","model":"Swift","vehicle_age":5,"km_driven":45000,
                            "fuel_type":"Petrol","transmission_type":"Manual","seller_type":"Individual"}'

All preprocessing happens inside the saved scikit-learn pipeline; this module only
validates/normalises raw inputs and applies the same fixed cleaning rules used in
training (e.g. implausible odometer readings are treated as missing).
"""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .explain import FEATURE_LABELS, shap_contributions, supports_shap
from .preprocessing import CATEGORICAL, MAX_KM_PER_YEAR, NUMERIC, RAW_FEATURES

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"


class InputError(ValueError):
    """Raised for inputs that cannot be turned into a valid prediction request."""

    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(f"{e['field']}: {e['message']}" for e in errors))
        self.errors = errors


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and math.isnan(v))


class CarPricePredictor:
    def __init__(self, artifact_dir: str | Path = ARTIFACT_DIR):
        artifact_dir = Path(artifact_dir)
        self.model = joblib.load(artifact_dir / "model.joblib")
        self.metadata = json.loads((artifact_dir / "model_metadata.json").read_text())
        self.schema = self.metadata["input_schema"]
        self.options = self.metadata["options"]
        self.interval = self.metadata["interval"]
        smear = self.metadata["smearing"]
        self.smear = smear["factor"] if smear["applied"] else 1.0
        self._brand_lookup = {b.lower(): b for b in self.options["brands"]}
        self._can_shap = supports_shap(self.model)

    # ------------------------------------------------------------------ validation
    def _canon(self, field: str, value: str) -> str | None:
        allowed = self.schema[field].get("allowed")
        if allowed is None:
            return value
        for a in allowed:
            if a.lower() == value.strip().lower():
                return a
        return None

    def validate(self, payload: dict[str, Any]) -> tuple[dict, list[str]]:
        errors, warnings = [], []
        unknown = set(payload) - set(RAW_FEATURES)
        if unknown:
            warnings.append(f"Ignored unknown fields: {', '.join(sorted(unknown))}")
        row: dict[str, Any] = {}

        # categoricals
        for f in CATEGORICAL:
            spec = self.schema[f]
            v = payload.get(f)
            if _is_missing(v):
                if spec.get("required"):
                    errors.append({"field": f, "message": "is required"})
                row[f] = np.nan
                continue
            if not isinstance(v, str):
                errors.append({"field": f, "message": "must be a string"})
                continue
            if "allowed" in spec:
                c = self._canon(f, v)
                if c is None:
                    errors.append({"field": f, "message": f"must be one of {spec['allowed']}"})
                    continue
                row[f] = c
            else:
                row[f] = v.strip()

        # brand / model: unseen values are allowed (the pipeline handles them) but flagged
        if isinstance(row.get("brand"), str):
            b = self._brand_lookup.get(row["brand"].lower())
            if b is None:
                warnings.append(f"Brand '{row['brand']}' was not in the training data; the estimate treats it as a rare brand and is less reliable.")
            else:
                row["brand"] = b
                if isinstance(row.get("model"), str):
                    models = self.options["brands"][b]["models"]
                    match = next((m for m in models if m.lower() == row["model"].lower()), None)
                    if match is None:
                        warnings.append(f"Model '{row['model']}' was not seen for {b}; the estimate relies on brand and specifications only.")
                    else:
                        row["model"] = match

        # numerics
        for f in NUMERIC:
            spec = self.schema[f]
            v = payload.get(f)
            if _is_missing(v):
                if spec.get("required"):
                    errors.append({"field": f, "message": "is required"})
                row[f] = np.nan
                continue
            if isinstance(v, bool):
                errors.append({"field": f, "message": "must be a number"})
                continue
            try:
                x = float(v)
            except (TypeError, ValueError):
                errors.append({"field": f, "message": "must be a number"})
                continue
            if not math.isfinite(x):
                errors.append({"field": f, "message": "must be a finite number"})
                continue
            if spec["type"] == "integer" and not float(x).is_integer():
                errors.append({"field": f, "message": "must be a whole number"})
                continue
            if x < spec["min"] or x > spec["max"]:
                errors.append({"field": f, "message": f"must be between {spec['min']:,} and {spec['max']:,}"})
                continue
            row[f] = x
        if errors:
            raise InputError(errors)

        # fill missing specs from the selected model's typical values (training-set medians)
        typical = {}
        if isinstance(row.get("model"), str) and row.get("brand") in self.options["brands"]:
            typical = self.options["brands"][row["brand"]]["models"].get(row["model"], {}).get("typical", {})
        filled = []
        for f in ("mileage", "engine", "max_power", "seats"):
            if pd.isna(row[f]) and typical.get(f) is not None:
                row[f] = typical[f]
                filled.append(FEATURE_LABELS[f].lower())
        if filled:
            warnings.append(f"Used typical values for {row.get('model')}: {', '.join(filled)}.")
        still = [FEATURE_LABELS[f].lower() for f in ("mileage", "engine", "max_power", "seats") if pd.isna(row[f])]
        if still:
            warnings.append(f"Missing {', '.join(still)} - imputed with training medians, which lowers accuracy.")

        # same domain rule as training: implausible odometer -> missing
        if not pd.isna(row["km_driven"]) and row["km_driven"] / max(row["vehicle_age"], 1) > MAX_KM_PER_YEAR:
            warnings.append(f"{row['km_driven']:,.0f} km in {row['vehicle_age']:.0f} years exceeds "
                            f"{MAX_KM_PER_YEAR:,} km/year; treated as an unreliable odometer reading.")
            row["km_driven"] = np.nan

        # extrapolation warning
        rng = self.metadata["training_ranges"]
        outside = [FEATURE_LABELS[f].lower() for f in NUMERIC
                   if not pd.isna(row[f]) and not (rng[f]["min"] <= row[f] <= rng[f]["max"])]
        if outside:
            warnings.append(f"Outside the range seen in training: {', '.join(outside)}. Treat the estimate with caution.")
        return row, warnings

    # ------------------------------------------------------------------ prediction
    def _interval(self, median_pred: float) -> dict:
        edges = [e if e is not None else math.inf for e in self.interval["band_edges_rupees"]]
        band = int(np.digitize([median_pred], edges[1:-1])[0])
        q = self.interval["band_log_halfwidth"][band]
        return {"low": float(median_pred * math.exp(-q)), "high": float(median_pred * math.exp(q)),
                "level": self.interval["level"], "method": self.interval["method"],
                "validated_test_coverage": self.interval["test_coverage_by_band_pct"][band]}

    def _factors(self, X: pd.DataFrame, top: int = 6) -> tuple[list[dict], float | None]:
        if not self._can_shap:
            return [], None
        contrib, base = shap_contributions(self.model, X)
        c = contrib.iloc[0]
        c = c.reindex(c.abs().sort_values(ascending=False).index)
        out = []
        for feat, val in c.head(top).items():
            if feat in X.columns:
                raw_val = X.iloc[0][feat]
            elif feat == "km_per_year":
                raw_val = X.iloc[0]["km_driven"] / max(X.iloc[0]["vehicle_age"], 1)
            elif feat == "bhp_per_litre":
                raw_val = X.iloc[0]["max_power"] / (X.iloc[0]["engine"] / 1000)
            else:
                raw_val = None
            out.append({"feature": feat, "label": FEATURE_LABELS.get(feat, feat),
                        "value": None if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)) else
                        (raw_val.item() if hasattr(raw_val, "item") else raw_val),
                        "log_contribution": float(val), "effect_pct": float((math.exp(val) - 1) * 100),
                        "direction": "up" if val > 0 else "down"})
        return out, float(math.expm1(base[0]))

    def predict(self, payload: dict[str, Any]) -> dict:
        row, warnings = self.validate(payload)
        X = pd.DataFrame([row], columns=RAW_FEATURES)
        median_pred = float(max(self.model.predict(X)[0], 1.0))
        point = median_pred * self.smear
        factors, baseline = self._factors(X)
        return {
            "price": round(point, -3),
            "price_exact": point,
            "currency": "INR",
            "interval": self._interval(median_pred),
            "factors": factors,
            "baseline_price": baseline,
            "inputs_used": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()},
            "warnings": warnings,
            "model_version": self.metadata["model_version"],
            "model_name": self.metadata["final_model"],
        }


@lru_cache(maxsize=1)
def get_predictor(artifact_dir: str = str(ARTIFACT_DIR)) -> CarPricePredictor:
    return CarPricePredictor(artifact_dir)


if __name__ == "__main__":
    print(json.dumps(get_predictor().predict(json.loads(sys.argv[1])), indent=2, default=str))

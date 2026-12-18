"""Regression metrics, all computed on the original rupee scale."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score


def rmsle(y_true, y_pred) -> float:
    y_pred = np.clip(np.asarray(y_pred, float), 0, None)  # RMSLE needs non-negative predictions
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(np.asarray(y_true, float))) ** 2)))


def regression_report(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true  # min price is Rs 40,000, so MAPE is well defined
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "RMSLE": rmsle(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE": float(ape.mean() * 100),
        "MdAPE": float(np.median(ape) * 100),
        "Within10pct": float((ape <= 0.10).mean() * 100),
    }


# Lower is better -> greater_is_better=False (sklearn negates it).
rmsle_scorer = make_scorer(rmsle, greater_is_better=False)

METRIC_NOTES = {
    "MAE": "Average absolute error in rupees - 'how far off is a typical estimate'.",
    "MSE": "Mean squared error (rupees squared) - the quantity least-squares models minimise; not interpretable directly.",
    "RMSE": "Square root of MSE, in rupees - punishes large misses (mostly on expensive cars) more than MAE.",
    "RMSLE": "RMSE of log(1+price) - a relative error: being Rs 50k off on a Rs 3L car counts like Rs 5L off on a Rs 30L car. Primary selection metric.",
    "R2": "Share of price variance explained. Unitless; says nothing about rupee error on its own.",
    "MAPE": "Mean absolute percentage error. Safe here because the cheapest car is Rs 40,000 (no near-zero prices).",
    "MdAPE": "Median absolute percentage error - the typical relative miss, robust to a few bad cases.",
    "Within10pct": "Share of cars whose estimate is within +/-10% of the listed price.",
}

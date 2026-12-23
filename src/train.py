"""Reproducible training pipeline for the used-car price model.

Run from the repository root:
    python -m src.train            # full run (~15-25 min on 2 CPU cores)
    python -m src.train --quick    # smoke run with small models (CI / tests)

Protocol (no test-set information is used for any decision):
  1. Clean with fixed domain rules -> stratified 80/20 split (seed 42).
  2. Every experiment = 5-fold CV on the TRAINING set only, same folds for all.
  3. Model, features, target transform, loss, hyperparameters, smearing and
     interval method are all chosen from CV results.
  4. The held-out test set is scored once at the end, for reporting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,  # noqa: E402
                              HistGradientBoostingRegressor, RandomForestRegressor)
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from .explain import FEATURE_LABELS, shap_contributions, supports_shap  # noqa: E402
from .models import CatBoostNative  # noqa: E402
from .metrics import METRIC_NOTES, regression_report, rmsle_scorer  # noqa: E402
from .preprocessing import (CATEGORICAL, NUMERIC, RANDOM_STATE, RAW_FEATURES, TARGET,  # noqa: E402
                            build_pipeline, clean_dataset, load_raw)

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:  # CatBoost is optional
    HAS_CATBOOST = False

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cardekho_dataset.csv"
ART = ROOT / "artifacts"
REP = ROOT / "reports"
FIG = REP / "figures"
FRONT_PUBLIC = ROOT / "frontend" / "public"
MODEL_VERSION = "2.0.0"
INTERVAL_LEVEL = 0.80

# Validated reference palette (light mode, for static report figures).
C1, C2, C3, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"

log = print


# --------------------------------------------------------------------------- helpers
def style_ax(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130, facecolor="white")
    plt.close(fig)


def make_models(quick: bool) -> dict:
    """name -> (estimator, kind, native_cat)."""
    n = 60 if quick else None
    models = {
        "Dummy (median)": (DummyRegressor(strategy="median"), "linear", False),
        "Linear Regression": (LinearRegression(), "linear", False),
        "Ridge": (Ridge(alpha=1.0), "linear", False),
        "Lasso": (Lasso(alpha=5e-4, max_iter=20000), "linear", False),
        "ElasticNet": (ElasticNet(alpha=5e-4, l1_ratio=0.5, max_iter=20000), "linear", False),
        "Decision Tree": (DecisionTreeRegressor(min_samples_leaf=5, random_state=RANDOM_STATE), "tree", False),
        "Random Forest": (RandomForestRegressor(n_estimators=n or 300, max_features=0.5, n_jobs=-1,
                                                random_state=RANDOM_STATE), "tree", False),
        "Extra Trees": (ExtraTreesRegressor(n_estimators=n or 300, max_features=0.5, min_samples_leaf=2,
                                            n_jobs=-1, random_state=RANDOM_STATE), "tree", False),
        "Gradient Boosting": (GradientBoostingRegressor(n_estimators=n or 400, learning_rate=0.05, max_depth=4,
                                                        subsample=0.8, random_state=RANDOM_STATE), "tree", False),
        "HistGradientBoosting": (HistGradientBoostingRegressor(max_iter=n or 500, learning_rate=0.05,
                                                               random_state=RANDOM_STATE), "tree", False),
        "XGBoost": (XGBRegressor(n_estimators=n or 600, learning_rate=0.05, max_depth=6, subsample=0.8,
                                 colsample_bytree=0.8, n_jobs=2, random_state=RANDOM_STATE), "tree", False),
    }
    if HAS_CATBOOST:
        models["CatBoost (native categorical)"] = (CatBoostNative(iterations=n or 1000), "tree", True)
        models["CatBoost (one-hot + target enc.)"] = (CatBoostRegressor(
            iterations=n or 1000, learning_rate=0.05, depth=6, verbose=0, thread_count=2,
            random_seed=RANDOM_STATE, allow_writing_files=False), "tree", False)
    return models


def cv_evaluate(pipe, X, y, folds) -> tuple[dict, np.ndarray]:
    """Manual K-fold so we get rupee-scale metrics per fold, fit time and OOF predictions."""
    oof = np.zeros(len(y))
    per_fold, times = [], []
    for tr, va in folds.split(X):
        m = clone(pipe)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y.iloc[tr])
        times.append(time.perf_counter() - t0)
        p = np.clip(np.nan_to_num(m.predict(X.iloc[va]), nan=1.0, posinf=1e9), 1, 1e9)
        oof[va] = p
        per_fold.append(regression_report(y.iloc[va], p))
    df = pd.DataFrame(per_fold)
    out = {f"{k}_mean": float(df[k].mean()) for k in df.columns}
    out.update({f"{k}_std": float(df[k].std()) for k in df.columns})
    out["fit_seconds"] = float(np.mean(times))
    return out, oof


def to_md(df: pd.DataFrame) -> str:
    rows = [[f"{v:,.1f}" if isinstance(v, (float, np.floating)) else str(v) for v in r] for r in df.itertuples(index=False)]
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)


def conformal_q(abs_resid: np.ndarray, level: float) -> float:
    n = len(abs_resid)
    k = min(n, int(np.ceil((n + 1) * level)))
    return float(np.sort(abs_resid)[k - 1])


def param_space(name: str, objective_params: dict, log_target: bool = True) -> dict | None:
    p = "regressor__model__" if log_target else "model__"
    spaces = {
        "XGBoost": {
            "n_estimators": [400, 700, 1000, 1500], "learning_rate": [0.02, 0.03, 0.05, 0.08],
            "max_depth": [4, 5, 6, 7, 8], "min_child_weight": [1, 3, 5],
            "subsample": [0.7, 0.8, 0.9, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
            "reg_lambda": [0.5, 1, 3, 10], "reg_alpha": [0, 0.01, 0.1],
        },
        "CatBoost (native categorical)": {
            "iterations": [800, 1200, 1600], "learning_rate": [0.03, 0.05, 0.08],
            "depth": [4, 6, 8], "l2_leaf_reg": [1, 3, 5, 10], "bagging_temperature": [0, 0.5, 1],
        },
        "CatBoost (one-hot + target enc.)": {
            "iterations": [800, 1200, 1600], "learning_rate": [0.03, 0.05, 0.08],
            "depth": [4, 6, 8], "l2_leaf_reg": [1, 3, 5, 10], "bagging_temperature": [0, 0.5, 1],
        },
        "Random Forest": {
            "n_estimators": [300, 500], "max_features": [0.3, 0.5, 0.7, 1.0],
            "min_samples_leaf": [1, 2, 4], "min_samples_split": [2, 5, 10], "max_depth": [None, 20, 30],
        },
        "Extra Trees": {
            "n_estimators": [300, 500], "max_features": [0.3, 0.5, 0.7, 1.0],
            "min_samples_leaf": [1, 2, 4], "min_samples_split": [2, 5, 10], "max_depth": [None, 20, 30],
        },
        "HistGradientBoosting": {
            "max_iter": [300, 600, 1000], "learning_rate": [0.03, 0.05, 0.1],
            "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [10, 20, 40], "l2_regularization": [0, 0.1, 1],
        },
        "Gradient Boosting": {
            "n_estimators": [300, 500, 800], "learning_rate": [0.03, 0.05, 0.1], "max_depth": [3, 4, 5, 6],
            "min_samples_leaf": [1, 5, 10], "subsample": [0.7, 0.8, 1.0],
        },
    }
    if name not in spaces:
        return None
    s = {p + k: v for k, v in spaces[name].items()}
    s.update({p + k: [v] for k, v in objective_params.items()})
    return s


def objective_variants(name: str) -> dict:
    """Loss functions to compare for a model family: label -> (param overrides, log_target)."""
    if name == "XGBoost":
        return {
            "Squared error (log target)": ({"objective": "reg:squarederror"}, True),
            "Pseudo-Huber (centred log target)": ({"objective": "reg:pseudohubererror", "huber_slope": 0.2}, "centred"),
            "Absolute error (log target)": ({"objective": "reg:absoluteerror"}, True),
            "Squared error (raw rupees)": ({"objective": "reg:squarederror"}, False),
        }
    if name.startswith("CatBoost"):
        return {
            "Squared error (log target)": ({"loss_function": "RMSE"}, True),
            "Huber (centred log target)": ({"loss_function": "Huber:delta=0.2"}, "centred"),
            "Absolute error (log target)": ({"loss_function": "MAE"}, True),
            "Squared error (raw rupees)": ({"loss_function": "RMSE"}, False),
        }
    if name == "HistGradientBoosting":
        return {
            "Squared error (log target)": ({"loss": "squared_error"}, True),
            "Absolute error (log target)": ({"loss": "absolute_error"}, True),
            "Squared error (raw rupees)": ({"loss": "squared_error"}, False),
            "Gamma deviance (raw rupees)": ({"loss": "gamma"}, False),
        }
    return {}


# --------------------------------------------------------------------------- main
def main(quick: bool = False):
    t_start = time.perf_counter()
    for d in (ART, REP, FIG, FRONT_PUBLIC):
        d.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    # ---------------- 1. load + clean
    raw = load_raw(DATA)
    data_sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    df, crep = clean_dataset(raw)
    log(f"[clean] {crep}")
    X, y = df[RAW_FEATURES], df[TARGET]

    # ---------------- 2. split (stratified on price deciles so both sets span all price levels)
    bins = pd.qcut(np.log(y), 10, labels=False)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=bins)
    log(f"[split] train={len(X_tr)} test={len(X_te)}")
    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ---------------- 3. EDA on TRAINING data only (thresholds are never used to filter)
    tr = X_tr.assign(selling_price=y_tr)
    outlier_rows = []
    for c in NUMERIC + [TARGET]:
        s = tr[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_rows.append({"feature": c, "q1": q1, "q3": q3, "iqr_low": q1 - 1.5 * iqr, "iqr_high": q3 + 1.5 * iqr,
                             "n_iqr_outliers": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
                             "p1": s.quantile(0.01), "p99": s.quantile(0.99), "min": s.min(), "max": s.max()})
    outlier_df = pd.DataFrame(outlier_rows)
    outlier_df.to_csv(REP / "outlier_analysis.csv", index=False)
    top_price = tr.nlargest(10, TARGET)[["brand", "model", "vehicle_age", "km_driven", "max_power", TARGET]]
    top_price.to_csv(REP / "top_priced_listings.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, c, lab in zip(axes, [TARGET, "km_driven", "max_power"], ["Selling price (Rs lakh)", "Km driven (thousand)", "Max power (bhp)"]):
        scale = 1e5 if c == TARGET else (1e3 if c == "km_driven" else 1)
        ax.boxplot(tr[c].dropna() / scale, vert=False, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#cce3fd", color=C1), medianprops=dict(color=INK),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=C1, markeredgecolor="none", alpha=0.4),
                   whiskerprops=dict(color=C1), capprops=dict(color=C1))
        style_ax(ax, xlabel=lab)
        ax.set_yticks([])
    axes[0].set_title("IQR outliers (training set) - kept, they are genuine luxury / high-use cars", loc="left",
                      fontsize=11, fontweight="bold", color=INK)
    savefig(fig, "outliers_boxplots.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].hist(y_tr / 1e5, bins=60, color=C1, edgecolor="white", linewidth=0.5)
    style_ax(axes[0], f"Selling price - skew {y_tr.skew():.2f}", "Rs lakh", "Cars")
    axes[1].hist(np.log1p(y_tr), bins=60, color=C1, edgecolor="white", linewidth=0.5)
    style_ax(axes[1], f"log(1 + price) - skew {np.log1p(y_tr).skew():.2f}", "log rupees", "Cars")
    savefig(fig, "target_distribution.png")

    num_tr = tr[NUMERIC + [TARGET]].dropna()
    corr = num_tr.corr()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=9)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 else INK)
    ax.set_title("Correlation (training set)", loc="left", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)
    savefig(fig, "correlation_matrix.png")

    # VIF via auxiliary regressions (no statsmodels dependency)
    from sklearn.linear_model import LinearRegression as _LR
    feats = num_tr[NUMERIC]
    vif = {}
    for c in NUMERIC:
        others = feats.drop(columns=c)
        r2 = _LR().fit(others, feats[c]).score(others, feats[c])
        vif[c] = float(1 / max(1 - r2, 1e-9))
    log(f"[eda] VIF {vif}")

    # ---------------- 4. model comparison (same folds, log target, all features)
    models = make_models(quick)
    if quick:
        models = {k: v for k, v in models.items() if k in ("Dummy (median)", "Ridge", "XGBoost", "CatBoost (one-hot + target enc.)")}
    comparison, oofs = [], {}
    for name, (est, kind, native) in models.items():
        pipe = build_pipeline(est, kind=kind, native_cat=native)
        res, oof = cv_evaluate(pipe, X_tr, y_tr, folds)
        res["model"] = name
        comparison.append(res)
        oofs[name] = oof
        log(f"[cv] {name:34s} RMSLE {res['RMSLE_mean']:.4f}  MAE {res['MAE_mean']:>9,.0f}  "
            f"R2 {res['R2_mean']:.4f}  fit {res['fit_seconds']:.1f}s")
    comp = pd.DataFrame(comparison).sort_values("RMSLE_mean").reset_index(drop=True)
    comp.to_csv(REP / "model_comparison_cv.csv", index=False)

    # Every model with a search space is a candidate; the top two by CV RMSLE are tuned
    tunable = [m for m in comp["model"] if param_space(m, {}) is not None]
    top2 = tunable[:2]
    best_family = top2[0]
    log(f"[select] top-2 families for tuning: {top2}")

    # ---------------- 5. feature-engineering ablation on the best family
    est0, kind0, native0 = models[best_family]
    ablation = []
    for label, use_model, eng in [("Original features (brand only, no model)", False, False),
                                  ("+ model (target/native encoded)", True, False),
                                  ("+ engineered (km/year, bhp/litre)", False, True),
                                  ("+ model + engineered (final)", True, True)]:
        if native0 and not use_model:
            # native CatBoost: drop the model column by passing it as constant
            pipe = build_pipeline(est0, kind0, use_model=True, engineered=eng, native_cat=True)
            Xa = X_tr.assign(model="__dropped__")
        else:
            pipe = build_pipeline(est0, kind0, use_model=use_model, engineered=eng, native_cat=native0)
            Xa = X_tr
        res, _ = cv_evaluate(pipe, Xa, y_tr, folds)
        res["features"] = label
        ablation.append(res)
        log(f"[ablation] {label:44s} RMSLE {res['RMSLE_mean']:.4f}  MAE {res['MAE_mean']:,.0f}")
    abl = pd.DataFrame(ablation)
    abl.to_csv(REP / "feature_ablation_cv.csv", index=False)
    best_feat = abl.sort_values("RMSLE_mean").iloc[0]["features"]
    use_model_final = "model" in best_feat or "final" in best_feat
    eng_final = "engineered" in best_feat or "final" in best_feat
    log(f"[ablation] chosen: {best_feat}")

    # ---------------- 6. loss function / target transform comparison on best family
    losses = []
    best_obj, best_obj_log, best_obj_centred = {}, True, False
    for label, (params, log_t) in objective_variants(best_family).items():
        e = clone(est0).set_params(**params)
        pipe = build_pipeline(e, kind0, use_model=use_model_final, engineered=eng_final, log_target=bool(log_t),
                              native_cat=native0, centred=log_t == "centred")
        res, _ = cv_evaluate(pipe, X_tr, y_tr, folds)
        res["objective"] = label
        res["params"] = json.dumps(params)
        res["log_target"] = bool(log_t)
        res["centred"] = log_t == "centred"
        losses.append(res)
        log(f"[loss] {label:32s} RMSLE {res['RMSLE_mean']:.4f}  MAE {res['MAE_mean']:,.0f}  RMSE {res['RMSE_mean']:,.0f}")
    # Cross-check: CatBoost's Huber/MAE losses start from 0 (no boost_from_average for Huber), which can
    # stall on a log target near 13. XGBoost initialises from the data, so it gives a fair Huber comparison.
    if best_family.startswith("CatBoost"):
        for label, params in [("XGBoost cross-check: squared error (log)", {"objective": "reg:squarederror"}),
                              ("XGBoost cross-check: pseudo-Huber (centred log)", {"objective": "reg:pseudohubererror",
                                                                                   "huber_slope": 0.2})]:
            e = clone(models["XGBoost"][0]).set_params(**params)
            res, _ = cv_evaluate(build_pipeline(e, "tree", use_model=use_model_final, engineered=eng_final,
                                                centred="Huber" in label), X_tr, y_tr, folds)
            res.update(objective=label, params=json.dumps(params), log_target=True, cross_check=True)
            losses.append(res)
            log(f"[loss] {label:32s} RMSLE {res['RMSLE_mean']:.4f}  MAE {res['MAE_mean']:,.0f}")
    if losses:
        lossdf = pd.DataFrame(losses)
        lossdf["cross_check"] = lossdf.get("cross_check", False)
        lossdf["cross_check"] = lossdf["cross_check"].fillna(False).astype(bool)
        lossdf = lossdf.sort_values("RMSLE_mean").reset_index(drop=True)
        lossdf.to_csv(REP / "loss_function_comparison_cv.csv", index=False)
        own = lossdf[~lossdf.cross_check].reset_index(drop=True)
        best_obj = json.loads(own.iloc[0]["params"])
        best_obj_log = bool(own.iloc[0]["log_target"])
        best_obj_centred = bool(own.iloc[0]["centred"])
        log(f"[loss] chosen: {own.iloc[0]['objective']}")
    else:
        lossdf = pd.DataFrame()

    # ---------------- 7. hyperparameter tuning (randomised, then focused) on the top-2 families
    tuning = {}
    for fam in top2:
        est, kind, native = models[fam]
        obj = best_obj if fam == best_family else {}
        logt = best_obj_log if fam == best_family else True
        centred = best_obj_centred if fam == best_family else False
        base_pipe = build_pipeline(clone(est).set_params(**obj), kind, use_model=use_model_final,
                                   engineered=eng_final, log_target=logt, native_cat=native, centred=centred)
        fit_s = float(comp.loc[comp.model == fam, "fit_seconds"].iloc[0])
        budget = 120 if quick else 600  # seconds per family for the random search
        # search spaces include configs ~3x costlier than the defaults timed above
        n_iter = int(np.clip(budget / max(fit_s * 5 * 3, 1e-3), 4 if quick else 8, 20))
        space = param_space(fam, {}, logt)
        if quick:  # smoke run: tiny ensembles, 3 draws
            space = {k: ([60] if k.split("__")[-1] in ("n_estimators", "iterations", "max_iter") else v)
                     for k, v in space.items()}
            n_iter = 3
        t0 = time.perf_counter()
        rs = RandomizedSearchCV(base_pipe, space, n_iter=n_iter, cv=folds, scoring=rmsle_scorer,
                                random_state=RANDOM_STATE, n_jobs=1, refit=False)
        rs.fit(X_tr, y_tr)
        best = rs.best_params_
        # focused stage: perturb the learning-rate / depth (or leaf) parameters around the best point
        focus = {}
        for k, v in best.items():
            short = k.split("__")[-1]
            if short == "learning_rate":
                focus[k] = sorted({round(v * 0.7, 4), v, round(v * 1.3, 4)})
            elif short in ("max_depth", "depth") and v is not None:
                focus[k] = sorted({max(2, v - 1), v, v + 1})
            elif short in ("min_samples_leaf",):
                focus[k] = sorted({max(1, v // 2), v, v * 2})
            else:
                focus[k] = [v]
        gs = GridSearchCV(base_pipe, focus, cv=folds, scoring=rmsle_scorer, n_jobs=1, refit=False)
        gs.fit(X_tr, y_tr)
        final_params = gs.best_params_ if -gs.best_score_ < -rs.best_score_ else best
        tuned_pipe = clone(base_pipe).set_params(**final_params)
        res, oof = cv_evaluate(tuned_pipe, X_tr, y_tr, folds)
        tuning[fam] = {
            "random_search_iters": n_iter, "random_search_best_rmsle": float(-rs.best_score_),
            "focused_grid_size": int(np.prod([len(v) for v in focus.values()])),
            "focused_best_rmsle": float(-gs.best_score_),
            "best_params": {k.split("__")[-1]: (v if not isinstance(v, np.generic) else v.item())
                            for k, v in final_params.items()},
            "cv": res, "tuning_seconds": float(time.perf_counter() - t0),
            "pipe": tuned_pipe, "oof": oof,
        }
        log(f"[tune] {fam}: {n_iter} random + {tuning[fam]['focused_grid_size']} focused -> "
            f"CV RMSLE {res['RMSLE_mean']:.4f} MAE {res['MAE_mean']:,.0f} ({tuning[fam]['tuning_seconds']:.0f}s)")

    # ---------------- 8. final selection on CV (RMSLE primary, MAE tie-break within 1%)
    ranked = sorted(tuning.items(), key=lambda kv: kv[1]["cv"]["RMSLE_mean"])
    final_name, final = ranked[0]
    if len(ranked) > 1:
        a, b = ranked[0][1]["cv"], ranked[1][1]["cv"]
        if b["RMSLE_mean"] <= a["RMSLE_mean"] * 1.01 and b["MAE_mean"] < a["MAE_mean"]:
            final_name, final = ranked[1]
    log(f"[select] final model: {final_name}")
    final_pipe = final["pipe"]
    oof = final["oof"]

    # ---------------- 9. retransformation bias: Duan smearing, decided on OOF predictions
    log_resid = np.log1p(y_tr.values) - np.log1p(oof)
    smear = float(np.mean(np.exp(log_resid)))
    base_oof = regression_report(y_tr, oof)
    smear_oof = regression_report(y_tr, oof * smear)
    use_smearing = smear_oof["MAE"] < base_oof["MAE"] and smear_oof["RMSE"] < base_oof["RMSE"]
    log(f"[smearing] factor {smear:.4f}; OOF MAE {base_oof['MAE']:,.0f} -> {smear_oof['MAE']:,.0f}, "
        f"RMSE {base_oof['RMSE']:,.0f} -> {smear_oof['RMSE']:,.0f}; apply={use_smearing}")

    # ---------------- 10. prediction intervals: split-conformal on OOF log residuals,
    #                      Mondrian (per predicted-price band) so width adapts to price level
    abs_res = np.abs(log_resid)
    band_edges = np.quantile(oof, [0, 0.25, 0.5, 0.75, 1.0])
    band_edges[0], band_edges[-1] = 0, np.inf
    oof_band = np.digitize(oof, band_edges[1:-1])
    q_global = conformal_q(abs_res, INTERVAL_LEVEL)
    q_band = [conformal_q(abs_res[oof_band == b], INTERVAL_LEVEL) for b in range(4)]
    # compare with quantile regression (HGB, log target) on the same folds - OOF only
    qr_cov, qr_width = np.nan, np.nan
    try:
        lo_hi = []
        for a in ((1 - INTERVAL_LEVEL) / 2, 1 - (1 - INTERVAL_LEVEL) / 2):
            qp = build_pipeline(HistGradientBoostingRegressor(loss="quantile", quantile=a, max_iter=60 if quick else 400,
                                                              learning_rate=0.05, random_state=RANDOM_STATE),
                                "tree", use_model=use_model_final, engineered=eng_final)
            _, o = cv_evaluate(qp, X_tr, y_tr, folds)
            lo_hi.append(o)
        qr_cov = float(np.mean((y_tr.values >= lo_hi[0]) & (y_tr.values <= lo_hi[1])) * 100)
        qr_width = float(np.median((lo_hi[1] - lo_hi[0]) / y_tr.values) * 100)
    except Exception as e:  # pragma: no cover
        log(f"[interval] quantile comparison skipped: {e}")
    oof_cov_mondrian = float(np.mean(abs_res <= np.array(q_band)[oof_band]) * 100)
    log(f"[interval] OOF coverage conformal-Mondrian {oof_cov_mondrian:.1f}% vs quantile-HGB {qr_cov:.1f}% "
        f"(target {INTERVAL_LEVEL*100:.0f}%)")

    # ---------------- 11. refit-free final model: tuned pipeline fitted on the full training set
    t0 = time.perf_counter()
    final_pipe.fit(X_tr, y_tr)
    final_fit_s = time.perf_counter() - t0

    def predict_final(Xq):
        return np.clip(final_pipe.predict(Xq), 1, None) * (smear if use_smearing else 1.0)

    # ---------------- 12. ONE look at the test set (reporting only)
    p_te = predict_final(X_te)
    test_metrics = regression_report(y_te, p_te)
    median_te = np.clip(final_pipe.predict(X_te), 1, None)
    te_band = np.digitize(median_te, band_edges[1:-1])
    qb = np.array(q_band)[te_band]
    lo, hi = median_te * np.exp(-qb), median_te * np.exp(qb)
    covered = (y_te.values >= lo) & (y_te.values <= hi)
    lo_g, hi_g = median_te * np.exp(-q_global), median_te * np.exp(q_global)
    interval_report = {
        "method": "Split-conformal (Mondrian by predicted-price band) on out-of-fold log residuals",
        "level": INTERVAL_LEVEL,
        "band_edges_rupees": [float(x) if np.isfinite(x) else None for x in band_edges],
        "band_log_halfwidth": q_band,
        "global_log_halfwidth": q_global,
        "oof_coverage_pct": oof_cov_mondrian,
        "test_coverage_pct": float(covered.mean() * 100),
        "test_coverage_global_pct": float(np.mean((y_te.values >= lo_g) & (y_te.values <= hi_g)) * 100),
        "test_coverage_by_band_pct": [float(covered[te_band == b].mean() * 100) for b in range(4)],
        "median_relative_width_pct": float(np.median((hi - lo) / median_te) * 100),
        "quantile_regression_oof_coverage_pct": qr_cov,
        "quantile_regression_median_width_pct": qr_width,
    }
    log(f"[test] {json.dumps({k: round(v, 4) for k, v in test_metrics.items()})}")
    log(f"[test] interval coverage {interval_report['test_coverage_pct']:.1f}% "
        f"(by band {[round(c, 1) for c in interval_report['test_coverage_by_band_pct']]})")

    # tuned runner-up + untuned original-notebook model on test, for the record (not used to choose)
    test_table = []
    for fam, t in tuning.items():
        pp = t["pipe"] if fam == final_name else clone(t["pipe"]).fit(X_tr, y_tr)
        pr = predict_final(X_te) if fam == final_name else np.clip(pp.predict(X_te), 1, None)
        test_table.append({"model": fam + (" (final)" if fam == final_name else ""), **regression_report(y_te, pr)})
    pd.DataFrame(test_table).to_csv(REP / "test_set_results.csv", index=False)

    # ---------------- 13. explainability
    perm = permutation_importance(final_pipe, X_te, y_te, scoring=rmsle_scorer, n_repeats=3 if quick else 5,
                                  random_state=RANDOM_STATE, n_jobs=1)
    perm_df = pd.DataFrame({"feature": RAW_FEATURES, "importance": perm.importances_mean,
                            "std": perm.importances_std}).sort_values("importance", ascending=False)
    perm_df.to_csv(REP / "permutation_importance.csv", index=False)

    shap_df = None
    if supports_shap(final_pipe):
        sample = X_te.sample(min(1500, len(X_te)), random_state=RANDOM_STATE)
        contrib, _ = shap_contributions(final_pipe, sample)
        shap_df = contrib.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
        shap_df.columns = ["feature", "mean_abs_shap"]
        shap_df.to_csv(REP / "shap_importance.csv", index=False)

    fig, axes = plt.subplots(1, 2 if shap_df is not None else 1, figsize=(13 if shap_df is not None else 7, 4.6))
    axes = np.atleast_1d(axes)
    pdp = perm_df.iloc[::-1]
    axes[0].barh([FEATURE_LABELS[f] for f in pdp.feature], pdp.importance, xerr=pdp["std"], color=C1, height=0.6,
                 error_kw=dict(ecolor=INK2, lw=1))
    style_ax(axes[0], "Permutation importance (test set)", "Increase in RMSLE when shuffled")
    axes[0].grid(axis="x", color=GRID)
    axes[0].grid(axis="y", visible=False)
    if shap_df is not None:
        sd = shap_df.iloc[::-1]
        axes[1].barh([FEATURE_LABELS.get(f, f) for f in sd.feature], sd.mean_abs_shap, color=C1, height=0.6)
        style_ax(axes[1], "Mean |SHAP| (log-price units)", "Average absolute contribution")
        axes[1].grid(axis="x", color=GRID)
        axes[1].grid(axis="y", visible=False)
    savefig(fig, "feature_importance.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    ax.scatter(y_te / 1e5, p_te / 1e5, s=9, alpha=0.35, color=C1, edgecolors="none")
    mx = max(y_te.max(), p_te.max()) / 1e5
    ax.plot([0.3, mx], [0.3, mx], color=C2, lw=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style_ax(ax, "Actual vs predicted (test, log axes)", "Actual (Rs lakh)", "Predicted (Rs lakh)")
    rel = (p_te - y_te.values) / y_te.values * 100
    ax = axes[1]
    ax.hist(np.clip(rel, -60, 60), bins=60, color=C1, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=C2, lw=1.5)
    style_ax(ax, "Relative error distribution", "(predicted - actual) / actual, % (clipped at +/-60)", "Cars")
    ax = axes[2]
    ax.scatter(p_te / 1e5, rel, s=9, alpha=0.35, color=C1, edgecolors="none")
    ax.axhline(0, color=C2, lw=1.5)
    ax.set_xscale("log")
    ax.set_ylim(-80, 80)
    style_ax(ax, "Residuals vs predicted", "Predicted (Rs lakh, log)", "Relative error %")
    savefig(fig, "residual_diagnostics.png")

    # error analysis by segment
    te = X_te.assign(actual=y_te.values, pred=p_te, ape=np.abs(rel))
    te["price_band"] = pd.cut(te.actual, [0, 3e5, 5e5, 8e5, 15e5, 30e5, np.inf],
                              labels=["<3L", "3-5L", "5-8L", "8-15L", "15-30L", ">30L"])
    te["age_group"] = pd.cut(te.vehicle_age, [-1, 3, 6, 10, 40], labels=["0-3 yrs", "4-6 yrs", "7-10 yrs", "11+ yrs"])
    seg_tables = {}
    for col in ["price_band", "fuel_type", "transmission_type", "age_group", "seller_type"]:
        g = te.groupby(col, observed=True).agg(n=("ape", "size"), MdAPE=("ape", "median"), MAE=(
            "actual", lambda s: float(np.mean(np.abs(te.loc[s.index, "pred"] - s))))).reset_index()
        seg_tables[col] = g
    bt = te.groupby("brand").agg(n=("ape", "size"), MdAPE=("ape", "median")).query("n >= 15").sort_values("MdAPE")
    seg_tables["brand"] = bt.reset_index()
    with open(REP / "error_analysis.md", "w") as f:
        for k, g in seg_tables.items():
            f.write(f"### By {k}\n\n" + to_md(g) + "\n\n")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    pb = seg_tables["price_band"]
    ax.bar(pb.price_band.astype(str), pb.MdAPE, color=C1, width=0.6)
    for i, (v, n) in enumerate(zip(pb.MdAPE, pb.n)):
        ax.text(i, v + 0.3, f"{v:.1f}%\nn={n}", ha="center", fontsize=8, color=INK2)
    style_ax(ax, "Median % error by actual price band (test)", "Listed price", "Median abs. % error")
    savefig(fig, "error_by_price_band.png")

    # model comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cd = comp.iloc[::-1]
    colors = [C2 if m == final_name else C1 for m in cd.model]
    axes[0].barh(cd.model, cd.RMSLE_mean, xerr=cd.RMSLE_std, color=colors, height=0.6, error_kw=dict(ecolor=INK2, lw=1))
    style_ax(axes[0], "5-fold CV RMSLE (lower is better)")
    axes[0].grid(axis="x", color=GRID)
    axes[0].grid(axis="y", visible=False)
    cd2 = cd[cd.model != "Dummy (median)"]
    axes[1].barh(cd2.model, cd2.MAE_mean / 1e3, color=[C2 if m == final_name else C1 for m in cd2.model], height=0.6)
    style_ax(axes[1], "5-fold CV MAE (Rs thousand)")
    axes[1].grid(axis="x", color=GRID)
    axes[1].grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    savefig(fig, "model_comparison.png")

    # ---------------- 14. save artifacts
    joblib.dump(final_pipe, ART / "model.joblib", compress=3)

    clean_tr = X_tr.assign(selling_price=y_tr)
    options = {"brands": {}, "fuel_type": sorted(X_tr.fuel_type.unique()),
               "transmission_type": sorted(X_tr.transmission_type.unique()),
               "seller_type": sorted(X_tr.seller_type.unique())}
    for b, g in clean_tr.groupby("brand"):
        models_ = {}
        for m, gm in g.groupby("model"):
            models_[m] = {
                "count": int(len(gm)),
                "fuel_types": sorted(gm.fuel_type.unique()),
                "transmissions": sorted(gm.transmission_type.unique()),
                "typical": {c: (float(gm[c].median()) if gm[c].notna().any() else None)
                            for c in ["mileage", "engine", "max_power", "seats"]},
            }
        options["brands"][b] = {"count": int(len(g)), "models": models_}

    schema = {
        "brand": {"type": "string", "required": True},
        "model": {"type": "string", "required": False, "note": "Unknown models fall back to brand-level behaviour"},
        "seller_type": {"type": "string", "required": True, "allowed": options["seller_type"]},
        "fuel_type": {"type": "string", "required": True, "allowed": options["fuel_type"]},
        "transmission_type": {"type": "string", "required": True, "allowed": options["transmission_type"]},
        "vehicle_age": {"type": "integer", "required": True, "min": 0, "max": 30, "unit": "years"},
        "km_driven": {"type": "number", "required": True, "min": 0, "max": 1_000_000, "unit": "km"},
        "mileage": {"type": "number", "required": False, "min": 3, "max": 40, "unit": "kmpl (km/kg for CNG)"},
        "engine": {"type": "number", "required": False, "min": 600, "max": 7000, "unit": "cc"},
        "max_power": {"type": "number", "required": False, "min": 30, "max": 700, "unit": "bhp"},
        "seats": {"type": "integer", "required": False, "min": 2, "max": 10},
    }
    training_ranges = {c: {"p1": float(X_tr[c].quantile(0.01)), "p99": float(X_tr[c].quantile(0.99)),
                           "min": float(X_tr[c].min()), "max": float(X_tr[c].max())} for c in NUMERIC}

    def clean_cv(d):
        return {k: v for k, v in d.items() if k.endswith("_mean") or k.endswith("_std") or k == "fit_seconds"}

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "final_model": final_name,
        "best_params": final["best_params"],
        "objective": best_obj if final_name == best_family else {},
        "target_transform": "log1p / expm1 (TransformedTargetRegressor)",
        "smearing": {"factor": smear, "applied": bool(use_smearing),
                     "oof_without": base_oof, "oof_with": smear_oof},
        "features": {"raw_inputs": RAW_FEATURES, "categorical": CATEGORICAL, "numeric": NUMERIC,
                     "engineered": ["km_per_year", "bhp_per_litre"] if eng_final else [],
                     "uses_model_column": bool(use_model_final), "labels": FEATURE_LABELS},
        "input_schema": schema,
        "training_ranges": training_ranges,
        "options": options,
        "interval": interval_report,
        "metrics": {"cv": clean_cv(final["cv"]), "test": test_metrics, "notes": METRIC_NOTES},
        "data": {"file": "data/cardekho_dataset.csv", "sha256": data_sha, "cleaning": crep.__dict__,
                 "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "split": "80/20 stratified on price deciles, seed 42",
                 "cv": "5-fold KFold(shuffle=True, random_state=42) on training set"},
        "selection_rule": "Lowest 5-fold CV RMSLE; if runner-up is within 1% RMSLE and has lower MAE, prefer it.",
        "fit_seconds": final_fit_s,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": __import__("xgboost").__version__,
                     "catboost": __import__("catboost").__version__ if HAS_CATBOOST else None,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (ART / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=float))

    experiments = {
        "model_comparison_cv": comp.to_dict(orient="records"),
        "feature_ablation_cv": abl.to_dict(orient="records"),
        "loss_comparison_cv": lossdf.to_dict(orient="records"),
        "tuning": {k: {kk: vv for kk, vv in v.items() if kk not in ("pipe", "oof")} for k, v in tuning.items()},
        "test_results": test_table,
        "vif": vif,
        "outliers": outlier_df.to_dict(orient="records"),
        "total_seconds": time.perf_counter() - t_start,
    }
    (REP / "experiments.json").write_text(json.dumps(experiments, indent=2, default=float))

    # ---------------- 15. analytics bundle for the frontend (real aggregates only)
    full = df.copy()

    def agg(col, min_n=1):
        g = full.groupby(col).selling_price.agg(["size", "median", "mean"]).reset_index()
        g = g[g["size"] >= min_n].sort_values("median", ascending=False)
        return [{"key": r[col], "count": int(r["size"]), "median": float(r["median"]), "mean": float(r["mean"])}
                for _, r in g.iterrows()]

    age = full.groupby("vehicle_age").selling_price.agg(["size", "median", lambda s: s.quantile(0.25),
                                                         lambda s: s.quantile(0.75)]).reset_index()
    age.columns = ["age", "count", "median", "p25", "p75"]
    age = age[age["count"] >= 20]
    kmb = pd.cut(full.km_driven, [0, 20e3, 40e3, 60e3, 80e3, 100e3, 130e3, 170e3, 1e7],
                 labels=["0-20k", "20-40k", "40-60k", "60-80k", "80-100k", "100-130k", "130-170k", "170k+"])
    km = full.groupby(kmb, observed=True).selling_price.agg(["size", "median"]).reset_index()
    eff = pd.cut(full.mileage, [0, 12, 15, 18, 21, 24, 40], labels=["<12", "12-15", "15-18", "18-21", "21-24", "24+"])
    effg = full.groupby(eff, observed=True).selling_price.agg(["size", "median"]).reset_index()
    edges = np.logspace(np.log10(full.selling_price.min()), np.log10(full.selling_price.max()), 30)
    hist, _ = np.histogram(full.selling_price, bins=edges)

    analytics = {
        "generated_at": metadata["trained_at"],
        "model_version": MODEL_VERSION,
        "overview": {"listings": int(len(full)), "raw_rows": crep.rows_raw, "brands": int(full.brand.nunique()),
                     "models": int(full.model.nunique()), "median_price": float(full.selling_price.median()),
                     "mean_price": float(full.selling_price.mean()), "min_price": float(full.selling_price.min()),
                     "max_price": float(full.selling_price.max()), "median_age": float(full.vehicle_age.median()),
                     "median_km": float(full.km_driven.median())},
        "brands": agg("brand", min_n=15),
        "fuel": agg("fuel_type"),
        "transmission": agg("transmission_type"),
        "seller": agg("seller_type"),
        "age_curve": age.to_dict(orient="records"),
        "km_curve": [{"bin": str(r.km_driven), "count": int(r["size"]), "median": float(r["median"])} for _, r in km.iterrows()],
        "mileage_curve": [{"bin": str(r.mileage), "count": int(r["size"]), "median": float(r["median"])} for _, r in effg.iterrows()],
        "price_hist": [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "count": int(hist[i])} for i in range(len(hist))],
        "model_comparison": [{"model": r.model, "RMSLE": r.RMSLE_mean, "RMSLE_std": r.RMSLE_std, "MAE": r.MAE_mean,
                              "RMSE": r.RMSE_mean, "R2": r.R2_mean, "MdAPE": r.MdAPE_mean, "fit_seconds": r.fit_seconds}
                             for r in comp.itertuples()],
        "tuned": [{"model": k, "RMSLE": v["cv"]["RMSLE_mean"], "MAE": v["cv"]["MAE_mean"], "R2": v["cv"]["R2_mean"],
                   "MdAPE": v["cv"]["MdAPE_mean"]} for k, v in tuning.items()],
        "feature_ablation": [{"features": r.features, "RMSLE": r.RMSLE_mean, "MAE": r.MAE_mean} for r in abl.itertuples()],
        "loss_comparison": [{"objective": r["objective"], "RMSLE": r["RMSLE_mean"], "MAE": r["MAE_mean"],
                             "RMSE": r["RMSE_mean"]} for r in lossdf.to_dict(orient="records")] if len(lossdf) else [],
        "permutation_importance": [{"feature": r.feature, "label": FEATURE_LABELS[r.feature],
                                    "importance": r.importance, "std": r["std"]} for _, r in perm_df.iterrows()],
        "shap_importance": ([{"feature": r.feature, "label": FEATURE_LABELS.get(r.feature, r.feature),
                              "value": r.mean_abs_shap} for _, r in shap_df.iterrows()] if shap_df is not None else []),
        "final": {"model": final_name, "cv": clean_cv(final["cv"]), "test": test_metrics, "interval": interval_report},
        "error_by_price_band": [{"band": str(r.price_band), "n": int(r.n), "MdAPE": float(r.MdAPE)}
                                for r in seg_tables["price_band"].itertuples()],
        "cleaning": crep.__dict__,
    }
    (FRONT_PUBLIC / "analytics.json").write_text(json.dumps(analytics, indent=1, default=float))
    (ART / "analytics.json").write_text(json.dumps(analytics, indent=1, default=float))
    log(f"[done] artifacts written in {time.perf_counter() - t_start:.0f}s")
    return metadata


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small models for a fast smoke run")
    main(quick=ap.parse_args().quick)

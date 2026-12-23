"""Data cleaning, feature engineering and preprocessing pipelines.

Everything that *learns* from data (imputation values, encodings, scaling,
infrequent-category thresholds) lives inside scikit-learn transformers, so it is
fitted on the training fold only and re-applied identically at inference time.

Cleaning rules in `clean_dataset` are fixed, documented domain rules — they are
not estimated from the data, so applying them before the train/test split does
not leak information.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

RANDOM_STATE = 42
TARGET = "selling_price"

# Raw input features the model consumes (what the API / UI asks for).
CATEGORICAL = ["brand", "model", "seller_type", "fuel_type", "transmission_type"]
NUMERIC = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
RAW_FEATURES = CATEGORICAL + NUMERIC

# Engineered features (added by FeatureEngineer).
ENGINEERED = ["km_per_year", "bhp_per_litre"]

LOW_CARD_CATS = ["brand", "seller_type", "fuel_type", "transmission_type"]
HIGH_CARD_CATS = ["model"]

# Domain rule: >75,000 km/year is ~205 km every day for years — not a plausible
# private-car odometer reading. Such readings are treated as missing (imputed),
# not used to drop the row, because the price itself is still valid.
MAX_KM_PER_YEAR = 75_000

BRAND_FIXES = {"ISUZU": "Isuzu"}


@dataclass
class CleaningReport:
    rows_raw: int = 0
    rows_final: int = 0
    exact_duplicates_removed: int = 0
    km_equal_to_price_set_missing: int = 0
    km_implausible_set_missing: int = 0
    seats_zero_set_missing: int = 0
    brand_labels_normalised: dict = field(default_factory=dict)
    dropped_columns: list = field(default_factory=list)


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply fixed, documented cleaning rules. Returns a new frame and a report."""
    rep = CleaningReport(rows_raw=len(df))
    df = df.copy()

    # 1. Pandas index saved as a column; car_name is exactly "brand model" (verified
    #    for 100% of rows) so it is redundant.
    drop = [c for c in ["Unnamed: 0", "car_name"] if c in df.columns]
    df = df.drop(columns=drop)
    rep.dropped_columns = drop

    # 2. Data types and label consistency.
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    for wrong, right in BRAND_FIXES.items():
        n = int((df["brand"] == wrong).sum())
        if n:
            rep.brand_labels_normalised[wrong] = {"to": right, "rows": n}
            df.loc[df["brand"] == wrong, "brand"] = right
    for c in NUMERIC + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    # 3. Exact duplicate listings (same car, same price) — the same ad scraped twice.
    #    Removing before the split also stops identical rows landing in both train and test.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    rep.exact_duplicates_removed = before - len(df)

    # 4. Invalid values -> NaN (imputed later inside the pipeline).
    seats0 = df["seats"] <= 0
    rep.seats_zero_set_missing = int(seats0.sum())
    df.loc[seats0, "seats"] = np.nan

    km_eq_price = df["km_driven"] == df[TARGET]  # price copied into the odometer field
    rep.km_equal_to_price_set_missing = int(km_eq_price.sum())
    df.loc[km_eq_price, "km_driven"] = np.nan

    kpy = df["km_driven"] / np.maximum(df["vehicle_age"], 1)
    implausible = kpy > MAX_KM_PER_YEAR
    rep.km_implausible_set_missing = int(implausible.sum())
    df.loc[implausible, "km_driven"] = np.nan

    rep.rows_final = len(df)
    return df, rep


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless feature construction (no fitted parameters -> no leakage).

    km_per_year   : usage intensity. Two 6-year-old cars with 60k km and 150k km
                    were used very differently; age and km alone don't capture the ratio.
    bhp_per_litre : specific output. Separates turbo / performance tunes from
                    economy engines of the same displacement.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.enabled:
            age = np.maximum(X["vehicle_age"].astype(float), 1.0)
            X["km_per_year"] = X["km_driven"].astype(float) / age
            X["bhp_per_litre"] = X["max_power"].astype(float) / (X["engine"].astype(float) / 1000.0)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else RAW_FEATURES
        return np.array(base + (ENGINEERED if self.enabled else []))


def _num_cols(engineered: bool) -> list[str]:
    return NUMERIC + (ENGINEERED if engineered else [])


def make_preprocessor(kind: str = "tree", use_model: bool = True, engineered: bool = True) -> ColumnTransformer:
    """kind='linear' adds log-compression + scaling; kind='tree' leaves numerics raw.

    - Low-cardinality categoricals: one-hot, brands with <20 training rows grouped
      as 'infrequent' (threshold applied to the training fold only); unseen
      categories at inference map to the infrequent bucket / all-zeros.
    - `model` (120 levels): TargetEncoder. sklearn's TargetEncoder.fit_transform
      uses internal 5-fold cross-fitting, so a row's encoding never sees its own
      target; unseen models fall back to the global mean.
    """
    num = _num_cols(engineered)
    if kind == "linear":
        skewed = [c for c in num if c in ("km_driven", "km_per_year", "engine", "max_power")]
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", ColumnTransformer([("log", FunctionTransformer(np.log1p), [num.index(c) for c in skewed])],
                                      remainder="passthrough")),
            ("scale", StandardScaler()),
        ])
    else:
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median"))])

    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)),
    ])
    transformers = [("num", num_pipe, num), ("cat", cat_pipe, LOW_CARD_CATS)]
    if use_model:
        te = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__unknown__")),
            ("te", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))),
        ])
        if kind == "linear":
            te.steps.append(("scale", StandardScaler()))
        transformers.append(("model_te", te, HIGH_CARD_CATS))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def make_native_cat_preprocessor(engineered: bool = True) -> ColumnTransformer:
    """For CatBoost's native categorical handling: impute only, keep strings, pandas output."""
    num = _num_cols(engineered)
    ct = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", SimpleImputer(strategy="constant", fill_value="__unknown__"), CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


# Fixed (not learned) centring constant for losses with bounded gradients (Huber): ln(Rs 4.4 lakh) ~ 13.
LOG_CENTRE = 13.0


def log1p_centred(y):
    return np.log1p(y) - LOG_CENTRE


def expm1_centred(z):
    return np.expm1(z + LOG_CENTRE)


def build_pipeline(estimator, kind: str = "tree", use_model: bool = True, engineered: bool = True,
                   log_target: bool = True, native_cat: bool = False, centred: bool = False):
    pre = make_native_cat_preprocessor(engineered) if native_cat else make_preprocessor(kind, use_model, engineered)
    pipe = Pipeline([("features", FeatureEngineer(enabled=engineered)), ("pre", pre), ("model", estimator)])
    if not log_target:
        return pipe
    if centred:
        return TransformedTargetRegressor(regressor=pipe, func=log1p_centred, inverse_func=expm1_centred,
                                          check_inverse=False)
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)

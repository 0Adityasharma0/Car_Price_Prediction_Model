"""sklearn-compatible wrapper around CatBoost with native categorical handling.

CatBoostRegressor(cat_features=...) does not survive sklearn's `clone()` round-trip,
which CV and hyperparameter search rely on. This wrapper detects categorical
(non-numeric) columns at fit time instead.
"""
from __future__ import annotations

from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, RegressorMixin


class CatBoostNative(RegressorMixin, BaseEstimator):
    def __init__(self, iterations=1000, learning_rate=0.05, depth=6, l2_leaf_reg=3.0, bagging_temperature=1.0,
                 loss_function="RMSE", thread_count=2, random_seed=42):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.bagging_temperature = bagging_temperature
        self.loss_function = loss_function
        self.thread_count = thread_count
        self.random_seed = random_seed

    def fit(self, X, y):
        from catboost import CatBoostRegressor
        self.cat_features_ = [c for c in X.columns if not is_numeric_dtype(X[c])]
        self.model_ = CatBoostRegressor(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, bagging_temperature=self.bagging_temperature,
            loss_function=self.loss_function, thread_count=self.thread_count, random_seed=self.random_seed,
            cat_features=self.cat_features_, verbose=0, allow_writing_files=False)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

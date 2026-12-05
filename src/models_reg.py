"""Regression pipelines and metrics for Question 3 (Communities and Crime).

Every model is a scikit-learn Pipeline, so each learned step (which sparse
columns to drop, imputation medians, scaling, feature ranking) is fitted on the
rows the pipeline is fitted on: the training partition, or the training folds
inside cross-validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import SEED

N_SPLITS = 5

# Columns with more than this share of missing values in the fitted rows are
# dropped by the "drop" strategy.
SPARSE_THRESHOLD = 0.5

# scikit-learn scorer names used in every cross-validation call (errors are
# returned negated by scikit-learn; ``cv_table`` flips the sign back).
REG_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

# Metric used for every model-selection decision.
SELECTION_SCORER = "neg_root_mean_squared_error"

REG_DISPLAY_NAMES = {
    "dummy": "Dummy (mean)",
    "ols": "OLS",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "tree": "Decision tree",
    "rf": "Random forest",
}


def make_reg_cv() -> KFold:
    """The one CV splitter used on the training partition."""
    return KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


class DropSparseColumns(BaseEstimator, TransformerMixin):
    """Drop columns whose missing share in the fitted rows exceeds ``threshold``."""

    def __init__(self, threshold: float = SPARSE_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.missing_share_ = X.isna().mean().to_numpy()
        self.keep_ = self.missing_share_ <= self.threshold
        return self

    def transform(self, X):
        return pd.DataFrame(X).loc[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.keep_]


def preprocessing_steps(missing: str = "drop", scale: bool = True) -> list[tuple]:
    """Steps shared by every model.

    missing="drop"             -> drop sparse columns, median-impute the rest
    missing="impute_indicator" -> keep all columns, median-impute and append a
                                  0/1 missing indicator per incomplete column
    """
    if missing == "drop":
        steps = [
            ("sparse", DropSparseColumns()),
            ("impute", SimpleImputer(strategy="median")),
        ]
    elif missing == "impute_indicator":
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    else:
        raise ValueError(f"Unknown missing-data strategy: {missing!r}")
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def build_reg(
    name: str,
    missing: str = "drop",
    select_k: int | None = None,
    poly_degree: int | None = None,
    **params,
) -> Pipeline:
    """Build one regression pipeline.

    ``select_k`` keeps the k features with the highest univariate F statistic,
    ranked inside the pipeline (training rows only). ``poly_degree`` expands
    the (selected) features into polynomial terms and re-scales them. Both are
    used only by the complexity experiments of Question 3c.
    """
    if name == "dummy":
        return Pipeline([("model", DummyRegressor(strategy="mean"))])

    linear = name in ("ols", "ridge", "lasso")
    steps = preprocessing_steps(missing=missing, scale=linear)
    if select_k is not None:
        steps.append(("select", SelectKBest(f_regression, k=select_k)))
    if poly_degree is not None:
        steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
        steps.append(("poly_scale", StandardScaler()))

    if name == "ols":
        model = LinearRegression(**params)
    elif name == "ridge":
        model = Ridge(**params)
    elif name == "lasso":
        model = Lasso(**{"max_iter": 100_000, **params})
    elif name == "tree":
        model = DecisionTreeRegressor(**{"random_state": SEED, **params})
    elif name == "rf":
        model = RandomForestRegressor(**{"random_state": SEED, "n_jobs": -1, **params})
    else:
        raise ValueError(f"Unknown regression model: {name!r}")
    steps.append(("model", model))
    return Pipeline(steps)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE and R^2. MAE and RMSE are in units of the target."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def linear_coefficients(pipeline: Pipeline) -> pd.Series:
    """Coefficients of a fitted linear pipeline, indexed by feature name.

    The features are standardised inside the pipeline, so each coefficient is
    the change in the target per one training standard deviation of a feature.
    """
    names = pipeline[:-1].get_feature_names_out()
    return pd.Series(pipeline[-1].coef_, index=names, name="coefficient")

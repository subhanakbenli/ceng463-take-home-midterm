"""Question 2 models: majority dummy, Logistic Regression, Naive Bayes, k-NN.

``build_classical(name, **params)`` returns a Pipeline ``[("prep", ...), ("clf", ...)]``.
Preprocessing is the first step, so it is fitted on exactly the rows the Pipeline
is fitted on (the training partition, or the training folds inside CV).

Feature representations
-----------------------
logreg, knn, dummy
    ``make_preprocessor(scale=True)``: median-imputed, standardised numeric
    columns followed by one-hot encoded categorical columns.
nb, representation="gaussian"
    The same dense matrix, every column modelled as a class-conditional Gaussian
    (GaussianNB).
nb, representation="mixed"
    The same dense matrix, but each block gets the likelihood that matches its
    type: Gaussian for the numeric columns, Bernoulli for the one-hot columns.
nb, representation="bernoulli"
    Numeric columns are quantile-binned and one-hot encoded, so every column is
    binary and BernoulliNB applies to all of them.

Class-imbalance option (any model): ``resample="over"`` or ``"under"`` wraps the
classifier in ``ResampledClassifier``, which resamples only the rows it is
fitted on. Predictions are always made on untouched rows.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.config import SEED
from src.data import CATEGORICAL, NUMERIC
from src.preprocessing import make_preprocessor

NB_REPRESENTATIONS = ("gaussian", "mixed", "bernoulli")
RESAMPLING = (None, "over", "under")


# ------------------------------------------------------------ preprocessing
class QuantileBinner(TransformerMixin, BaseEstimator):
    """One-hot encoded quantile bins for numeric columns.

    For each column the thresholds are the distinct interior quantiles
    (1/n_bins, ..., (n_bins-1)/n_bins) of the rows passed to ``fit``. A value
    falls into bin number "how many thresholds are strictly below it". With this
    rule a count that is zero for most rows (all interior quantiles equal 0)
    still yields two bins, "0" and "> 0", instead of collapsing to a constant.
    """

    def __init__(self, n_bins: int = 5):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        probabilities = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.thresholds_ = [np.unique(np.quantile(column, probabilities)) for column in X.T]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        rows = np.arange(len(X))
        blocks = []
        for j, thresholds in enumerate(self.thresholds_):
            block = np.zeros((len(X), len(thresholds) + 1))
            block[rows, np.searchsorted(thresholds, X[:, j], side="left")] = 1.0
            blocks.append(block)
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None:
            input_features = [f"x{j}" for j in range(self.n_features_in_)]
        return np.asarray(
            [
                f"{name}_bin{b}"
                for name, thresholds in zip(input_features, self.thresholds_)
                for b in range(len(thresholds) + 1)
            ],
            dtype=object,
        )


def make_binned_preprocessor(n_bins: int = 5) -> ColumnTransformer:
    """All-binary representation: quantile-binned numerics + one-hot categoricals.

    The categorical branch is the one of ``make_preprocessor`` unchanged.
    """
    categorical_pipeline = make_preprocessor().transformers[1][1]
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("bin", QuantileBinner(n_bins=n_bins)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC),
            ("cat", categorical_pipeline, CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------- estimators
class MixedNB(ClassifierMixin, BaseEstimator):
    """Naive Bayes for a matrix whose first ``n_numeric`` columns are continuous
    and whose remaining columns are binary.

    Under the naive assumption the joint likelihood factorises over columns, so
    log P(y | x) = log P(y | x_num) + log P(y | x_bin) - log P(y) + const,
    where the two posteriors come from a GaussianNB and a BernoulliNB fitted on
    the two blocks (the class prior would otherwise be counted twice).
    """

    def __init__(self, n_numeric: int, alpha: float = 1.0, var_smoothing: float = 1e-9):
        self.n_numeric = n_numeric
        self.alpha = alpha
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.gaussian_ = GaussianNB(var_smoothing=self.var_smoothing).fit(X[:, : self.n_numeric], y)
        self.bernoulli_ = BernoulliNB(alpha=self.alpha).fit(X[:, self.n_numeric :], y)
        self.classes_ = self.gaussian_.classes_
        return self

    def predict_log_proba(self, X):
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        joint = (
            self.gaussian_.predict_log_proba(X[:, : self.n_numeric])
            + self.bernoulli_.predict_log_proba(X[:, self.n_numeric :])
            - self.bernoulli_.class_log_prior_
        )
        return joint - np.logaddexp.reduce(joint, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]


class ResampledClassifier(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` on a class-balanced resample of the rows passed to ``fit``.

    strategy="over":  minority rows are drawn with replacement until both classes
                      have as many rows as the majority class.
    strategy="under": majority rows are drawn without replacement down to the
                      size of the minority class.

    Only the rows given to ``fit`` are resampled; ``predict`` sees data as is.
    Placed after the preprocessing step of a Pipeline, so inside cross-validation
    the resampling is confined to the training folds.
    """

    def __init__(self, estimator, strategy: str = "over", random_state: int = SEED):
        self.estimator = estimator
        self.strategy = strategy
        self.random_state = random_state

    def fit(self, X, y):
        if self.strategy not in ("over", "under"):
            raise ValueError(f"Unknown resampling strategy: {self.strategy!r}")
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        target = counts.max() if self.strategy == "over" else counts.min()
        chosen = []
        for label, count in zip(classes, counts):
            rows = np.flatnonzero(y == label)
            if count < target:  # over-sampling: keep all rows, add random repeats
                rows = np.concatenate([rows, rng.choice(rows, target - count, replace=True)])
            elif count > target:  # under-sampling: keep a random subset
                rows = rng.choice(rows, target, replace=False)
            chosen.append(rows)
        chosen = np.sort(np.concatenate(chosen))
        self.estimator_ = clone(self.estimator).fit(X[chosen], y[chosen])
        self.classes_ = self.estimator_.classes_
        self.n_rows_fitted_ = len(chosen)
        return self

    def predict(self, X):
        check_is_fitted(self)
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self)
        return self.estimator_.predict_proba(X)


# ------------------------------------------------------------------ builders
def _dummy():
    return make_preprocessor(scale=True), DummyClassifier(strategy="most_frequent")


def _logreg(
    C: float = 1.0,
    class_weight: str | None = None,
    scale: bool = True,
    representation: str = "dense",
    n_bins: int = 5,
):
    """representation="dense": the standard matrix (scaled unless scale=False).
    representation="binned": the all-binary matrix of the Bernoulli Naive Bayes
    (``make_binned_preprocessor``), used as a control in Question 2."""
    clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=5000, random_state=SEED)
    if representation == "dense":
        return make_preprocessor(scale=scale), clf
    if representation == "binned":
        return make_binned_preprocessor(n_bins=n_bins), clf
    raise ValueError(f"Unknown logistic regression representation: {representation!r}")


def _knn(n_neighbors: int = 5, weights: str = "uniform", scale: bool = True):
    clf = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
    return make_preprocessor(scale=scale), clf


def _nb(
    representation: str = "bernoulli",
    alpha: float = 1.0,
    var_smoothing: float = 1e-9,
    n_bins: int = 5,
):
    if representation == "gaussian":
        return make_preprocessor(scale=True), GaussianNB(var_smoothing=var_smoothing)
    if representation == "mixed":
        clf = MixedNB(n_numeric=len(NUMERIC), alpha=alpha, var_smoothing=var_smoothing)
        return make_preprocessor(scale=True), clf
    if representation == "bernoulli":
        return make_binned_preprocessor(n_bins=n_bins), BernoulliNB(alpha=alpha)
    raise ValueError(f"Unknown Naive Bayes representation: {representation!r}")


_BUILDERS = {"dummy": _dummy, "logreg": _logreg, "nb": _nb, "knn": _knn}


def build_classical(name: str, **params) -> Pipeline:
    """Build one Question 2 model.

    dummy   : no parameters
    logreg  : C, class_weight (None | "balanced"), scale,
              representation ("dense" | "binned"), n_bins (binned only)
    nb      : representation ("gaussian" | "mixed" | "bernoulli"), alpha,
              var_smoothing, n_bins
    knn     : n_neighbors, weights ("uniform" | "distance"), scale
    any     : resample (None | "over" | "under")
    """
    if name not in _BUILDERS:
        raise ValueError(f"Unknown classical model: {name!r}")
    params = dict(params)
    resample = params.pop("resample", None)
    prep, clf = _BUILDERS[name](**params)
    if resample is not None:
        clf = ResampledClassifier(clf, strategy=resample, random_state=SEED)
    return Pipeline([("prep", prep), ("clf", clf)])

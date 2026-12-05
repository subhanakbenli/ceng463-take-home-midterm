"""Evaluation helpers shared by Questions 2, 4 and 5 (classification).

One cross-validation splitter, one set of metrics and one way of timing models,
so that numbers from different notebooks are directly comparable.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import SEED

N_SPLITS = 5
CLASS_NAMES = ["not canceled", "canceled"]  # label 0, label 1

# Metric used for every model-selection decision (hyperparameters, candidates).
SELECTION_METRIC = "f1_macro"

# scikit-learn scorer names used in every cross-validation call.
SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def make_cv() -> StratifiedKFold:
    """The one CV splitter used on the training partition."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def positive_scores(model, X) -> np.ndarray:
    """Score for the positive class (canceled): probability if available."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def classification_metrics(y_true, y_pred, y_score=None) -> dict[str, float]:
    """Accuracy, Macro-F1, per-class precision/recall/F1 and, with scores, ROC-AUC and PR-AUC."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_0": precision[0],
        "recall_0": recall[0],
        "f1_0": f1[0],
        "precision_1": precision[1],
        "recall_1": recall[1],
        "f1_1": f1[1],
    }
    if y_score is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out


def evaluate_fitted(model, X, y) -> dict[str, float]:
    """All metrics of an already fitted model on one partition."""
    return classification_metrics(y, model.predict(X), positive_scores(model, X))


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    """Confusion matrix as a labelled frame (rows: true class, columns: predicted)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        cm,
        index=pd.Index(CLASS_NAMES, name="true"),
        columns=pd.Index(CLASS_NAMES, name="predicted"),
    )


def cv_summary(model, X, y, n_jobs: int = -1, return_train_score: bool = False) -> dict:
    """5-fold CV on the training partition: mean and std of every metric in SCORING.

    Returns {"mean": {...}, "std": {...}, "folds": {...}}. The std is the sample
    standard deviation across the five folds (ddof=1).
    """
    res = cross_validate(
        model, X, y, cv=make_cv(), scoring=SCORING, n_jobs=n_jobs,
        return_train_score=return_train_score,
    )
    keys = [k for k in res if k.startswith(("test_", "train_"))]
    return {
        "mean": {k: float(np.mean(res[k])) for k in keys},
        "std": {k: float(np.std(res[k], ddof=1)) for k in keys},
        "folds": {k: [float(v) for v in res[k]] for k in keys},
    }


def time_model(model, X_train, y_train, X_eval, repeats: int = 3) -> dict[str, float]:
    """Single-core wall-clock training and inference time (median of ``repeats`` runs).

    Every model is timed the same way: ``n_jobs=1`` on every estimator parameter
    that has it, and the numerical libraries (BLAS, OpenMP) limited to one
    thread. Without the second limit a k-NN prediction would still use several
    cores. Run timing cells while nothing else is using the machine.
    """
    from sklearn.base import clone
    from threadpoolctl import threadpool_limits

    model = clone(model)
    model.set_params(**{key: 1 for key in model.get_params() if key.endswith("n_jobs")})

    fit_times, predict_times = [], []
    with threadpool_limits(limits=1):
        for _ in range(repeats):
            m = clone(model)
            t0 = time.perf_counter()
            m.fit(X_train, y_train)
            fit_times.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            m.predict(X_eval)
            predict_times.append(time.perf_counter() - t0)
    return {
        "train_time_s": float(np.median(fit_times)),
        "inference_time_s": float(np.median(predict_times)),
        "inference_ms_per_1000_rows": float(1e6 * np.median(predict_times) / len(X_eval)),
    }

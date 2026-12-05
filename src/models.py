"""Single entry point for building any classification model of the study.

Every model is a scikit-learn Pipeline (preprocessing + estimator), so fitting
it on some rows fits the preprocessing on those rows only.

    build_model("logreg", C=1.0, class_weight=None)

The keyword arguments are exactly the "params" stored in
``tables/q2_final_configs.json`` and ``tables/q4_final_configs.json``.
"""

from __future__ import annotations

from sklearn.pipeline import Pipeline

CLASSICAL = ("dummy", "logreg", "nb", "knn")  # Question 2
TREES = ("tree", "rf", "adaboost", "gb")  # Question 4

DISPLAY_NAMES = {
    "dummy": "Majority dummy",
    "logreg": "Logistic Regression",
    "nb": "Naive Bayes",
    "knn": "k-NN",
    "tree": "Decision Tree",
    "rf": "Random Forest",
    "adaboost": "AdaBoost",
    "gb": "Gradient Boosting",
}


def build_model(name: str, **params) -> Pipeline:
    if name in CLASSICAL:
        from src.models_classical import build_classical

        return build_classical(name, **params)
    if name in TREES:
        from src.models_trees import build_tree_model

        return build_tree_model(name, **params)
    raise ValueError(f"Unknown model name: {name!r}")

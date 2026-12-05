"""Tree-based classifiers of Question 4: single tree, bagging and boosting.

Every model is ``Pipeline([("pre", make_preprocessor(scale=False)), ("clf", ...)])``.
Trees split on thresholds, so numeric features are imputed but not scaled.

Only the hyperparameters named in the exam are tuned; everything else stays at the
scikit-learn default (for example ``class_weight=None``, AdaBoost's depth-1 stump as
base learner, Gradient Boosting's ``max_depth=3``).
"""

from __future__ import annotations

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.preprocessing import make_preprocessor

TREE_MODELS = ("tree", "rf", "adaboost", "gb")

_ESTIMATORS = {
    "tree": DecisionTreeClassifier,
    "rf": RandomForestClassifier,
    "adaboost": AdaBoostClassifier,
    "gb": GradientBoostingClassifier,
}


def build_tree_estimator(name: str, **params):
    """The estimator alone (no preprocessing); ``params`` as in ``build_tree_model``."""
    if name not in _ESTIMATORS:
        raise ValueError(f"Unknown tree model: {name!r}")
    return _ESTIMATORS[name](random_state=SEED, **params)


def build_tree_model(name: str, **params) -> Pipeline:
    """Preprocessing + tree-based classifier; ``params`` are the estimator's own kwargs.

    tree      DecisionTreeClassifier (criterion, max_depth, min_samples_leaf, ccp_alpha)
    rf        RandomForestClassifier (n_estimators, max_depth, max_features, n_jobs)
    adaboost  AdaBoostClassifier (n_estimators, learning_rate); base learner: the
              default depth-1 decision stump
    gb        GradientBoostingClassifier (n_estimators, learning_rate); max_depth=3 default
    """
    return Pipeline(
        [
            ("pre", make_preprocessor(scale=False)),
            ("clf", build_tree_estimator(name, **params)),
        ]
    )

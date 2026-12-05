"""Leakage-safe preprocessing for the hotel data.

The transformers are only *defined* here. They are fitted when the surrounding
Pipeline is fitted, i.e. on the training rows only, or on the training folds
only when the Pipeline is passed to cross-validation.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL, NUMERIC

# Categories seen fewer than this many times in the training rows are merged
# into one "infrequent" level; categories never seen in training fall into the
# same level at prediction time.
MIN_CATEGORY_FREQUENCY = 20


def make_preprocessor(
    scale: bool = True,
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    min_frequency: int = MIN_CATEGORY_FREQUENCY,
) -> ColumnTransformer:
    """Build the preprocessing step.

    scale=True  -> scale-sensitive models (logistic regression, k-NN)
    scale=False -> tree-based models (splits are invariant to monotone scaling)
    """
    numeric = NUMERIC if numeric is None else numeric
    categorical = CATEGORICAL if categorical is None else categorical

    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=min_frequency,
                sparse_output=False,
            ),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric),
            ("cat", Pipeline(categorical_steps), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

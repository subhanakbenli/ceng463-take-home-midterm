"""Helpers used only by the controlled leakage demonstration (Question 1d)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MeanTargetEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by the mean target of the rows it was fitted on.

    Deliberately simple (no smoothing, no internal cross-fitting) so that the
    only difference between the valid and the invalid variant in the demo is
    *which rows* the encoder is fitted on.
    """

    def fit(self, X, y):
        X = pd.DataFrame(X).fillna("missing")
        y = np.asarray(y, dtype=float)
        self.prior_ = y.mean()
        self.maps_ = [
            pd.Series(y).groupby(X.iloc[:, j].to_numpy()).mean()
            for j in range(X.shape[1])
        ]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).fillna("missing")
        cols = [
            X.iloc[:, j].map(mapping).fillna(self.prior_).to_numpy(dtype=float)
            for j, mapping in enumerate(self.maps_)
        ]
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"te_{name}" for name in input_features], dtype=object)

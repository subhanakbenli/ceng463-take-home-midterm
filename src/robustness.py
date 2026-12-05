"""Controlled input corruptions for the robustness study (Question 5b).

Corruptions are applied to the *raw* feature frame of the evaluation rows,
before the model's own preprocessing. Models are fitted once on clean training
data and are never refitted on corrupted data.

Two design rules make the comparison controlled:

* the random draws are generated once per seed and passed in, so every model is
  scored on exactly the same corrupted rows;
* severities are nested: the draws do not depend on the severity, so a cell that
  is missing at 10% is also missing at 20%, and the noise added at severity 0.5
  is the noise of severity 0.25 scaled up.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import NUMERIC
from src.evaluation import classification_metrics, positive_scores


# ------------------------------------------------------------ missing values
def missing_draws(X: pd.DataFrame, seed: int) -> np.ndarray:
    """One uniform(0, 1) number per cell of ``X``; reused for every severity."""
    return np.random.default_rng(seed).random(X.shape)


def apply_missing(X: pd.DataFrame, draws: np.ndarray, rate: float) -> pd.DataFrame:
    """Set the cells whose draw is below ``rate`` to NaN (numeric and categorical)."""
    out = X.astype({col: float for col in NUMERIC if col in X.columns})
    if rate <= 0:
        return out
    mask = pd.DataFrame(draws < rate, index=X.index, columns=X.columns)
    return out.mask(mask)


def knock_out(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Set whole columns to NaN (every row loses these features)."""
    out = X.astype({col: float for col in NUMERIC if col in X.columns})
    for col in columns:
        out[col] = np.nan
    return out


# ------------------------------------------------------------ numeric noise
def noise_draws(X: pd.DataFrame, seed: int) -> np.ndarray:
    """One standard-normal number per numeric cell; reused for every severity."""
    return np.random.default_rng(seed).standard_normal((len(X), len(NUMERIC)))


def apply_noise(
    X: pd.DataFrame, draws: np.ndarray, severity: float, train_std: pd.Series
) -> pd.DataFrame:
    """Add N(0, (severity * training std)^2) noise to every numeric feature.

    ``train_std`` must be computed on the training partition, so the size of the
    perturbation does not depend on the rows being corrupted.
    """
    out = X.astype({col: float for col in NUMERIC})
    if severity <= 0:
        return out
    scale = severity * train_std.loc[NUMERIC].to_numpy()
    out[NUMERIC] = out[NUMERIC].to_numpy() + draws * scale
    return out


# ------------------------------------------------------------------ scoring
def score_models(fitted: dict, X: pd.DataFrame, y, **labels) -> list[dict]:
    """Metrics of every fitted model on one (possibly corrupted) frame.

    ``labels`` (scenario, severity, seed, ...) are copied into every record.
    """
    records = []
    for name, model in fitted.items():
        metrics = classification_metrics(y, model.predict(X), positive_scores(model, X))
        records.append({**labels, "model": name, **metrics})
    return records


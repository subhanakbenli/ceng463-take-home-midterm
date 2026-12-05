"""Paired bootstrap and multi-criteria scoring (Questions 5c, 5d and 5e).

Bootstrap
---------
The sampling unit is one booking (one row of the evaluated partition). A
resample draws n rows with replacement; it is represented by the vector of how
many times each row was drawn (a multinomial count vector). The same count
vectors are applied to every model, which is what makes the comparison paired:
a difference between two models is computed inside each resample.

All four headline metrics are computed directly from the count vectors (as
weighted metrics), which is exactly the metric of the resampled rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BOOTSTRAP_METRICS = ["accuracy", "f1_macro", "roc_auc", "pr_auc"]


# ------------------------------------------------------- weighted metrics
def _threshold_metrics(W: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    """Accuracy and Macro-F1 for every row of the weight matrix ``W``."""
    tp = W @ ((y == 1) & (pred == 1)).astype(float)
    fp = W @ ((y == 0) & (pred == 1)).astype(float)
    fn = W @ ((y == 1) & (pred == 0)).astype(float)
    tn = W @ ((y == 0) & (pred == 0)).astype(float)
    total = tp + fp + fn + tn

    def f1(hit, false_alarm, miss):
        denominator = 2 * hit + false_alarm + miss
        return np.divide(2 * hit, denominator, out=np.zeros_like(hit), where=denominator > 0)

    return {
        "accuracy": (tp + tn) / total,
        "f1_macro": 0.5 * (f1(tp, fp, fn) + f1(tn, fn, fp)),
    }


def _ranking_metrics(W: np.ndarray, y: np.ndarray, score: np.ndarray) -> dict[str, np.ndarray]:
    """ROC-AUC and average precision (PR-AUC) for every row of ``W``.

    Rows are sorted by decreasing score and tied scores are grouped, so ties are
    handled as scikit-learn does (one threshold per distinct score).
    """
    order = np.argsort(-score, kind="stable")
    sorted_score, sorted_y = score[order], y[order]
    starts = np.flatnonzero(np.r_[True, sorted_score[1:] != sorted_score[:-1]])
    Ws = W[:, order]
    pos = np.add.reduceat(Ws * (sorted_y == 1), starts, axis=1)  # positives per score group
    neg = np.add.reduceat(Ws * (sorted_y == 0), starts, axis=1)
    total_pos = pos.sum(axis=1, keepdims=True)
    total_neg = neg.sum(axis=1, keepdims=True)
    cum_pos = np.cumsum(pos, axis=1)
    cum_neg = np.cumsum(neg, axis=1)

    # ROC-AUC: a positive beats every negative with a lower score, ties count 1/2.
    neg_below = total_neg - cum_neg
    auc = (pos * (neg_below + 0.5 * neg)).sum(axis=1) / (total_pos * total_neg).ravel()

    # Average precision: sum over thresholds of (recall step) x precision.
    predicted_pos = cum_pos + cum_neg
    precision = np.divide(cum_pos, predicted_pos, out=np.zeros_like(cum_pos), where=predicted_pos > 0)
    ap = (pos * precision).sum(axis=1) / total_pos.ravel()
    return {"roc_auc": auc, "pr_auc": ap}


def bootstrap_metrics(
    y,
    predictions: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
    n_resamples: int = 5000,
    seed: int = 42,
    chunk: int = 250,
) -> dict[str, pd.DataFrame]:
    """Metrics of every model on the same ``n_resamples`` bootstrap resamples.

    Returns {model: DataFrame(n_resamples x BOOTSTRAP_METRICS)}; row b of every
    frame refers to the same resample, so frames can be subtracted row by row.
    """
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(seed)
    probabilities = np.full(n, 1.0 / n)
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in predictions}
    done = 0
    while done < n_resamples:
        size = min(chunk, n_resamples - done)
        W = rng.multinomial(n, probabilities, size=size).astype(float)
        for name in predictions:
            metrics = _threshold_metrics(W, y, np.asarray(predictions[name]))
            metrics.update(_ranking_metrics(W, y, np.asarray(scores[name], dtype=float)))
            parts[name].append(pd.DataFrame(metrics)[BOOTSTRAP_METRICS])
        done += size
    return {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}


def percentile_interval(values, level: float = 0.95) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def paired_difference_table(
    boot_a: pd.DataFrame,
    boot_b: pd.DataFrame,
    observed_a: dict[str, float],
    observed_b: dict[str, float],
    level: float = 0.95,
) -> pd.DataFrame:
    """Observed difference A - B, its percentile interval and how often each model is ahead."""
    rows = {}
    for metric in BOOTSTRAP_METRICS:
        diff = boot_a[metric] - boot_b[metric]
        low, high = percentile_interval(diff, level)
        rows[metric] = {
            "observed_a": observed_a[metric],
            "observed_b": observed_b[metric],
            "observed_difference": observed_a[metric] - observed_b[metric],
            "bootstrap_mean_difference": float(diff.mean()),
            "ci_low": low,
            "ci_high": high,
            "ci_excludes_zero": bool(low > 0 or high < 0),
            "share_a_ahead": float((diff > 0).mean()),
            "share_b_ahead": float((diff < 0).mean()),
            "share_tied": float((diff == 0).mean()),
        }
    return pd.DataFrame(rows).T.rename_axis("metric")


# -------------------------------------------------- multi-criteria scoring
def min_max(values: pd.Series, higher_is_better: bool = True, log: bool = False) -> pd.Series:
    """Rescale a criterion to [0, 1] across candidates; 1 is always the best candidate.

    If every candidate has the same value, every candidate is the best one and
    gets 1, whatever the direction of the criterion.
    """
    v = np.log10(values.astype(float)) if log else values.astype(float)
    span = v.max() - v.min()
    if span == 0:
        return pd.Series(1.0, index=v.index)
    scaled = (v - v.min()) / span
    return scaled if higher_is_better else 1 - scaled


def _weight_vector(columns, weights: dict[str, float]) -> pd.Series:
    """Weights aligned with the criteria; raises if the two sets of names differ."""
    names, given = set(columns), set(weights)
    if names != given:
        raise ValueError(
            "criteria and weights do not match: "
            f"criteria without a weight {sorted(names - given)}, weights without a criterion {sorted(given - names)}"
        )
    w = pd.Series(weights, dtype=float).loc[list(columns)]
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"weights must be non-negative with a positive sum: {weights}")
    return w / w.sum()


def weighted_scores(normalised: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Weighted sum of the normalised criteria; weights are rescaled to sum to 1.

    Every criterion must have a weight (0 is allowed) and every weight a criterion.
    """
    return normalised @ _weight_vector(normalised.columns, weights)


def one_at_a_time(normalised: pd.DataFrame, weights: dict[str, float], values) -> pd.DataFrame:
    """Set one weight to each value in turn; the others keep their proportions."""
    base = _weight_vector(normalised.columns, weights)
    records = []
    for criterion in base.index:
        others = base.drop(criterion)
        for value in values:
            trial = (others / others.sum() * (1 - value)).to_dict()
            trial[criterion] = float(value)
            ranked = weighted_scores(normalised, trial).sort_values(ascending=False)
            records.append(
                {
                    "criterion": criterion,
                    "weight": float(value),
                    "winner": ranked.index[0],
                    "winner_score": ranked.iloc[0],
                    "runner_up": ranked.index[1],
                    "margin": ranked.iloc[0] - ranked.iloc[1],
                }
            )
    return pd.DataFrame(records)


def random_weight_ranks(normalised: pd.DataFrame, n_draws: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Rank of every candidate under ``n_draws`` flat-Dirichlet weight vectors.

    Returns, per candidate, the share of draws it wins, its mean rank and the
    share of draws in which it is in the top two.
    """
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(normalised.shape[1]), size=n_draws)
    scores = W @ normalised.to_numpy().T
    ranks = (-scores).argsort(axis=1).argsort(axis=1) + 1
    return pd.DataFrame(
        {
            "share_of_draws_won": (ranks == 1).mean(axis=0),
            "mean_rank": ranks.mean(axis=0),
            "share_of_draws_in_top_2": (ranks <= 2).mean(axis=0),
        },
        index=normalised.index,
    )


def params_hash(params: dict[str, dict]) -> str:
    """SHA-256 of the canonical JSON of {model name: hyperparameters}."""
    import hashlib
    import json

    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Keys of q5_frozen_candidates.json that are not part of the frozen decision.
DECISION_HASH_EXCLUDED = ("frozen_at", "decision_sha256")


def _plain(obj):
    """JSON-ready copy: numpy scalars to Python numbers, tuples to lists, keys to str."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def decision_hash(frozen: dict) -> str:
    """SHA-256 of the canonical JSON of the frozen decision.

    Covers every key of the frozen file except the timestamp and the hash itself
    (``DECISION_HASH_EXCLUDED``). The object is passed through a JSON round trip
    first, so the hash computed before saving equals the one recomputed from the
    saved file.
    """
    import hashlib
    import json

    decision = {k: v for k, v in _plain(frozen).items() if k not in DECISION_HASH_EXCLUDED}
    decision = json.loads(json.dumps(decision))
    canonical = json.dumps(decision, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

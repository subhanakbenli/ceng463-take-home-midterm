# %% [markdown]
# # Question 5 – Robustness, Statistical Comparison, and Model Selection (5a–5d and the freeze)
#
# **Dataset and split:** the Resort Hotel bookings and the fixed partitions of notebook 01
# (`load_partitions()`; the test partition is not read in this notebook).
#
# **Candidates:** the seven tuned models of Questions 2 and 4, rebuilt with
# `build_model(name, **params)` from `tables/q2_final_configs.json` and
# `tables/q4_final_configs.json`. Their hyperparameters are not changed here. The
# majority-class dummy is carried as a reference row.
#
# **Data used for each step**
# - 5a: 5-fold stratified cross-validation on the training partition (`make_cv()`), plus
#   two checks on the validation partition: scores without rows that have an exact feature
#   twin in training, and the effect of the decision threshold.
# - 5b: models fitted once on the clean training partition, scored on corrupted copies of
#   the validation partition.
# - 5c: paired bootstrap on validation predictions and on out-of-fold training predictions.
# - 5d: criteria measured on cross-validation, validation, the time-ordered split of the
#   development rows (`load_partitions(scheme="temporal")`, never the test rows) and timing
#   runs; two criteria are judged with a written rubric. Runs only under the stratified
#   scheme, because it needs both splits.
# - Freeze: candidates, selection rule, weights and the selected model are written to
#   `tables/q5_frozen_candidates.json`, which the `Q5e_final_test` notebook (5e) reads.
#
# Every table is saved to `tables/q5_*.csv|tex` and every figure to `figures/q5_*.pdf|png`.

# %%
import sys

sys.path.insert(0, "..")

import datetime
import itertools
import time
import platform
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict

from src.config import SCHEME, SEED, TABLES, load_json, save_fig, save_json, save_table, set_seed
from src.data import CATEGORICAL, FEATURES, NUMERIC, load_partitions, split_xy
from src.evaluation import (
    N_SPLITS,
    SCORING,
    SELECTION_METRIC,
    classification_metrics,
    cv_summary,
    make_cv,
    positive_scores,
    time_model,
)
from src.models import CLASSICAL, DISPLAY_NAMES, build_model
from src.plotting import GRID, MODEL_COLORS, MODEL_MARKERS, SURFACE, TEXT, TEXT_MUTED, apply_style
from src.robustness import (
    apply_missing,
    apply_noise,
    knock_out,
    missing_draws,
    noise_draws,
    score_models,
)
from src.selection import (
    BOOTSTRAP_METRICS,
    bootstrap_metrics,
    min_max,
    one_at_a_time,
    paired_difference_table,
    decision_hash,
    params_hash,
    percentile_interval,
    random_weight_ranks,
    weighted_scores,
)

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
apply_style()
pd.set_option("display.max_columns", 60, "display.width", 220, "display.float_format", "{:.4f}".format)

T_START = time.perf_counter()
REFERENCE = "dummy"
CANDIDATES = ["logreg", "nb", "knn", "tree", "rf", "adaboost", "gb"]
ALL_MODELS = [REFERENCE] + CANDIDATES
METRICS = list(SCORING)  # accuracy, f1_macro, roc_auc, pr_auc

parts = load_partitions()
train, val = parts["train"], parts["val"]
X_train, y_train = split_xy(train)
X_val, y_val = split_xy(val)
print(f"split scheme: {SCHEME} | seed: {SEED}")
print(f"train: {len(train):,} rows, cancel rate {y_train.mean():.4f}")
print(f"val:   {len(val):,} rows, cancel rate {y_val.mean():.4f}")

# %% [markdown]
# ## 5a. Finalized candidates and cross-validation variation
#
# The candidate list with the family of each model, the question that tuned it and the
# frozen hyperparameters. Saved as `q5_candidates`.

# %%
q2 = load_json("q2_final_configs")
q4 = load_json("q4_final_configs")
for source_name, source in (("q2_final_configs", q2), ("q4_final_configs", q4)):
    if source.get("split_scheme", SCHEME) != SCHEME:
        raise RuntimeError(f"{source_name} was written under another split scheme.")
    if source["selection_metric"] != SELECTION_METRIC:
        raise RuntimeError(f"{source_name} used another selection metric.")

SOURCE = {name: ("q2_final_configs" if name in CLASSICAL else "q4_final_configs") for name in ALL_MODELS}
STORED = {name: (q2 if name in CLASSICAL else q4)["models"][name] for name in ALL_MODELS}
PARAMS = {name: STORED[name]["params"] for name in ALL_MODELS}

FAMILY = {
    "dummy": "baseline (majority class)",
    "logreg": "linear, probabilistic",
    "nb": "probabilistic (generative)",
    "knn": "instance-based",
    "tree": "single tree",
    "rf": "ensemble (bagging)",
    "adaboost": "ensemble (boosting)",
    "gb": "ensemble (boosting)",
}


def label(name: str) -> str:
    return DISPLAY_NAMES[name]


candidates_table = pd.DataFrame(
    {
        "model": [label(n) for n in ALL_MODELS],
        "role": ["reference" if n == REFERENCE else "candidate" for n in ALL_MODELS],
        "family": [FAMILY[n] for n in ALL_MODELS],
        "tuned_in": [SOURCE[n] for n in ALL_MODELS],
        "hyperparameters": [
            ", ".join(f"{k}={v}" for k, v in PARAMS[n].items()) or "none" for n in ALL_MODELS
        ],
    },
    index=pd.Index(ALL_MODELS, name="name"),
)
save_table(candidates_table, "q5_candidates")
candidates_table

# %% [markdown]
# Cross-validation of every candidate on the same five folds of the training partition
# (`src.evaluation.cv_summary`). `q5_cv_folds` holds the score of every fold,
# `q5_cv_summary` the mean and the sample standard deviation (ddof = 1) across folds.

# %%
cv = {name: cv_summary(build_model(name, **PARAMS[name]), X_train, y_train) for name in ALL_MODELS}

cv_folds = pd.concat(
    {
        name: pd.DataFrame({m: cv[name]["folds"][f"test_{m}"] for m in METRICS})
        .rename_axis("fold")
        .rename(index=lambda i: i + 1)
        for name in ALL_MODELS
    },
    names=["model"],
)
save_table(cv_folds, "q5_cv_folds")

cv_summary_table = pd.DataFrame(
    {
        **{f"{m}_mean": {n: cv[n]["mean"][f"test_{m}"] for n in ALL_MODELS} for m in METRICS},
        **{f"{m}_std": {n: cv[n]["std"][f"test_{m}"] for n in ALL_MODELS} for m in METRICS},
    }
)
cv_summary_table = cv_summary_table[[f"{m}_{s}" for m in METRICS for s in ("mean", "std")]]
cv_summary_table["f1_macro_min_fold"] = cv_folds["f1_macro"].groupby("model").min()
cv_summary_table["f1_macro_max_fold"] = cv_folds["f1_macro"].groupby("model").max()
cv_summary_table["rank_f1_macro"] = (
    cv_summary_table["f1_macro_mean"].rank(ascending=False, method="first").astype(int)
)
cv_summary_table.index.name = "model"
save_table(cv_summary_table, "q5_cv_summary")

CV_ORDER = cv_summary_table.loc[CANDIDATES, "f1_macro_mean"].sort_values(ascending=False).index.tolist()
BEST_CV, SECOND_CV = CV_ORDER[0], CV_ORDER[1]
print(f"highest CV Macro-F1: {label(BEST_CV)}; second: {label(SECOND_CV)}")
cv_summary_table

# %% [markdown]
# Check that the cross-validation scores recomputed here equal the ones stored by
# Questions 2 and 4 (same folds, same pipelines). Saved as `q5_cv_consistency`.

# %%
cv_consistency = pd.DataFrame(
    {
        "stored_f1_macro": {n: STORED[n]["cv_mean"]["f1_macro"] for n in ALL_MODELS},
        "recomputed_f1_macro": cv_summary_table["f1_macro_mean"],
    }
)
cv_consistency["abs_difference"] = (cv_consistency["stored_f1_macro"] - cv_consistency["recomputed_f1_macro"]).abs()
cv_consistency.index.name = "model"
save_table(cv_consistency, "q5_cv_consistency", float_format="%.6f")
cv_consistency

# %% [markdown]
# Paired fold-wise differences against the candidate with the highest mean CV Macro-F1:
# for every fold, the best candidate's score minus the other model's score on that fold.
# Saved as `q5_cv_paired_differences`.

# %%
records = []
for name in ALL_MODELS:
    if name == BEST_CV:
        continue
    for metric in METRICS:
        diff = np.array(cv[BEST_CV]["folds"][f"test_{metric}"]) - np.array(cv[name]["folds"][f"test_{metric}"])
        records.append(
            {
                "best_model": BEST_CV,
                "other_model": name,
                "metric": metric,
                "mean_difference": diff.mean(),
                "std_difference": diff.std(ddof=1),
                "min_difference": diff.min(),
                "max_difference": diff.max(),
                "folds_best_ahead": int((diff > 0).sum()),
                "n_folds": N_SPLITS,
            }
        )
cv_paired = pd.DataFrame(records).set_index(["other_model", "metric"])
save_table(cv_paired, "q5_cv_paired_differences")
cv_paired.xs("f1_macro", level="metric")

# %%
fig, ax = plt.subplots(figsize=(6.6, 3.6))
plot_order = CV_ORDER[::-1]
for row, name in enumerate(plot_order):
    folds = cv_folds.loc[name, "f1_macro"].to_numpy()
    ax.scatter(folds, np.full(len(folds), row), s=34, color=MODEL_COLORS[name], alpha=0.55, linewidths=0, zorder=2)
    ax.scatter(folds.mean(), row, s=95, marker="D", color=MODEL_COLORS[name], edgecolors=SURFACE, linewidths=1.5, zorder=3)
    ax.text(folds.max() + 0.004, row, f"{folds.mean():.3f} ± {folds.std(ddof=1):.3f}", va="center", fontsize=8.5, color=TEXT_MUTED)
ax.set_yticks(range(len(plot_order)), [label(n) for n in plot_order])
ax.set_xlabel("Macro-F1 on the held-out fold")
ax.set_title(f"Cross-validation Macro-F1 of the candidates ({N_SPLITS} folds, training partition)")
ax.grid(axis="y", visible=False)
ax.margins(x=0.16)
ax.legend(
    handles=[
        Line2D([], [], marker="o", ls="", color=TEXT_MUTED, alpha=0.55, markersize=6, label="one fold"),
        Line2D([], [], marker="D", ls="", color=TEXT_MUTED, markersize=8, label="mean (label: mean ± std)"),
    ],
    loc="upper left",
)
save_fig(fig, "q5_cv_folds")
plt.show()

# %% [markdown]
# Every model is now fitted once on the whole (clean) training partition. These fitted
# models are the ones used in 5b, 5c and 5d. `q5_validation_metrics` holds their scores
# on the clean validation partition.

# %%
def fit_on_train(name: str):
    return build_model(name, **PARAMS[name]).fit(X_train, y_train)


fitted = dict(zip(ALL_MODELS, Parallel(n_jobs=-1)(delayed(fit_on_train)(name) for name in ALL_MODELS)))
val_pred = {name: fitted[name].predict(X_val) for name in ALL_MODELS}
val_score = {name: positive_scores(fitted[name], X_val) for name in ALL_MODELS}
val_metrics = pd.DataFrame(
    {name: classification_metrics(y_val, val_pred[name], val_score[name]) for name in ALL_MODELS}
).T.rename_axis("model")
save_table(val_metrics, "q5_validation_metrics")
val_metrics

# %% [markdown]
# **Validation rows with an exact feature twin in training.** A validation booking has a
# twin when some training booking has exactly the same values in all model features
# (missing values compared as equal). Duplicates were removed before the split, so twins
# are different bookings that the features cannot tell apart. `q5_twin_free_validation`
# gives every model's validation scores on all rows, on the twin rows and on the twin-free
# rows, with the number of rows in each group.

# %%
def feature_keys(X: pd.DataFrame) -> pd.Series:
    return X[FEATURES].astype(object).where(X[FEATURES].notna(), "<NA>").astype(str).agg("|".join, axis=1)


has_twin = feature_keys(X_val).isin(set(feature_keys(X_train))).to_numpy()
groups = {"all rows": np.ones(len(y_val), bool), "rows with a training twin": has_twin, "twin-free rows": ~has_twin}
records = []
for name in ALL_MODELS:
    row = {"model": name}
    for group, mask in groups.items():
        row[f"{group}: n_rows"] = int(mask.sum())
        row[f"{group}: cancel_rate"] = float(y_val.to_numpy()[mask].mean())
        row[f"{group}: macro_f1"] = f1_score(y_val[mask], val_pred[name][mask], average="macro")
        row[f"{group}: accuracy"] = accuracy_score(y_val[mask], val_pred[name][mask])
    records.append(row)
twin_free = pd.DataFrame(records).set_index("model")
twin_free["macro_f1_twin_free_minus_all"] = twin_free["twin-free rows: macro_f1"] - twin_free["all rows: macro_f1"]
save_table(twin_free, "q5_twin_free_validation")
twin_free[[c for c in twin_free.columns if "macro_f1" in c or "n_rows" in c]]

# %% [markdown]
# **Decision threshold.** All candidates use their default decision rule (the class with
# the higher predicted probability). To see how much of a gap between two candidates is an
# operating-point effect, every candidate's out-of-fold probabilities on the training
# partition (same five folds) are used to find the threshold that maximises Macro-F1 for
# the rule `score >= threshold` (grid 0.05, 0.06, ..., 0.95). The validation Macro-F1 at
# that threshold is reported next to the default one (`q5_threshold_check`). This is an
# analysis only: the candidates are not changed. The out-of-fold probabilities are reused
# in 5c.

# %%
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def oof_probabilities(name: str) -> np.ndarray:
    return cross_val_predict(
        build_model(name, **PARAMS[name]), X_train, y_train, cv=make_cv(), method="predict_proba", n_jobs=1
    )[:, 1]


oof_score = dict(zip(CANDIDATES, Parallel(n_jobs=-1)(delayed(oof_probabilities)(n) for n in CANDIDATES)))


def macro_f1_at(y, score, threshold: float) -> float:
    return f1_score(y, (score >= threshold).astype(int), average="macro")


records = []
for name in CANDIDATES:
    oof_curve = np.array([macro_f1_at(y_train, oof_score[name], t) for t in THRESHOLD_GRID])
    best_t = float(THRESHOLD_GRID[int(oof_curve.argmax())])
    records.append(
        {
            "model": name,
            "oof_macro_f1_at_0.5": macro_f1_at(y_train, oof_score[name], 0.5),
            "threshold_max_oof_macro_f1": best_t,
            "oof_macro_f1_at_threshold": float(oof_curve.max()),
            "val_macro_f1_default_rule": val_metrics.loc[name, "f1_macro"],
            "val_macro_f1_at_0.5": macro_f1_at(y_val, val_score[name], 0.5),
            "val_macro_f1_at_threshold": macro_f1_at(y_val, val_score[name], best_t),
        }
    )
threshold_check = pd.DataFrame(records).set_index("model")
threshold_check["val_gain_from_threshold"] = (
    threshold_check["val_macro_f1_at_threshold"] - threshold_check["val_macro_f1_default_rule"]
)
threshold_check["val_rank_default_rule"] = threshold_check["val_macro_f1_default_rule"].rank(ascending=False, method="first").astype(int)
threshold_check["val_rank_at_threshold"] = threshold_check["val_macro_f1_at_threshold"].rank(ascending=False, method="first").astype(int)
threshold_check["threshold_grid"] = f"{THRESHOLD_GRID[0]:.2f} to {THRESHOLD_GRID[-1]:.2f} by 0.01, chosen on out-of-fold training predictions"
save_table(threshold_check, "q5_threshold_check")
threshold_check

# %% [markdown]
# ## 5b. Controlled robustness study on the validation partition
#
# **Main scenario – missing feature values.** A fraction of the cells of the raw validation
# feature frame (numeric and categorical alike) is set to NaN; each model's own
# preprocessing imputes them. Severities: 0%, 5%, 10%, 20%, 40% of the cells.
#
# **Additional scenario – numeric noise.** Gaussian noise with standard deviation
# severity × (training standard deviation of the feature) is added to every numeric
# feature. Severities: 0, 0.1, 0.25, 0.5, 1.0.
#
# Controls (`src/robustness.py`): the random draws are generated once per seed and reused
# for all models and all severities, so every model sees the same corrupted rows and the
# severities are nested. Each scenario is repeated over ten seeds. Models are not refitted.

# %%
MISSING_RATES = [0.0, 0.05, 0.10, 0.20, 0.40]
NOISE_LEVELS = [0.0, 0.10, 0.25, 0.50, 1.00]
N_CORRUPTION_SEEDS = 10
MISSING_SEEDS = [SEED + i for i in range(N_CORRUPTION_SEEDS)]
NOISE_SEEDS = [10_000 + SEED + i for i in range(N_CORRUPTION_SEEDS)]

train_std = X_train[NUMERIC].astype(float).std()


def run_missing(seed: int) -> list[dict]:
    draws = missing_draws(X_val, seed)
    records = []
    for rate in MISSING_RATES:
        corrupted = apply_missing(X_val, draws, rate)
        realised = float(corrupted.isna().to_numpy().mean())
        records += score_models(
            fitted, corrupted, y_val, scenario="missing", severity=rate, seed=seed, share_cells_nan=realised
        )
    return records


def run_noise(seed: int) -> list[dict]:
    draws = noise_draws(X_val, seed)
    records = []
    for level in NOISE_LEVELS:
        corrupted = apply_noise(X_val, draws, level, train_std)
        records += score_models(fitted, corrupted, y_val, scenario="noise", severity=level, seed=seed)
    return records


jobs = [delayed(run_missing)(seed) for seed in MISSING_SEEDS] + [delayed(run_noise)(seed) for seed in NOISE_SEEDS]
robustness_runs = pd.DataFrame([row for chunk in Parallel(n_jobs=-1, batch_size=2)(jobs) for row in chunk])
save_table(robustness_runs.set_index(["scenario", "severity", "seed", "model"]), "q5_robustness_runs")
print(f"{len(robustness_runs):,} evaluations")

# %% [markdown]
# Design table of the two scenarios (`q5_robustness_design`), including the share of
# validation cells that are NaN after masking (cells that were already missing in the data
# are counted too).

# %%
realised = (
    robustness_runs[robustness_runs["scenario"] == "missing"].groupby("severity")["share_cells_nan"].mean()
)
robustness_design = pd.DataFrame(
    [
        {
            "scenario": "missing",
            "corruption": "cells of the raw validation feature frame set to NaN (all features)",
            "severities": ", ".join(f"{r:.0%}" for r in MISSING_RATES),
            "seeds": N_CORRUPTION_SEEDS,
            "evaluation_rows": len(X_val),
            "share_of_cells_nan_by_severity": ", ".join(f"{v:.3f}" for v in realised),
        },
        {
            "scenario": "noise",
            "corruption": "Gaussian noise on numeric features, sd = severity x training sd",
            "severities": ", ".join(f"{s:g}" for s in NOISE_LEVELS),
            "seeds": N_CORRUPTION_SEEDS,
            "evaluation_rows": len(X_val),
            "share_of_cells_nan_by_severity": "unchanged",
        },
    ]
).set_index("scenario")
save_table(robustness_design, "q5_robustness_design")
robustness_design

# %% [markdown]
# Mean and standard deviation over the ten seeds for every model and severity
# (`q5_robustness_missing`, `q5_robustness_noise`), and the Macro-F1 view with absolute
# and relative drops from the clean score (`q5_robustness_missing_macro_f1`,
# `q5_robustness_noise_macro_f1`).

# %%
ROBUST_METRICS = ["f1_macro", "accuracy", "roc_auc", "pr_auc", "recall_1", "precision_1"]


def summarise_scenario(scenario: str) -> pd.DataFrame:
    runs = robustness_runs[robustness_runs["scenario"] == scenario]
    grouped = runs.groupby(["model", "severity"])[ROBUST_METRICS]
    out = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    return out.loc[ALL_MODELS]


def macro_f1_view(summary: pd.DataFrame) -> pd.DataFrame:
    mean = summary["f1_macro_mean"].unstack("severity")
    std = summary["f1_macro_std"].unstack("severity")
    clean = mean.iloc[:, 0]
    view = pd.concat(
        {
            "macro_f1_mean": mean,
            "macro_f1_std": std,
            "absolute_drop": mean.rsub(clean, axis=0),
            "relative_drop_pct": 100 * mean.rsub(clean, axis=0).div(clean, axis=0),
        },
        axis=1,
    )
    return view.loc[ALL_MODELS]


missing_summary = summarise_scenario("missing")
noise_summary = summarise_scenario("noise")
save_table(missing_summary, "q5_robustness_missing")
save_table(noise_summary, "q5_robustness_noise")
missing_view = macro_f1_view(missing_summary)
noise_view = macro_f1_view(noise_summary)
save_table(missing_view, "q5_robustness_missing_macro_f1")
save_table(noise_view, "q5_robustness_noise_macro_f1")
missing_view[["macro_f1_mean", "absolute_drop"]]

# %%
noise_view[["macro_f1_mean", "absolute_drop"]]

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
panels = [
    (axes[0], missing_summary, MISSING_RATES, "Missing feature values", "Share of feature cells set to missing", True),
    (axes[1], noise_summary, NOISE_LEVELS, "Noise on numeric features", "Noise sd (in training standard deviations)", False),
]
for ax, summary, levels, title, xlabel, as_percent in panels:
    positions = np.asarray(levels, dtype=float)
    for name in ALL_MODELS:
        mean = summary.loc[name, "f1_macro_mean"].to_numpy()
        std = summary.loc[name, "f1_macro_std"].fillna(0).to_numpy()
        is_reference = name == REFERENCE
        ax.plot(
            positions,
            mean,
            color=MODEL_COLORS[name],
            marker=None if is_reference else MODEL_MARKERS[name],
            ls="--" if is_reference else "-",
            lw=1.4 if is_reference else 1.8,
            markersize=6.5,
            markeredgecolor=SURFACE,
            markeredgewidth=1,
            label=label(name),
        )
        if not is_reference:
            ax.fill_between(positions, mean - std, mean + std, color=MODEL_COLORS[name], alpha=0.15, linewidth=0)
    ax.set_xticks(positions, [f"{v:.0%}" if as_percent else f"{v:g}" for v in levels])
    ax.set_xlim(-0.02 * positions.max(), 1.03 * positions.max())
    ax.set_xlabel(xlabel)
    ax.set_title(title)
axes[0].set_ylabel("Validation Macro-F1")
handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14))
fig.suptitle(
    f"Macro-F1 under increasing corruption (mean ± sd over {N_CORRUPTION_SEEDS} seeds; models fitted on clean data)",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q5_robustness_macro_f1")
plt.show()

# %% [markdown]
# **Robustness score used in 5d.** The baseline robustness criterion is absolute: the mean
# validation Macro-F1 under missing values over the four non-zero severities and the ten
# seeds (`mean_macro_f1_corrupted`). A relative score such as the share of the clean score
# that is retained rewards a model for starting low, so the relative definitions are kept
# only as sensitivity variants in 5d:
#
# - *retained skill*: (Macro-F1 under corruption − Macro-F1 of the majority dummy) /
#   (clean Macro-F1 − Macro-F1 of the majority dummy), averaged in the same way;
# - *retained ratio*: Macro-F1 under corruption / clean Macro-F1;
# - Macro-F1 at the highest missing rate, and the same scores in the noise scenario.
#
# Saved as `q5_robustness_scores`.

# %%
dummy_f1 = val_metrics.loc[REFERENCE, "f1_macro"]


def robustness_scores(scenario: str) -> pd.DataFrame:
    runs = robustness_runs[(robustness_runs["scenario"] == scenario) & (robustness_runs["severity"] > 0)].copy()
    clean = runs["model"].map(val_metrics["f1_macro"])
    runs["retained_skill"] = (runs["f1_macro"] - dummy_f1) / (clean - dummy_f1)
    runs["retained_ratio"] = runs["f1_macro"] / clean
    runs = runs[runs["model"].isin(CANDIDATES)]
    per_seed = runs.groupby(["model", "seed"])["retained_skill"].mean()
    worst = runs[runs["severity"] == runs["severity"].max()]
    return pd.DataFrame(
        {
            "retained_skill": runs.groupby("model")["retained_skill"].mean(),
            "retained_skill_std_over_seeds": per_seed.groupby("model").std(ddof=1),
            "retained_ratio": runs.groupby("model")["retained_ratio"].mean(),
            "mean_macro_f1_corrupted": runs.groupby("model")["f1_macro"].mean(),
            "worst_severity_macro_f1": worst.groupby("model")["f1_macro"].mean(),
        }
    ).loc[CANDIDATES]


robustness_table = pd.concat(
    {
        "clean": val_metrics.loc[CANDIDATES, ["f1_macro"]].rename(columns={"f1_macro": "macro_f1"}),
        "missing": robustness_scores("missing"),
        "noise": robustness_scores("noise"),
    },
    axis=1,
)
save_table(robustness_table, "q5_robustness_scores")
robustness_table

# %% [markdown]
# **Which missing features hurt most.** One feature at a time is set to NaN for *every*
# validation row and the drop in Macro-F1 from the clean score is recorded per model
# (`q5_robustness_feature_knockout`).

# %%
def run_knockout(feature: str) -> list[dict]:
    return score_models(fitted, knock_out(X_val, [feature]), y_val, feature=feature)


knockout_runs = pd.DataFrame(
    [row for chunk in Parallel(n_jobs=-1, batch_size=3)(delayed(run_knockout)(f) for f in FEATURES) for row in chunk]
)
knockout = knockout_runs.pivot(index="feature", columns="model", values="f1_macro")[CANDIDATES]
knockout_drop = (val_metrics.loc[CANDIDATES, "f1_macro"] - knockout).loc[FEATURES]
knockout_drop.insert(0, "type", ["numeric" if f in NUMERIC else "categorical" for f in knockout_drop.index])
knockout_drop["mean_drop"] = knockout_drop[CANDIDATES].mean(axis=1)
knockout_drop = knockout_drop.sort_values("mean_drop", ascending=False)
save_table(knockout_drop, "q5_robustness_feature_knockout")
knockout_drop.head(10)

# %%
heat = knockout_drop[CANDIDATES]
limit = float(np.abs(heat.to_numpy()).max())
diverging = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])
fig, ax = plt.subplots(figsize=(7.4, 7.6))
image = ax.imshow(heat.to_numpy(), cmap=diverging, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        value = heat.iat[i, j]
        ax.text(j, i, f"{value:+.3f}", ha="center", va="center", fontsize=7.5,
                color=SURFACE if abs(value) > 0.6 * limit else TEXT)
ax.set_xticks(range(len(CANDIDATES)), [label(n) for n in CANDIDATES], rotation=30, ha="right")
ax.set_yticks(range(len(heat)), heat.index)
ax.set_xticks(np.arange(-0.5, heat.shape[1]), minor=True)
ax.set_yticks(np.arange(-0.5, heat.shape[0]), minor=True)
ax.grid(which="minor", color=SURFACE, linewidth=2)
ax.grid(which="major", visible=False)
ax.tick_params(which="both", length=0)
colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
colorbar.set_label("Drop in validation Macro-F1 (red = loss, blue = gain)")
colorbar.outline.set_visible(False)
ax.set_title("Macro-F1 lost when one feature is missing for every validation row")
save_fig(fig, "q5_robustness_feature_knockout")
plt.show()

# %% [markdown]
# Coefficients of the fitted Logistic Regression on the two calendar encodings (month
# indicators and standardised week number), their correlation on the training partition
# and the median absolute coefficient over all inputs (`q5_logreg_calendar_coefficients`).

# %%
_lr = fitted["logreg"]
_lr_names = _lr[:-1].get_feature_names_out()
_lr_coef = pd.Series(_lr[-1].coef_[0], index=_lr_names)
_month_number = X_train["arrival_date_month"].map(
    {m: i for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"], start=1)}
)
calendar_coefficients = _lr_coef[[n for n in _lr_names if n.startswith(("arrival_date_month_", "arrival_date_week_number"))]].to_frame("coefficient")
calendar_coefficients.loc["(median absolute coefficient, all inputs)"] = _lr_coef.abs().median()
calendar_coefficients.loc["(correlation of month number and week number, training rows)"] = np.corrcoef(
    _month_number, X_train["arrival_date_week_number"]
)[0, 1]
calendar_coefficients.index.name = "input"
save_table(calendar_coefficients, "q5_logreg_calendar_coefficients")
calendar_coefficients

# %% [markdown]
# ## 5c. Paired bootstrap confidence interval for the difference between two models
#
# - **Sampling unit:** one booking (one row). A resample draws as many rows as the
#   partition has, with replacement; the same resampled rows are used for both models.
# - **Number of resamples:** 5,000, seed 42. **Interval:** 95% percentile interval.
# - **Main pair:** the two candidates with the highest mean CV Macro-F1.
# - **Sources:** predictions on the validation partition (models fitted on the training
#   partition), and out-of-fold predictions on the training partition (each row predicted
#   by the model fitted on the other four folds).
#
# The metrics of each resample are computed in `src/selection.py`. Saved as
# `q5_bootstrap_main_pair`.

# %%
N_BOOT = 5000
UNIT = "one booking (row), resampled with replacement"

boot_val = bootstrap_metrics(y_val, val_pred, val_score, n_resamples=N_BOOT, seed=SEED)

# Out-of-fold probabilities from 5a; the class prediction is the class with the higher
# probability, as in the default decision rule.
MAIN_PAIR = (BEST_CV, SECOND_CV)
oof_pred = {name: (oof_score[name] > 0.5).astype(int) for name in MAIN_PAIR}
oof_metrics = {name: classification_metrics(y_train, oof_pred[name], oof_score[name]) for name in MAIN_PAIR}
boot_oof = bootstrap_metrics(
    y_train, oof_pred, {name: oof_score[name] for name in MAIN_PAIR}, n_resamples=N_BOOT, seed=SEED
)

main_pair = pd.concat(
    {
        "validation predictions": paired_difference_table(
            boot_val[BEST_CV], boot_val[SECOND_CV], val_metrics.loc[BEST_CV], val_metrics.loc[SECOND_CV]
        ).assign(n_units=len(y_val)),
        "out-of-fold predictions (training partition)": paired_difference_table(
            boot_oof[BEST_CV], boot_oof[SECOND_CV], oof_metrics[BEST_CV], oof_metrics[SECOND_CV]
        ).assign(n_units=len(y_train)),
    },
    names=["source"],
)
main_pair.insert(0, "model_a", BEST_CV)
main_pair.insert(1, "model_b", SECOND_CV)
main_pair["sampling_unit"] = UNIT
main_pair["n_resamples"] = N_BOOT
main_pair["interval"] = "95% percentile"
main_pair["seed"] = SEED
save_table(main_pair, "q5_bootstrap_main_pair")
print(f"A = {label(BEST_CV)}, B = {label(SECOND_CV)}; difference = A − B")
main_pair[["observed_a", "observed_b", "observed_difference", "ci_low", "ci_high", "ci_excludes_zero", "share_a_ahead", "share_b_ahead"]]

# %% [markdown]
# Bootstrap interval of each model's own validation metrics (`q5_bootstrap_model_intervals`)
# and the paired difference for every pair of candidates (`q5_bootstrap_pairwise`, long
# format, all four metrics; `q5_bootstrap_pairwise_macro_f1`, matrix of row − column
# Macro-F1 differences with an asterisk where the 95% interval excludes zero).

# %%
records = []
for name in ALL_MODELS:
    for metric in BOOTSTRAP_METRICS:
        low, high = percentile_interval(boot_val[name][metric])
        records.append(
            {
                "model": name,
                "metric": metric,
                "observed": val_metrics.loc[name, metric],
                "ci_low": low,
                "ci_high": high,
                "bootstrap_sd": boot_val[name][metric].std(ddof=1),
            }
        )
model_intervals = pd.DataFrame(records).set_index(["model", "metric"])
model_intervals["sampling_unit"] = UNIT
model_intervals["n_resamples"] = N_BOOT
save_table(model_intervals, "q5_bootstrap_model_intervals")

pairwise = pd.concat(
    {
        (a, b): paired_difference_table(boot_val[a], boot_val[b], val_metrics.loc[a], val_metrics.loc[b])
        for a in CANDIDATES
        for b in CANDIDATES
        if a != b
    },
    names=["model_a", "model_b"],
)
pairwise["sampling_unit"] = UNIT
pairwise["n_resamples"] = N_BOOT
save_table(pairwise, "q5_bootstrap_pairwise")

macro = pairwise.xs("f1_macro", level="metric")
pairwise_matrix = pd.DataFrame("–", index=CV_ORDER, columns=CV_ORDER)
for (a, b), row in macro.iterrows():
    pairwise_matrix.loc[a, b] = f"{row['observed_difference']:+.4f}" + ("*" if row["ci_excludes_zero"] else "")
pairwise_matrix.index.name = "row minus column"
save_table(pairwise_matrix, "q5_bootstrap_pairwise_macro_f1")
pairwise_matrix

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), gridspec_kw={"width_ratios": [1, 1.15]})

ax = axes[0]
diff = boot_val[BEST_CV]["f1_macro"] - boot_val[SECOND_CV]["f1_macro"]
low, high = percentile_interval(diff)
observed = val_metrics.loc[BEST_CV, "f1_macro"] - val_metrics.loc[SECOND_CV, "f1_macro"]
ax.hist(diff, bins=50, color=MODEL_COLORS[BEST_CV], alpha=0.75, edgecolor=SURFACE, linewidth=0.4)
ax.axvline(0, color=TEXT, lw=1.2)
ax.axvline(observed, color=TEXT_MUTED, lw=1.5, ls="-")
for bound in (low, high):
    ax.axvline(bound, color=TEXT_MUTED, lw=1.2, ls="--")
ax.xaxis.set_major_locator(MaxNLocator(6))
ax.set_xlabel(f"Macro-F1 difference: {label(BEST_CV)} − {label(SECOND_CV)}")
ax.set_ylabel("Bootstrap resamples")
ax.set_title("Main pair, validation predictions")
ax.legend(
    handles=[
        Line2D([], [], color=TEXT_MUTED, lw=1.5, label=f"observed {observed:+.4f}"),
        Line2D([], [], color=TEXT_MUTED, lw=1.2, ls="--", label=f"95% interval [{low:+.4f}, {high:+.4f}]"),
        Line2D([], [], color=TEXT, lw=1.2, label="no difference"),
    ],
    loc="upper left",
    fontsize=8,
)
ax.margins(y=0.32)

ax = axes[1]
others = [n for n in CV_ORDER if n != BEST_CV][::-1]
for row, name in enumerate(others):
    stats = pairwise.loc[(BEST_CV, name, "f1_macro")]
    ax.plot([stats["ci_low"], stats["ci_high"]], [row, row], color=MODEL_COLORS[name], lw=2.5, solid_capstyle="round")
    ax.scatter(stats["observed_difference"], row, s=70, color=MODEL_COLORS[name], edgecolors=SURFACE, linewidths=1.5, zorder=3)
ax.axvline(0, color=TEXT, lw=1.2)
ax.set_yticks(range(len(others)), [label(n) for n in others])
ax.set_xlabel(f"Macro-F1 difference: {label(BEST_CV)} − other model")
ax.set_title("Against every other candidate (point: observed, bar: 95% interval)")
ax.grid(axis="y", visible=False)
fig.suptitle(
    f"Paired bootstrap on the validation partition ({N_BOOT:,} resamples of {len(y_val):,} bookings)",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q5_bootstrap_differences")
plt.show()

# %% [markdown]
# ## 5d. Multi-criteria selection table and sensitivity analysis
#
# **Use case assumed for the weights:** a hotel revenue team scores each new booking once,
# when it is made, and uses the prediction to plan overbooking and follow-up. The model is
# trained on past bookings and used on later ones.
#
# | Criterion | Source | Direction | Normalisation |
# |---|---|---|---|
# | `performance` | mean CV Macro-F1 (5a) | higher is better | min–max across candidates |
# | `stability_over_time` | Macro-F1 on the later period of the time-ordered split, model fitted on the earlier period | higher is better | min–max across candidates |
# | `robustness_missing` | mean validation Macro-F1 under missing values, four non-zero severities × ten seeds (5b) | higher is better | min–max across candidates |
# | `interpretability` | judged, rubric 1–5 | higher is better | fixed scale, (score − 1) / 4 |
# | `implementation_simplicity` | judged, rubric 1–5 (5 = simplest to implement and maintain) | higher is better | fixed scale, (score − 1) / 4 |
# | `inference_cost` | measured inference time per 1,000 bookings, one core | lower is better | min–max of log10 |
# | `training_cost` | measured training time, one core | lower is better | min–max of log10 |
#
# Measured criteria are rescaled so that the best candidate gets 1 and the worst 0. The
# judged criteria keep their own scale, so a rubric score of 5 gives 1 and a score of 1
# gives 0 whatever the other candidates received. The baseline weights and the alternative
# weight profiles are defined in the next cell.
#
# This section needs both the stratified and the time-ordered split, so it runs only under
# the stratified scheme.

# %%
if SCHEME != "stratified":
    raise RuntimeError(
        "Section 5d and the freeze use both the stratified and the time-ordered split; "
        "run this notebook under the stratified scheme. Sections 5a-5c above have been saved."
    )

BASELINE_WEIGHTS = {
    "performance": 0.35,
    "stability_over_time": 0.20,
    "robustness_missing": 0.10,
    "interpretability": 0.15,
    "implementation_simplicity": 0.10,
    "inference_cost": 0.05,
    "training_cost": 0.05,
}
CRITERIA = list(BASELINE_WEIGHTS)


def profile(**weights) -> dict[str, float]:
    """A complete weight vector: unnamed criteria get 0, then rescaled to sum to 1."""
    full = {c: float(weights.get(c, 0.0)) for c in CRITERIA}
    unknown = set(weights) - set(CRITERIA)
    if unknown:
        raise ValueError(f"unknown criteria: {sorted(unknown)}")
    total = sum(full.values())
    return {c: v / total for c, v in full.items()}


WEIGHT_PROFILES = {
    "baseline": profile(**BASELINE_WEIGHTS),
    "performance only": profile(performance=1),
    "equal weights": profile(**dict.fromkeys(CRITERIA, 1)),
    "without the two cost criteria": profile(**{**BASELINE_WEIGHTS, "inference_cost": 0, "training_cost": 0}),
    "without stability over time": profile(**{**BASELINE_WEIGHTS, "stability_over_time": 0}),
    "stability over time at double weight": profile(
        **{**BASELINE_WEIGHTS, "stability_over_time": 2 * BASELINE_WEIGHTS["stability_over_time"]}
    ),
    "interpretability first": profile(
        performance=0.25, stability_over_time=0.15, robustness_missing=0.05, interpretability=0.35,
        implementation_simplicity=0.10, inference_cost=0.05, training_cost=0.05,
    ),
    "cost first": profile(
        performance=0.25, stability_over_time=0.10, robustness_missing=0.05, interpretability=0.05,
        implementation_simplicity=0.05, inference_cost=0.30, training_cost=0.20,
    ),
}
weights_table = pd.DataFrame(WEIGHT_PROFILES).loc[CRITERIA].rename_axis("criterion")
save_table(weights_table, "q5_mcda_weights")
weights_table

# %% [markdown]
# **Stability over time.** The time-ordered split of notebook 01 re-splits the same
# development rows (training + validation partitions; the test rows are never used) by
# arrival date: the earliest 75% for fitting, the latest 25% for evaluation. Every
# candidate is fitted with its frozen hyperparameters on the earlier period and scored on
# the later period. The scores, the stratified validation scores and their difference are
# saved as `q5_stability_over_time`.

# %%
temporal = load_partitions(scheme="temporal")
X_early, y_early = split_xy(temporal["train"])
X_late, y_late = split_xy(temporal["val"])
assert set(temporal["train"].index) | set(temporal["val"].index) == set(train.index) | set(val.index)


def fit_on_early(name: str):
    return build_model(name, **PARAMS[name]).fit(X_early, y_early)


fitted_early = dict(zip(ALL_MODELS, Parallel(n_jobs=-1)(delayed(fit_on_early)(n) for n in ALL_MODELS)))
late_metrics = pd.DataFrame(
    {
        name: classification_metrics(y_late, model.predict(X_late), positive_scores(model, X_late))
        for name, model in fitted_early.items()
    }
).T.rename_axis("model")
stability = late_metrics[["f1_macro", "accuracy", "roc_auc", "pr_auc", "recall_1", "precision_1"]].add_prefix("later_period_")
stability["stratified_validation_f1_macro"] = val_metrics["f1_macro"]
stability["later_minus_stratified_f1_macro"] = stability["later_period_f1_macro"] - stability["stratified_validation_f1_macro"]
stability["later_period_rank_f1_macro"] = stability.loc[CANDIDATES, "later_period_f1_macro"].rank(ascending=False, method="first")
stability["stratified_validation_rank_f1_macro"] = stability.loc[CANDIDATES, "stratified_validation_f1_macro"].rank(ascending=False, method="first")
stability["fit_rows"] = len(y_early)
stability["eval_rows"] = len(y_late)
stability["fit_cancel_rate"] = y_early.mean()
stability["eval_cancel_rate"] = y_late.mean()
stability = stability.loc[ALL_MODELS]
save_table(stability, "q5_stability_over_time")
print(f"earlier period: {len(y_early):,} rows (cancel rate {y_early.mean():.4f}); "
      f"later period: {len(y_late):,} rows (cancel rate {y_late.mean():.4f})")
stability

# %% [markdown]
# **Uncertainty of the stability criterion.** Paired bootstrap over later-period bookings
# (sampling unit: one booking of the later period; 5,000 resamples, seed 42; the same
# resamples for every model): for every candidate, its later-period Macro-F1 minus that of
# the candidate with the highest later-period Macro-F1, with the 95% percentile interval and
# the share of resamples in which each of the two is ahead (`q5_stability_bootstrap`). The
# criterion value itself and the weights are unchanged.

# %%
late_pred = {name: fitted_early[name].predict(X_late) for name in CANDIDATES}
late_score = {name: positive_scores(fitted_early[name], X_late) for name in CANDIDATES}
boot_late = bootstrap_metrics(y_late, late_pred, late_score, n_resamples=N_BOOT, seed=SEED)
BEST_LATE = str(stability.loc[CANDIDATES, "later_period_f1_macro"].idxmax())
records = []
for name in CANDIDATES:
    diff = boot_late[name]["f1_macro"] - boot_late[BEST_LATE]["f1_macro"]
    low, high = percentile_interval(diff)
    records.append(
        {
            "model": name,
            "best_model": BEST_LATE,
            "later_period_f1_macro": stability.loc[name, "later_period_f1_macro"],
            "difference_from_best": stability.loc[name, "later_period_f1_macro"] - stability.loc[BEST_LATE, "later_period_f1_macro"],
            "ci_low": low if name != BEST_LATE else np.nan,
            "ci_high": high if name != BEST_LATE else np.nan,
            "ci_excludes_zero": bool(low > 0 or high < 0) if name != BEST_LATE else np.nan,
            "share_model_ahead": float((diff > 0).mean()) if name != BEST_LATE else np.nan,
            "share_best_ahead": float((diff < 0).mean()) if name != BEST_LATE else np.nan,
        }
    )
stability_bootstrap = pd.DataFrame(records).set_index("model").sort_values("later_period_f1_macro", ascending=False)
stability_bootstrap["sampling_unit"] = "one later-period booking, resampled with replacement"
stability_bootstrap["n_resamples"] = N_BOOT
stability_bootstrap["n_units"] = len(y_late)
stability_bootstrap["interval"] = "95% percentile"
save_table(stability_bootstrap, "q5_stability_bootstrap")
stability_bootstrap.iloc[:, :8]

# %% [markdown]
# **Measured costs.** Every candidate is timed here, in this notebook's runtime, by
# `src.evaluation.time_model` (single core: `n_jobs=1` on the estimator and the numerical
# libraries limited to one thread; fit on the training partition, predict on the
# validation partition, median of three runs). Timing all candidates in one runtime keeps
# them comparable: Colab may give different notebooks different processors, and the CPU of
# this runtime is recorded in the `cpu` column.

# %%
import subprocess

TIMING_REPEATS = 3
_cpu = subprocess.run("grep -m1 'model name' /proc/cpuinfo", shell=True, capture_output=True, text=True).stdout
CPU_NAME = _cpu.split(":")[-1].strip() or platform.processor()
timing_rows = {}
for name in CANDIDATES:
    measured = time_model(build_model(name, **PARAMS[name]), X_train, y_train, X_val, repeats=TIMING_REPEATS)
    timing_rows[name] = {**measured, "repeats": TIMING_REPEATS}
timing_table = pd.DataFrame(timing_rows).T.rename_axis("model")
timing_table["timing_function"] = "src.evaluation.time_model (single core)"
timing_table["cpu"] = CPU_NAME
timing_table["train_rows"] = len(X_train)
timing_table["inference_rows"] = len(X_val)
save_table(timing_table, "q5_timing")
timing_table

# %% [markdown]
# **Judged criteria.** Interpretability and implementation simplicity cannot be measured
# here; they are scored on an ordinal 1–5 scale with the rubric below. The scores are a
# judgement, and the reason for each one is written next to it. A few facts about the
# fitted models that the reasons refer to are computed first (`q5_model_descriptors`); the
# rubric is saved as `q5_mcda_rubric`. The tree's interpretability score follows from its
# number of leaves with thresholds fixed before the tree was fitted.

# %%
def is_project_wrapper(estimator) -> bool:
    return type(estimator).__module__.startswith("src.") and hasattr(estimator, "estimator_")


def inner_estimator(model):
    """The scikit-learn estimator inside the pipeline (project wrappers removed)."""
    estimator = model.named_steps["clf"]
    while is_project_wrapper(estimator):
        estimator = estimator.estimator_
    return estimator


def describe(name: str) -> dict:
    model = fitted[name]
    estimator = inner_estimator(model)
    n_columns = model[:-1].transform(X_train.iloc[:5]).shape[1]
    facts = {
        "columns_after_preprocessing": n_columns,
        "project_code_in_model": type(model.named_steps["clf"]).__module__.startswith("src.")
        or (name == "nb" and PARAMS[name].get("representation") != "gaussian"),
    }
    if name == "tree":
        facts |= {"n_trees": 1, "leaves": estimator.get_n_leaves(), "depth": estimator.get_depth()}
    elif name in ("rf", "adaboost"):
        facts |= {
            "n_trees": len(estimator.estimators_),
            "leaves": int(sum(t.get_n_leaves() for t in estimator.estimators_)),
            "depth": int(max(t.get_depth() for t in estimator.estimators_)),
        }
    elif name == "gb":
        trees = estimator.estimators_.ravel()
        facts |= {
            "n_trees": len(trees),
            "leaves": int(sum(t.get_n_leaves() for t in trees)),
            "depth": int(max(t.get_depth() for t in trees)),
        }
    elif name == "knn":
        facts |= {"stored_training_rows": len(X_train)}
    elif name == "logreg":
        facts |= {"coefficients": int(estimator.coef_.size)}
    return facts


descriptors = pd.DataFrame({name: describe(name) for name in CANDIDATES}).T.rename_axis("model")
save_table(descriptors, "q5_model_descriptors")
descriptors

# %% [markdown]
# **Rules of the frozen Decision Tree.** The interpretability score of the tree rests on its
# rules being readable, so they are exported: one row per leaf of the tree fitted on the
# training partition, with the rule from the root (one-hot conditions written as
# `column = level` / `column != level`, the same convention as notebook 04), the number of
# training rows in the leaf, their cancellation rate and the predicted class
# (`q5_tree_rules`; leaf count and depth are in the last two columns and in
# `q5_model_descriptors`).

# %%
def readable_condition(feature: str, threshold: float, goes_left: bool) -> str:
    """Turn 'onehot_column <= 0.5' into 'column != level' and keep numeric thresholds."""
    for column in sorted(CATEGORICAL, key=len, reverse=True):
        if feature.startswith(column + "_"):
            level = feature[len(column) + 1 :]
            level = "other (rare or unseen)" if level == "infrequent_sklearn" else level
            return f"{column} {'!=' if goes_left else '='} {level}"
    return f"{feature} {'<=' if goes_left else '>'} {threshold:g}"


def leaf_rules(clf, feature_names) -> dict[int, list[str]]:
    """Leaf id -> list of conditions on the path from the root."""
    tree, rules = clf.tree_, {}

    def walk(node: int, conditions: list[str]) -> None:
        if tree.children_left[node] == -1:
            rules[node] = conditions
            return
        name, threshold = feature_names[tree.feature[node]], tree.threshold[node]
        walk(tree.children_left[node], conditions + [readable_condition(name, threshold, True)])
        walk(tree.children_right[node], conditions + [readable_condition(name, threshold, False)])

    walk(0, [])
    return rules


tree_model = fitted["tree"]
tree_clf = inner_estimator(tree_model)
tree_names = list(tree_model[:-1].get_feature_names_out())
leaf_of_train = tree_clf.apply(tree_model[:-1].transform(X_train))
y_train_array = y_train.to_numpy()
rule_rows = []
for leaf, conditions in leaf_rules(tree_clf, tree_names).items():
    in_leaf = leaf_of_train == leaf
    predicted = tree_clf.classes_[int(np.argmax(tree_clf.tree_.value[leaf][0]))]
    rule_rows.append(
        {
            "leaf": int(leaf),
            "rule": " AND ".join(conditions) or "(root)",
            "conditions": len(conditions),
            "train_rows": int(in_leaf.sum()),
            "train_share": float(in_leaf.mean()),
            "train_cancel_rate": float(y_train_array[in_leaf].mean()) if in_leaf.any() else np.nan,
            "predicted_class": "canceled" if predicted == 1 else "not canceled",
        }
    )
tree_rules = pd.DataFrame(rule_rows).sort_values("train_rows", ascending=False).set_index("leaf")
tree_rules["tree_leaf_count"] = tree_clf.get_n_leaves()
tree_rules["tree_depth"] = tree_clf.get_depth()
assert tree_rules["train_rows"].sum() == len(X_train)
save_table(tree_rules, "q5_tree_rules")
print(f"frozen Decision Tree: {tree_clf.get_n_leaves()} leaves, depth {tree_clf.get_depth()}")
with pd.option_context("display.max_colwidth", None):
    display(tree_rules.head(10))

# %%
SMALL_TREE_LEAVES, MEDIUM_TREE_LEAVES = 20, 100


def rubric(name: str) -> dict:
    facts, params = descriptors.loc[name], PARAMS[name]
    if name == "logreg":
        interp = (4, "one signed coefficient per input column gives a global, additive explanation; many one-hot columns to read")
        simple = (5, "standard library estimator with standard scaling and one-hot encoding; two hyperparameters")
    elif name == "nb":
        interp = (3, "per-feature class-conditional probabilities can be read, but the independence assumption distorts the combined posterior")
        if params.get("representation") == "gaussian":
            simple = (5, "standard library estimator on the standard matrix")
        elif params.get("representation") == "bernoulli":
            simple = (3, "standard library estimator, but needs the project's own quantile-binning transformer")
        else:
            simple = (2, "needs the project's own mixed Gaussian/Bernoulli estimator")
    elif name == "knn":
        interp = (2, "a prediction can only be explained by listing its neighbours; there is no global model")
        simple = (4, "standard library estimator; the scaled training set must be stored and shipped with the model")
    elif name == "tree":
        leaves = int(facts["leaves"])
        if leaves <= SMALL_TREE_LEAVES:
            interp = (5, f"a single set of if-then rules with {leaves} leaves (at most {SMALL_TREE_LEAVES}) can be read in full")
        elif leaves <= MEDIUM_TREE_LEAVES:
            interp = (4, f"a single set of if-then rules with {leaves} leaves (between {SMALL_TREE_LEAVES} and {MEDIUM_TREE_LEAVES}): each path is readable but not the whole tree")
        else:
            interp = (3, f"a single set of if-then rules, but {leaves} leaves (more than {MEDIUM_TREE_LEAVES}): single paths are readable, the whole tree is not")
        simple = (5, "standard library estimator; no scaling needed")
    elif name == "rf":
        interp = (2, "hundreds of deep trees are averaged; only summary tools such as feature importance are available")
        simple = (4, "standard library estimator with few sensitive hyperparameters; large model file")
    elif name == "adaboost":
        interp = (2, "weighted vote of many small trees; only summary tools are available")
        if params.get("class_weight"):
            simple = (3, "standard library booster with a configured base tree, plus the project's wrapper for class weights")
        else:
            simple = (4, "standard library booster with a configured base tree; two interacting hyperparameters")
    elif name == "gb":
        interp = (2, "sum of many sequentially fitted trees; only summary tools are available")
        simple = (3, "standard library estimator, but learning rate, number of trees and depth interact and must be tuned together")
    return {
        "interpretability": interp[0],
        "interpretability_reason": interp[1],
        "implementation_simplicity": simple[0],
        "implementation_simplicity_reason": simple[1],
    }


rubric_table = pd.DataFrame({name: rubric(name) for name in CANDIDATES}).T.rename_axis("model")
rubric_table.insert(0, "basis", "judgement (ordinal 1-5, 5 = best)")
save_table(rubric_table, "q5_mcda_rubric")
rubric_table

# %% [markdown]
# **Selection table.** Raw value of every criterion (`q5_mcda_raw`), the normalised values
# (`q5_mcda_normalised`; 1 = best), and the weighted score under the baseline weights with
# the contribution of each criterion (`q5_mcda_scores`). The criteria and their
# normalisation are listed in `q5_mcda_criteria`.

# %%
raw = pd.DataFrame(
    {
        "performance": cv_summary_table.loc[CANDIDATES, "f1_macro_mean"],
        "stability_over_time": stability.loc[CANDIDATES, "later_period_f1_macro"],
        "robustness_missing": robustness_table[("missing", "mean_macro_f1_corrupted")],
        "interpretability": rubric_table["interpretability"].astype(float),
        "implementation_simplicity": rubric_table["implementation_simplicity"].astype(float),
        "inference_cost": timing_table["inference_ms_per_1000_rows"].astype(float),
        "training_cost": timing_table["train_time_s"].astype(float),
    }
).loc[CANDIDATES].rename_axis("model")
CRITERION_SPEC = {
    "performance": {"unit": "mean CV Macro-F1", "higher_is_better": True, "log": False, "kind": "measured"},
    "stability_over_time": {"unit": "Macro-F1 on the later period (fitted on the earlier period)", "higher_is_better": True, "log": False, "kind": "measured"},
    "robustness_missing": {"unit": (
        f"mean validation Macro-F1 under missing values ({min(r for r in MISSING_RATES if r > 0):.0%}-"
        f"{max(MISSING_RATES):.0%} of cells, {N_CORRUPTION_SEEDS} seeds)"
    ), "higher_is_better": True, "log": False, "kind": "measured"},
    "interpretability": {"unit": "rubric score 1-5", "higher_is_better": True, "log": False, "kind": "judged"},
    "implementation_simplicity": {"unit": "rubric score 1-5", "higher_is_better": True, "log": False, "kind": "judged"},
    "inference_cost": {"unit": "ms per 1,000 bookings, one core", "higher_is_better": False, "log": True, "kind": "measured"},
    "training_cost": {"unit": "seconds, one core", "higher_is_better": False, "log": True, "kind": "measured"},
}
assert list(CRITERION_SPEC) == CRITERIA
BASELINE_NORMALISATION = "measured min-max, rubric fixed 1-5"


def normalise(raw_table: pd.DataFrame, method: str = BASELINE_NORMALISATION) -> pd.DataFrame:
    out = {}
    for criterion, spec in CRITERION_SPEC.items():
        values = raw_table[criterion].astype(float)
        if method == BASELINE_NORMALISATION:
            if spec["kind"] == "judged":
                out[criterion] = (values - 1) / 4
            else:
                out[criterion] = min_max(values, spec["higher_is_better"], spec["log"])
        elif method == "min-max for every criterion":
            out[criterion] = min_max(values, spec["higher_is_better"], spec["log"])
        elif method == "rank":
            ranks = values.rank(ascending=spec["higher_is_better"], method="average")
            out[criterion] = (ranks - 1) / (len(values) - 1)
        elif method == "ratio to best":
            v = np.log10(values / values.min()) + 1 if spec["log"] else values
            out[criterion] = v / v.max() if spec["higher_is_better"] else v.min() / v
        else:
            raise ValueError(method)
    return pd.DataFrame(out)[CRITERIA]


criteria_table = pd.DataFrame(CRITERION_SPEC).T.rename_axis("criterion")
criteria_table["baseline_weight"] = pd.Series(BASELINE_WEIGHTS)
criteria_table["normalisation"] = [
    "fixed scale, (score - 1) / 4" if spec["kind"] == "judged"
    else ("min-max of log10 across candidates, 1 = best" if spec["log"] else "min-max across candidates, 1 = best")
    for spec in CRITERION_SPEC.values()
]
save_table(criteria_table, "q5_mcda_criteria")
save_table(raw, "q5_mcda_raw")

normalised = normalise(raw)
save_table(normalised, "q5_mcda_normalised")

baseline_scores = weighted_scores(normalised, BASELINE_WEIGHTS)
scores_table = normalised.mul(pd.Series(BASELINE_WEIGHTS), axis=1).add_prefix("contribution_")
scores_table["weighted_score"] = baseline_scores
scores_table["rank"] = baseline_scores.rank(ascending=False, method="first").astype(int)
scores_table = scores_table.sort_values("rank")
save_table(scores_table, "q5_mcda_scores")

SELECTED = str(baseline_scores.idxmax())
RUNNER_UP = str(baseline_scores.drop(SELECTED).idxmax())
print(f"selected under the baseline weights: {label(SELECTED)} (runner-up: {label(RUNNER_UP)}, "
      f"margin {baseline_scores[SELECTED] - baseline_scores[RUNNER_UP]:.4f})")
raw.join(scores_table[["weighted_score", "rank"]]).sort_values("rank")

# %%
blues = LinearSegmentedColormap.from_list("blues", ["#eef4fd", "#86b6ef", "#256abf", "#0d366b"])
order = scores_table.index.tolist()
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [2.8, 1]})

ax = axes[0]
grid = normalised.loc[order, CRITERIA]
ax.imshow(grid.to_numpy(), cmap=blues, vmin=0, vmax=1, aspect="auto")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        ax.text(j, i, f"{grid.iat[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                color=SURFACE if grid.iat[i, j] > 0.55 else TEXT)
ax.set_xticks(
    range(len(CRITERIA)),
    [f"{c.replace('_', chr(10))}\n(w = {BASELINE_WEIGHTS[c]:.2f})" for c in CRITERIA],
    fontsize=7.5,
)
ax.set_yticks(range(len(order)), [label(n) for n in order])
ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
ax.set_yticks(np.arange(-0.5, grid.shape[0]), minor=True)
ax.grid(which="minor", color=SURFACE, linewidth=2)
ax.grid(which="major", visible=False)
ax.tick_params(which="both", length=0)
ax.set_title("Normalised criteria (1 = best; rubric criteria on their fixed 1–5 scale)")

ax = axes[1]
totals = baseline_scores.loc[order]
ax.barh(range(len(order)), totals, color=[MODEL_COLORS[n] for n in order], height=0.62)
for i, value in enumerate(totals):
    ax.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=8.5, color=TEXT_MUTED)
ax.set_yticks(range(len(order)), [])
ax.set_ylim(len(order) - 0.5, -0.5)
ax.set_xlim(0, max(1.0, totals.max() * 1.18))
ax.set_xlabel("Weighted score")
ax.set_title("Baseline weights")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save_fig(fig, "q5_mcda_scores")
plt.show()

# %% [markdown]
# **Sensitivity analysis.**
#
# 1. Named weight profiles, including the baseline without the two cost criteria, without
#    stability over time, and with stability over time at double weight (`q5_mcda_profiles`).
# 2. One weight at a time: each weight is set to 0, 0.05, …, 0.95 while the other weights
#    keep their proportions (`q5_mcda_one_at_a_time`, summarised in
#    `q5_mcda_one_at_a_time_summary`).
# 3. 10,000 random weight vectors drawn from a flat Dirichlet distribution
#    (`q5_mcda_random_weights`).
# 4. Each judged rubric score moved by ±1, one at a time (`q5_mcda_rubric_sensitivity`).
# 5. Other definitions of the robustness and stability criteria, each combined with every
#    normalisation (baseline; min–max also for the rubric scores; ranks; ratio to the best
#    candidate) (`q5_mcda_definition_sensitivity`).
# 6. Candidate set: every subset of at least four candidates that contains at least one
#    linear/probabilistic model (Logistic Regression, Naive Bayes) and at least one ensemble
#    (Random Forest, AdaBoost, Gradient Boosting), with the normalisation recomputed on the
#    subset (`q5_mcda_candidate_sets`, every subset in `q5_mcda_candidate_sets_detail`).

# %%
profile_rows = {}
for profile_name, weights in WEIGHT_PROFILES.items():
    ranked = weighted_scores(normalised, weights).sort_values(ascending=False)
    profile_rows[profile_name] = {
        "winner": ranked.index[0],
        "winner_score": ranked.iloc[0],
        "runner_up": ranked.index[1],
        "margin": ranked.iloc[0] - ranked.iloc[1],
        "rank_of_baseline_winner": int(ranked.index.get_loc(SELECTED)) + 1,
        **{f"score_{name}": ranked[name] for name in CANDIDATES},
    }
profiles_table = pd.DataFrame(profile_rows).T.rename_axis("profile")
save_table(profiles_table, "q5_mcda_profiles")
profiles_table[["winner", "winner_score", "runner_up", "margin", "rank_of_baseline_winner"]]

# %%
WEIGHT_GRID = np.round(np.arange(0.0, 0.96, 0.05), 2)
oat = one_at_a_time(normalised, BASELINE_WEIGHTS, WEIGHT_GRID)
save_table(oat.set_index(["criterion", "weight"]), "q5_mcda_one_at_a_time")

summary_rows = {}
for criterion in CRITERIA:
    block = oat[oat["criterion"] == criterion].set_index("weight")
    keeps = block.index[block["winner"] == SELECTED]
    lower = block[(block.index < BASELINE_WEIGHTS[criterion]) & (block["winner"] != SELECTED)]
    upper = block[(block.index > BASELINE_WEIGHTS[criterion]) & (block["winner"] != SELECTED)]
    summary_rows[criterion] = {
        "baseline_weight": BASELINE_WEIGHTS[criterion],
        "grid_points_baseline_winner_wins": len(keeps),
        "grid_points": len(block),
        "lowest_weight_baseline_winner_wins": keeps.min() if len(keeps) else np.nan,
        "highest_weight_baseline_winner_wins": keeps.max() if len(keeps) else np.nan,
        "nearest_change_below": lower.index.max() if len(lower) else np.nan,
        "winner_below": lower.loc[lower.index.max(), "winner"] if len(lower) else "no change",
        "nearest_change_above": upper.index.min() if len(upper) else np.nan,
        "winner_above": upper.loc[upper.index.min(), "winner"] if len(upper) else "no change",
    }
oat_summary = pd.DataFrame(summary_rows).T.rename_axis("criterion")
save_table(oat_summary, "q5_mcda_one_at_a_time_summary")
oat_summary

# %%
N_WEIGHT_DRAWS = 10_000
random_table = random_weight_ranks(normalised, n_draws=N_WEIGHT_DRAWS, seed=SEED)
random_table["baseline_rank"] = scores_table["rank"].reindex(random_table.index)
random_table = random_table.sort_values("share_of_draws_won", ascending=False)
random_table["n_draws"] = N_WEIGHT_DRAWS
random_table["weight_distribution"] = f"Dirichlet(1,...,1) over the {len(CRITERIA)} criteria"
save_table(random_table, "q5_mcda_random_weights")
random_table

# %%
records = []
for criterion in ("interpretability", "implementation_simplicity"):
    for name in CANDIDATES:
        for step in (-1, +1):
            new_score = raw.loc[name, criterion] + step
            if not 1 <= new_score <= 5:
                continue
            trial = raw.copy()
            trial.loc[name, criterion] = new_score
            ranked = weighted_scores(normalise(trial), BASELINE_WEIGHTS).sort_values(ascending=False)
            records.append(
                {
                    "criterion": criterion,
                    "model": name,
                    "change": f"{step:+d}",
                    "new_score": new_score,
                    "winner": ranked.index[0],
                    "runner_up": ranked.index[1],
                    "margin": ranked.iloc[0] - ranked.iloc[1],
                    "winner_changed": ranked.index[0] != SELECTED,
                }
            )
rubric_sensitivity = pd.DataFrame(records).set_index(["criterion", "model", "change"])
save_table(rubric_sensitivity, "q5_mcda_rubric_sensitivity")
print(f"winner changes in {int(rubric_sensitivity['winner_changed'].sum())} of {len(rubric_sensitivity)} single-score changes")
rubric_sensitivity[rubric_sensitivity["winner_changed"]]

# %%
NORMALISATIONS = (BASELINE_NORMALISATION, "min-max for every criterion", "rank", "ratio to best")
DEFINITIONS = {
    ("robustness_missing", "mean Macro-F1 under missing values (baseline)"): robustness_table[("missing", "mean_macro_f1_corrupted")],
    ("robustness_missing", "retained skill, missing values"): robustness_table[("missing", "retained_skill")],
    ("robustness_missing", "retained ratio, missing values"): robustness_table[("missing", "retained_ratio")],
    ("robustness_missing", "Macro-F1 at the highest missing rate"): robustness_table[("missing", "worst_severity_macro_f1")],
    ("robustness_missing", "mean Macro-F1 under numeric noise"): robustness_table[("noise", "mean_macro_f1_corrupted")],
    ("robustness_missing", "retained skill, numeric noise"): robustness_table[("noise", "retained_skill")],
    ("stability_over_time", "later-period Macro-F1 (baseline)"): stability.loc[CANDIDATES, "later_period_f1_macro"],
    ("stability_over_time", "later-period ROC-AUC"): stability.loc[CANDIDATES, "later_period_roc_auc"],
    ("stability_over_time", "later-period Macro-F1 / stratified validation Macro-F1"): (
        stability.loc[CANDIDATES, "later_period_f1_macro"] / stability.loc[CANDIDATES, "stratified_validation_f1_macro"]
    ),
}
# One row per configuration: the baseline definitions under every normalisation, then each
# alternative definition (one criterion changed at a time) under every normalisation.
configurations = [("(baseline)", "baseline definitions of all criteria", None)] + [
    (criterion, definition, values)
    for (criterion, definition), values in DEFINITIONS.items()
    if not definition.endswith("(baseline)")
]
records = []
for criterion, definition, values in configurations:
    for method in NORMALISATIONS:
        trial = raw.copy()
        if values is not None:
            trial[criterion] = values.loc[CANDIDATES].to_numpy()
        ranked = weighted_scores(normalise(trial, method), BASELINE_WEIGHTS).sort_values(ascending=False)
        records.append(
            {
                "criterion": criterion,
                "definition": definition,
                "normalisation": method,
                "is_baseline": values is None and method == BASELINE_NORMALISATION,
                "winner": ranked.index[0],
                "runner_up": ranked.index[1],
                "margin": ranked.iloc[0] - ranked.iloc[1],
                "winner_changed": ranked.index[0] != SELECTED,
            }
        )
definition_sensitivity = pd.DataFrame(records)
assert definition_sensitivity["is_baseline"].sum() == 1
assert definition_sensitivity.loc[definition_sensitivity["is_baseline"], "winner"].item() == SELECTED
definition_sensitivity = definition_sensitivity.set_index(["criterion", "definition", "normalisation"])
save_table(definition_sensitivity, "q5_mcda_definition_sensitivity")
print(
    f"winner changes in {int(definition_sensitivity['winner_changed'].sum())} of "
    f"{len(definition_sensitivity)} definition/normalisation combinations"
)
definition_sensitivity

# %%
LINEAR_PROBABILISTIC = {"logreg", "nb"}
ENSEMBLES = {"rf", "adaboost", "gb"}
records = []
for size in range(4, len(CANDIDATES) + 1):
    for subset in itertools.combinations(CANDIDATES, size):
        if not (set(subset) & LINEAR_PROBABILISTIC and set(subset) & ENSEMBLES):
            continue
        ranked = weighted_scores(normalise(raw.loc[list(subset)]), BASELINE_WEIGHTS).sort_values(ascending=False)
        records.append(
            {
                "candidates": ", ".join(subset),
                "size": size,
                "winner": ranked.index[0],
                "runner_up": ranked.index[1],
                "margin": ranked.iloc[0] - ranked.iloc[1],
                "contains_baseline_winner": SELECTED in subset,
            }
        )
candidate_sets = pd.DataFrame(records)
save_table(candidate_sets.set_index("candidates"), "q5_mcda_candidate_sets_detail")

set_rows = {}
for name in CANDIDATES:
    contains = candidate_sets["candidates"].str.split(", ").apply(lambda members: name in members)
    size4 = candidate_sets["size"] == 4
    set_rows[name] = {
        "subsets_containing_model": int(contains.sum()),
        "wins": int((candidate_sets["winner"] == name).sum()),
        "share_of_containing_subsets_won": float((candidate_sets.loc[contains, "winner"] == name).mean()) if contains.any() else np.nan,
        "size4_subsets_containing_model": int((contains & size4).sum()),
        "size4_wins": int(((candidate_sets["winner"] == name) & size4).sum()),
    }
candidate_set_summary = pd.DataFrame(set_rows).T.rename_axis("model")
candidate_set_summary.loc["(all admissible subsets)"] = {
    "subsets_containing_model": len(candidate_sets),
    "wins": len(candidate_sets),
    "share_of_containing_subsets_won": np.nan,
    "size4_subsets_containing_model": int((candidate_sets["size"] == 4).sum()),
    "size4_wins": int((candidate_sets["size"] == 4).sum()),
}
save_table(candidate_set_summary, "q5_mcda_candidate_sets")
candidate_set_summary

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.7, 1]})

ax = axes[0]
cell = WEIGHT_GRID[1] - WEIGHT_GRID[0]
for row, criterion in enumerate(CRITERIA):
    block = oat[oat["criterion"] == criterion]
    ax.barh(
        np.full(len(block), row), cell * 0.92, left=block["weight"] - cell * 0.46,
        color=[MODEL_COLORS[w] for w in block["winner"]], height=0.62,
    )
    ax.plot(BASELINE_WEIGHTS[criterion], row - 0.46, marker="v", color=TEXT, markersize=6, clip_on=False)
ax.set_yticks(range(len(CRITERIA)), [c.replace("_", " ") for c in CRITERIA])
ax.set_ylim(len(CRITERIA) - 0.5, -0.75)
ax.set_xlabel("Weight given to the criterion\n(other weights keep their proportions)")
ax.set_title("Top-scoring model as one weight changes")
ax.grid(visible=False)

ax = axes[1]
shares = random_table["share_of_draws_won"].sort_values(ascending=True)
ax.barh(range(len(shares)), 100 * shares, color=[MODEL_COLORS[n] for n in shares.index], height=0.62)
for i, value in enumerate(shares):
    ax.text(100 * value + 1, i, f"{value:.1%}", va="center", fontsize=8.5, color=TEXT_MUTED)
ax.set_yticks(range(len(shares)), [label(n) for n in shares.index])
ax.set_xlim(0, max(100 * shares.max() * 1.22, 10))
ax.set_xlabel(f"Share of {N_WEIGHT_DRAWS:,} random\nweight vectors won (%)")
ax.set_title("Random weights")
ax.grid(axis="y", visible=False)

winners_shown = [n for n in CANDIDATES if n in set(oat["winner"])]
fig.legend(
    handles=[Patch(color=MODEL_COLORS[n], label=label(n)) for n in winners_shown]
    + [Line2D([], [], marker="v", ls="", color=TEXT, markersize=6, label="baseline weight")],
    loc="lower center", ncol=len(winners_shown) + 1, bbox_to_anchor=(0.5, 0.0),
)
fig.tight_layout(rect=(0, 0.08, 1, 1))   # leave room for the legend below the two panels
save_fig(fig, "q5_mcda_sensitivity")
plt.show()

# %% [markdown]
# ## Freeze
#
# The candidates and their hyperparameters, the selection rule, the criteria definitions,
# the baseline weights, the rubric scores, the decision threshold, the selected model and
# the protocol of the final test evaluation are written to
# `tables/q5_frozen_candidates.json`. `decision_sha256` is a SHA-256 of the canonical JSON
# of everything in that file except the timestamp and the hash itself
# (`src.selection.decision_hash`); `params_sha256` covers the hyperparameters alone. Every
# quantity entering the selection rule comes from cross-validation on the training
# partition, from the validation partition, from the time-ordered split of the
# development rows, from timing runs, or from the written rubric.
# The `Q5e_final_test` notebook reads this file, recomputes both hashes before it loads any
# data, and does not change it. Once the final test evaluation has run (`tables/q5_final_test_run.json` exists),
# this cell refuses to overwrite the frozen file.

# %%
FINAL_RUN_LOG = TABLES / "q5_final_test_run.json"
if FINAL_RUN_LOG.exists():
    raise RuntimeError(
        f"{FINAL_RUN_LOG.name} exists: the test partition has already been evaluated with the frozen "
        "selection. q5_frozen_candidates.json will not be overwritten."
    )

FROZEN_PARAMS = {name: PARAMS[name] for name in ALL_MODELS}
frozen = {
    "scheme": SCHEME,
    "seed": SEED,
    "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "reference": REFERENCE,
    "params_sha256": params_hash(FROZEN_PARAMS),
    "candidates": {
        name: {
            "display_name": label(name),
            "params": PARAMS[name],
            "tuned_in": SOURCE[name],
            "cv_mean": cv[name]["mean"],
            "cv_std": cv[name]["std"],
            "val": val_metrics.loc[name].to_dict(),
            "later_period": late_metrics.loc[name].to_dict(),
        }
        for name in ALL_MODELS
    },
    "selection_rule": (
        "highest weighted score under the baseline weights; measured criteria min-max normalised "
        "across the seven candidates (log10 for times, 1 = best), judged rubric criteria on their "
        "fixed scale (score - 1) / 4"
    ),
    "criteria": CRITERION_SPEC,
    "baseline_weights": BASELINE_WEIGHTS,
    "normalisation": BASELINE_NORMALISATION,
    "rubric": rubric_table.drop(columns="basis").to_dict(orient="index"),
    "raw_criteria": raw.to_dict(orient="index"),
    "normalised_criteria": normalised.to_dict(orient="index"),
    "weighted_scores": baseline_scores.to_dict(),
    "selected_model": SELECTED,
    "runner_up": RUNNER_UP,
    "decision_threshold": "default predict() of each pipeline (class with the highest predicted probability)",
    "final_test_protocol": {
        "primary_fit": "frozen hyperparameters refitted on train + validation, evaluated on test",
        "secondary_fit": "frozen hyperparameters fitted on train only (the models compared on validation), evaluated on test",
        "metrics": ["accuracy", "f1_macro", "precision/recall/f1 per class", "roc_auc", "pr_auc", "confusion matrix"],
        "bootstrap": {"sampling_unit": "one test booking", "n_resamples": N_BOOT, "seed": SEED, "interval": "95% percentile"},
        "rule": "test results are reported for all candidates and do not change the selected model",
    },
}
frozen["decision_sha256"] = decision_hash(frozen)
save_json(frozen, "q5_frozen_candidates")
assert decision_hash(load_json("q5_frozen_candidates")) == frozen["decision_sha256"], "hash changes on save"
print(f"frozen: selected model = {label(SELECTED)} | decision sha256 = {frozen['decision_sha256'][:16]}... "
      f"| params sha256 = {frozen['params_sha256'][:16]}...")
print(f"notebook run time: {time.perf_counter() - T_START:.0f} s")

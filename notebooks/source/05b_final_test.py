# %% [markdown]
# # Question 5e – Final evaluation on the untouched test partition
#
# **This notebook is run once, after everything else is frozen.** It is the only place in
# the project where models are scored on the classification test partition
# (`load_partitions(include_test=True)`); notebook 01 only hashes test rows to exclude
# their copies from its duplicate experiment.
#
# - It reads `tables/q5_frozen_candidates.json`, written by the `Q5_model_selection` notebook:
#   the candidates, their hyperparameters, the selection rule and the selected model.
#   Nothing in that file is changed here, and no test result changes the selected model.
# - **Primary fit:** frozen hyperparameters refitted on train + validation, evaluated on test.
# - **Secondary fit:** frozen hyperparameters fitted on train only (the models that were
#   compared on validation), evaluated on test.
# - Before any data is loaded it recomputes the SHA-256 of the whole frozen decision
#   (candidates' hyperparameters, criteria definitions, weights, rubric scores, decision rule,
#   selected model, fit protocol; everything except the timestamp and the hash itself) and
#   compares it with `decision_sha256` stored at the freeze, checks `params_sha256`, and checks
#   that the frozen hyperparameters are still the ones in `q2_final_configs.json` /
#   `q4_final_configs.json`. Both hashes are written into the run log.
# - It refuses to run if a previous final evaluation has left its results in `tables/`
#   (`q5_final_test_run.json` or `q5_final_test_metrics.csv`), and it refuses to run under
#   the temporal split scheme.
#
# **Dry run.** With the environment variable `CENG463_FINAL_TEST_DRY_RUN=1` the notebook
# does not read the test partition at all: the validation partition stands in for test,
# every model is fitted on train only, and all outputs get the prefix `q5_dryrun_`. The dry
# run exists only to check that the code works; its outputs are not results.
#
# Every table is saved to `tables/q5_final_test_*.csv|tex` and every figure to
# `figures/q5_final_test_*.pdf|png`.

# %%
import sys

sys.path.insert(0, "..")

import datetime
import os
import platform
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import SCHEME, SEED, TABLES, load_json, save_fig, save_json, save_table, set_seed
from src.data import load_partitions, split_xy
from src.evaluation import CLASS_NAMES, classification_metrics, confusion_table, positive_scores
from src.models import build_model
from src.plotting import MODEL_COLORS, SURFACE, TEXT, TEXT_MUTED, apply_style
from src.selection import (
    BOOTSTRAP_METRICS,
    bootstrap_metrics,
    decision_hash,
    paired_difference_table,
    params_hash,
    percentile_interval,
)

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
apply_style()
pd.set_option("display.max_columns", 60, "display.width", 220, "display.float_format", "{:.4f}".format)
T_START = time.perf_counter()

DRY_RUN = os.environ.get("CENG463_FINAL_TEST_DRY_RUN") == "1"
PREFIX = "q5_dryrun_" if DRY_RUN else "q5_final_test_"
EVAL_NAME = "validation (dry-run stand-in)" if DRY_RUN else "test"

if SCHEME != "stratified":
    raise RuntimeError("The final test evaluation belongs to the stratified scheme only.")
if not DRY_RUN:
    previous = [p for p in (TABLES / "q5_final_test_run.json", TABLES / "q5_final_test_metrics.csv") if p.exists()]
    if previous:
        raise RuntimeError(
            "The test partition has already been evaluated (found "
            + ", ".join(p.name for p in previous)
            + "). The exam protocol allows one final evaluation; this notebook will not run again."
        )

frozen = load_json("q5_frozen_candidates")
if frozen["scheme"] != "stratified" or frozen["seed"] != SEED:
    raise RuntimeError("q5_frozen_candidates.json does not belong to this study.")

# The frozen decision must be unchanged: same hash of the whole decision and of the
# hyperparameters as at the freeze, and hyperparameters equal to the configurations currently
# stored by Questions 2 and 4. Checked before any data is read.
DECISION_SHA256 = decision_hash(frozen)
if DECISION_SHA256 != frozen["decision_sha256"]:
    raise RuntimeError(
        "q5_frozen_candidates.json has changed since the freeze (decision hash mismatch). "
        "Re-run the Q5_model_selection notebook before the final evaluation."
    )
FROZEN_PARAMS = {name: entry["params"] for name, entry in frozen["candidates"].items()}
PARAMS_SHA256 = params_hash(FROZEN_PARAMS)
if PARAMS_SHA256 != frozen["params_sha256"]:
    raise RuntimeError("The hyperparameters in q5_frozen_candidates.json do not match the hash stored at the freeze.")
current_configs = {**load_json("q2_final_configs")["models"], **load_json("q4_final_configs")["models"]}
mismatched = [
    name for name, params in FROZEN_PARAMS.items()
    if name not in current_configs or current_configs[name]["params"] != params
]
if mismatched:
    raise RuntimeError(
        "Frozen hyperparameters differ from the current q2/q4 configurations for: "
        + ", ".join(mismatched) + ". Re-run the Q5_model_selection notebook before the final evaluation."
    )

REFERENCE = frozen["reference"]
ALL_MODELS = list(frozen["candidates"])
CANDIDATES = [name for name in ALL_MODELS if name != REFERENCE]
SELECTED = frozen["selected_model"]
PARAMS = {name: frozen["candidates"][name]["params"] for name in ALL_MODELS}
N_BOOT = frozen["final_test_protocol"]["bootstrap"]["n_resamples"]
BOOT_SEED = frozen["final_test_protocol"]["bootstrap"]["seed"]
FITS = ["primary", "secondary"]


def label(name: str) -> str:
    return frozen["candidates"][name]["display_name"]


print("DRY RUN (test partition is not read)" if DRY_RUN else "FINAL RUN (test partition is read once)")
print(f"frozen at {frozen['frozen_at']} | selected model (frozen): {label(SELECTED)}")
print(f"frozen decision verified, sha256 {DECISION_SHA256}")
print(f"frozen hyperparameters verified, sha256 {PARAMS_SHA256}")
print("selection rule:", frozen["selection_rule"])

# %% [markdown]
# ## Partitions
#
# The run is logged first (`q5_final_test_run.json`), so that a second run is refused even
# if this one stops half-way. Sizes and class rates of the rows used for fitting and for
# evaluation are saved as `q5_final_test_partitions`.

# %%
run_log = {
    "dry_run": DRY_RUN,
    "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "scheme": SCHEME,
    "seed": SEED,
    "frozen_at": frozen["frozen_at"],
    "selected_model": SELECTED,
    "decision_sha256": DECISION_SHA256,
    "params_sha256": PARAMS_SHA256,
    "params_match_q2_q4_configs": True,
    "python": platform.python_version(),
    "scikit_learn": sklearn.__version__,
}
save_json(run_log, f"{PREFIX}run")

if DRY_RUN:
    parts = load_partitions()
    train, evaluation = parts["train"], parts["val"]
    fit_rows = {"primary": train, "secondary": train}
    fit_description = {"primary": "train only (dry run)", "secondary": "train only"}
else:
    parts = load_partitions(include_test=True)
    train, evaluation = parts["train"], parts["test"]
    fit_rows = {"primary": pd.concat([parts["train"], parts["val"]]).sort_index(), "secondary": train}
    fit_description = {"primary": "train + validation", "secondary": "train only"}

X_eval, y_eval = split_xy(evaluation)
partitions_table = pd.DataFrame(
    {
        **{
            f"{fit} fit ({fit_description[fit]})": {
                "rows": len(fit_rows[fit]),
                "cancel_rate": split_xy(fit_rows[fit])[1].mean(),
            }
            for fit in FITS
        },
        f"evaluation ({EVAL_NAME})": {"rows": len(evaluation), "cancel_rate": y_eval.mean()},
    }
).T.astype({"rows": int})
assert not set(evaluation.index) & set(fit_rows["primary"].index), "evaluation rows must not be used for fitting"
save_table(partitions_table, f"{PREFIX}partitions")
partitions_table

# %% [markdown]
# ## Metrics of every frozen candidate
#
# Accuracy, Macro-F1, per-class precision / recall / F1, ROC-AUC and PR-AUC for both fits
# (`q5_final_test_metrics`, `q5_final_test_per_class`) and the confusion matrices
# (`q5_final_test_confusion_matrices`).

# %%
pred, score, metrics_rows = {}, {}, {}
for fit in FITS:
    X_fit, y_fit = split_xy(fit_rows[fit])
    for name in ALL_MODELS:
        model = build_model(name, **PARAMS[name]).fit(X_fit, y_fit)
        pred[fit, name] = model.predict(X_eval)
        score[fit, name] = positive_scores(model, X_eval)
        metrics_rows[fit, name] = classification_metrics(y_eval, pred[fit, name], score[fit, name])

metrics = pd.DataFrame(metrics_rows).T.rename_axis(["fit", "model"])
metrics.insert(0, "fitted_on", [fit_description[fit] for fit, _ in metrics.index])
metrics.insert(1, "evaluated_on", EVAL_NAME)
metrics.insert(2, "n_rows", len(y_eval))
metrics.insert(3, "selected", [name == SELECTED for _, name in metrics.index])
save_table(metrics, f"{PREFIX}metrics")

per_class = pd.DataFrame(
    [
        {
            "fit": fit,
            "model": name,
            "class": CLASS_NAMES[k],
            "precision": metrics.loc[(fit, name), f"precision_{k}"],
            "recall": metrics.loc[(fit, name), f"recall_{k}"],
            "f1": metrics.loc[(fit, name), f"f1_{k}"],
            "support": int((y_eval == k).sum()),
        }
        for fit in FITS
        for name in ALL_MODELS
        for k in (0, 1)
    ]
).set_index(["fit", "model", "class"])
save_table(per_class, f"{PREFIX}per_class")

confusions = {key: confusion_table(y_eval, pred[key]) for key in pred}
confusion_long = pd.concat(
    {key: cm.stack().rename("count") for key, cm in confusions.items()}, names=["fit", "model"]
).to_frame()
save_table(confusion_long, f"{PREFIX}confusion_matrices")
metrics.loc["primary", ["accuracy", "f1_macro", "roc_auc", "pr_auc", "recall_1", "precision_1", "selected"]]

# %%
metrics.loc["secondary", ["accuracy", "f1_macro", "roc_auc", "pr_auc", "recall_1", "precision_1", "selected"]]

# %%
blues = LinearSegmentedColormap.from_list("blues", ["#eef4fd", "#86b6ef", "#256abf", "#0d366b"])
n_cols = 4
n_rows = int(np.ceil(len(ALL_MODELS) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.6, 3.5 * n_rows), sharey=True)
for ax, name in zip(axes.ravel(), ALL_MODELS):
    cm = confusions["primary", name]
    share = cm.div(cm.sum(axis=1), axis=0).to_numpy()
    ax.imshow(share, cmap=blues, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm.iat[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center", fontsize=10,
                    color="white" if share[i, j] > 0.55 else TEXT)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES, rotation=90, va="center")
    ax.set_title(label(name) + (" (selected)" if name == SELECTED else ""))
    ax.grid(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
for ax in axes.ravel()[len(ALL_MODELS):]:
    ax.set_visible(False)
for ax in axes[:-1].ravel():
    ax.tick_params(labelbottom=False)
for ax in axes[-1]:
    ax.set_xlabel("Predicted class")
for ax in axes[:, 0]:
    ax.set_ylabel("True class")
fig.suptitle(
    f"Confusion matrices on {EVAL_NAME}, primary fit (count and share of the true class)",
    x=0.01, y=0.995, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.0)
save_fig(fig, f"{PREFIX}confusion_matrices")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.4))
prevalence = y_eval.mean()
for name in ALL_MODELS:
    style = {"color": MODEL_COLORS[name], "lw": 1.3 if name == REFERENCE else 2, "ls": "--" if name == REFERENCE else "-"}
    fpr, tpr, _ = roc_curve(y_eval, score["primary", name])
    axes[0].plot(fpr, tpr, label=f"{label(name)} ({metrics.loc[('primary', name), 'roc_auc']:.3f})", **style)
    if name != REFERENCE:
        precision, recall, _ = precision_recall_curve(y_eval, score["primary", name])
        axes[1].plot(recall, precision, label=f"{label(name)} ({metrics.loc[('primary', name), 'pr_auc']:.3f})", **style)
axes[1].axhline(prevalence, color=MODEL_COLORS[REFERENCE], lw=1.3, ls="--", label=f"class prior ({prevalence:.3f})")
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate (recall of canceled)")
axes[0].set_title("ROC curves (area in brackets)")
axes[1].set_xlabel("Recall of canceled")
axes[1].set_ylabel("Precision of canceled")
axes[1].set_title("Precision–recall curves (area in brackets)")
axes[1].set_ylim(0, 1.02)
for ax in axes:
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
fig.suptitle(f"Ranking quality on {EVAL_NAME}, primary fit", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout()
save_fig(fig, f"{PREFIX}roc_pr_curves")
plt.show()

# %% [markdown]
# ## Uncertainty
#
# Bootstrap over evaluation bookings (sampling unit: one booking; number of resamples and
# seed as frozen; 95% percentile intervals). The same resamples are used for every model,
# so differences are paired. `q5_final_test_intervals` holds the interval of each headline
# metric per model and fit; `q5_final_test_paired_vs_selected` the difference between the
# selected model and every other model.

# %%
UNIT = f"one {EVAL_NAME} booking (row), resampled with replacement"
boot = {
    fit: bootstrap_metrics(
        y_eval,
        {name: pred[fit, name] for name in ALL_MODELS},
        {name: score[fit, name] for name in ALL_MODELS},
        n_resamples=N_BOOT,
        seed=BOOT_SEED,
    )
    for fit in FITS
}

interval_rows = []
for fit in FITS:
    for name in ALL_MODELS:
        for metric in BOOTSTRAP_METRICS:
            low, high = percentile_interval(boot[fit][name][metric])
            interval_rows.append(
                {
                    "fit": fit,
                    "model": name,
                    "metric": metric,
                    "observed": metrics.loc[(fit, name), metric],
                    "ci_low": low,
                    "ci_high": high,
                    "bootstrap_sd": boot[fit][name][metric].std(ddof=1),
                }
            )
intervals = pd.DataFrame(interval_rows).set_index(["fit", "model", "metric"])
intervals["sampling_unit"] = UNIT
intervals["n_resamples"] = N_BOOT
save_table(intervals, f"{PREFIX}intervals")

paired = pd.concat(
    {
        (fit, other): paired_difference_table(
            boot[fit][SELECTED], boot[fit][other], metrics.loc[(fit, SELECTED)], metrics.loc[(fit, other)]
        )
        for fit in FITS
        for other in ALL_MODELS
        if other != SELECTED
    },
    names=["fit", "other_model"],
)
paired.insert(0, "selected_model", SELECTED)
paired["sampling_unit"] = UNIT
paired["n_resamples"] = N_BOOT
save_table(paired, f"{PREFIX}paired_vs_selected")
paired.xs("f1_macro", level="metric").loc["primary"][
    ["observed_a", "observed_b", "observed_difference", "ci_low", "ci_high", "ci_excludes_zero", "share_a_ahead"]
]

# %% [markdown]
# ## Cross-validation, validation and test side by side
#
# For every model and headline metric: the cross-validation mean and standard deviation,
# the validation score and the later-period score of the time-ordered split (fitted on the
# earlier period), all stored in the frozen file, and the score on the evaluation rows for
# both fits. The gaps compare like with like: the train-only fit on the evaluation rows
# against the same train-only fit on validation, and against the cross-validation mean.
# Saved as `q5_final_test_generalisation`; rank agreement between the three Macro-F1
# rankings as `q5_final_test_rank_agreement`.

# %%
rows = []
for metric in BOOTSTRAP_METRICS:
    for name in ALL_MODELS:
        stored = frozen["candidates"][name]
        rows.append(
            {
                "metric": metric,
                "model": name,
                "cv_mean": stored["cv_mean"][f"test_{metric}"],
                "cv_std": stored["cv_std"][f"test_{metric}"],
                "validation": stored["val"][metric],
                "later_period_time_ordered": stored["later_period"][metric],
                "eval_train_only_fit": metrics.loc[("secondary", name), metric],
                "eval_primary_fit": metrics.loc[("primary", name), metric],
            }
        )
generalisation = pd.DataFrame(rows).set_index(["metric", "model"])
generalisation["gap_eval_minus_validation"] = generalisation["eval_train_only_fit"] - generalisation["validation"]
generalisation["gap_eval_minus_cv"] = generalisation["eval_train_only_fit"] - generalisation["cv_mean"]
generalisation["gap_in_cv_std"] = generalisation["gap_eval_minus_cv"] / generalisation["cv_std"].replace(0, np.nan)
generalisation["evaluated_on"] = EVAL_NAME
save_table(generalisation, f"{PREFIX}generalisation")

macro = generalisation.loc["f1_macro"].loc[CANDIDATES]
ranks = macro[["cv_mean", "validation", "eval_train_only_fit", "eval_primary_fit"]].rank(ascending=False, method="first").astype(int)
rank_agreement = ranks.corr(method="spearman").rename_axis("spearman rank correlation (candidates, Macro-F1)")
save_table(ranks.add_prefix("rank_"), f"{PREFIX}ranks")
save_table(rank_agreement, f"{PREFIX}rank_agreement")
generalisation.loc["f1_macro"]

# %%
order = macro["cv_mean"].sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for row, name in enumerate(order):
    color = MODEL_COLORS[name]
    low, high = intervals.loc[("primary", name, "f1_macro"), ["ci_low", "ci_high"]]
    ax.plot([low, high], [row, row], color=color, lw=2.5, solid_capstyle="round", zorder=1)
    ax.scatter(macro.loc[name, "eval_primary_fit"], row, s=85, marker="o", color=color, edgecolors=SURFACE, linewidths=1.5, zorder=3)
    ax.scatter(macro.loc[name, "eval_train_only_fit"], row + 0.22, s=42, marker="s", color=color, edgecolors=SURFACE, linewidths=1, zorder=3)
    ax.scatter(macro.loc[name, "validation"], row - 0.22, s=55, marker="D", facecolors=SURFACE, edgecolors=color, linewidths=1.6, zorder=3)
    ax.scatter(macro.loc[name, "cv_mean"], row - 0.22, s=70, marker="|", color=color, linewidths=2, zorder=2)
ax.set_yticks(range(len(order)), [label(n) + (" (selected)" if n == SELECTED else "") for n in order])
ax.set_xlabel("Macro-F1")
ax.set_title(f"Macro-F1: cross-validation, validation and {EVAL_NAME}")
ax.grid(axis="y", visible=False)
ax.legend(
    handles=[
        Line2D([], [], marker="o", color=TEXT_MUTED, lw=2.5, markersize=8, label=f"{EVAL_NAME}, primary fit (bar: 95% interval)"),
        Line2D([], [], marker="s", ls="", color=TEXT_MUTED, markersize=6, label=f"{EVAL_NAME}, train-only fit"),
        Line2D([], [], marker="D", ls="", markerfacecolor=SURFACE, markeredgecolor=TEXT_MUTED, markersize=7, label="validation"),
        Line2D([], [], marker="|", ls="", color=TEXT_MUTED, markersize=10, markeredgewidth=2, label="cross-validation mean"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    ncol=2,
    fontsize=8,
)
save_fig(fig, f"{PREFIX}macro_f1")
plt.show()

# %% [markdown]
# ## Selected model
#
# The selected model is the one named in the frozen file. Its headline metrics with their
# intervals are saved as `q5_final_test_selected_model`. The last lines also name the model
# with the highest Macro-F1 on the evaluation rows; this is reported for transparency and
# does not change the selection.

# %%
selected_rows = {}
for metric in BOOTSTRAP_METRICS:
    selected_rows[metric] = {
        "cv_mean": frozen["candidates"][SELECTED]["cv_mean"][f"test_{metric}"],
        "cv_std": frozen["candidates"][SELECTED]["cv_std"][f"test_{metric}"],
        "validation": frozen["candidates"][SELECTED]["val"][metric],
        "eval_primary_fit": metrics.loc[("primary", SELECTED), metric],
        "primary_ci_low": intervals.loc[("primary", SELECTED, metric), "ci_low"],
        "primary_ci_high": intervals.loc[("primary", SELECTED, metric), "ci_high"],
        "eval_train_only_fit": metrics.loc[("secondary", SELECTED), metric],
        "dummy_eval_primary_fit": metrics.loc[("primary", REFERENCE), metric],
    }
selected_table = pd.DataFrame(selected_rows).T.rename_axis("metric")
selected_table.insert(0, "model", SELECTED)
selected_table["evaluated_on"] = EVAL_NAME
save_table(selected_table, f"{PREFIX}selected_model")

top_on_eval = metrics.loc["primary"].loc[CANDIDATES, "f1_macro"].idxmax()
run_log |= {
    "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
    "evaluated_on": EVAL_NAME,
    "n_evaluation_rows": int(len(y_eval)),
    "n_resamples": int(N_BOOT),
    "highest_macro_f1_on_evaluation_rows": top_on_eval,
    "selection_changed_by_this_run": False,
}
save_json(run_log, f"{PREFIX}run")
print(f"selected model (frozen before this run): {label(SELECTED)}")
print(f"highest Macro-F1 on {EVAL_NAME} (not used for selection): {label(top_on_eval)}")
print(f"notebook run time: {time.perf_counter() - T_START:.0f} s")
selected_table

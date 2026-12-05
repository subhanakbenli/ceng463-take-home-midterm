# %% [markdown]
# # Sensitivity analysis – the classification study on a time-ordered split
#
# The main study (notebooks 02 and 04) uses the stratified random split of notebook 01.
# `tools/run_all.sh temporal` repeats both notebooks with `CENG463_SPLIT_SCHEME=temporal`:
# the same development rows (train + validation of the fixed split) are re-split by arrival
# date, the earliest 75% for training and the latest 25% for validation. Hyperparameters are
# tuned again with the same 5-fold stratified cross-validation, inside the earlier period.
# The test rows are excluded from both schemes and are not read here.
#
# This notebook compares the two sets of saved results and adds three checks that need new
# fits (all on training and validation rows only):
#
# 1. the two splits side by side;
# 2. selected hyperparameters under each scheme;
# 3. cross-validation and validation metrics per model under each scheme;
# 4. model rankings and the model each scheme would select;
# 5. the main-study hyperparameters fitted on the earlier period (split effect without re-tuning);
# 6. decision thresholds chosen on out-of-fold training predictions (base-rate effect);
# 7. permutation feature importance under both schemes.
#
# Inputs: `tables/q2_final_configs.json`, `tables/q4_final_configs.json`,
# `tables/q4_feature_importance.csv` and the same three files in `tables/alt_temporal/`.
# Outputs: `tables/alt_*.csv|tex`, `figures/alt_*.pdf|png` and
# `data/processed/hotel_split_temporal.csv`.

# %%
import sys

sys.path.insert(0, "..")

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.lines import Line2D
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import f1_score, roc_auc_score

from src.config import DATA_PROCESSED, ROOT, SCHEME, SEED, save_fig, save_table, set_seed
from src.data import (
    SPLIT_PATH,
    TARGET,
    arrival_date,
    load_hotel_clean,
    load_partitions,
    split_xy,
    temporal_partitions,
)
from src.evaluation import classification_metrics
from src.models import DISPLAY_NAMES
from src.plotting import MODEL_COLORS, SURFACE, TEXT_MUTED, apply_style

if SCHEME != "stratified":
    raise RuntimeError("Run this notebook with the default scheme; it reads both result sets itself.")

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
apply_style()
pd.set_option("display.max_columns", 50, "display.width", 220, "display.float_format", "{:.4f}".format)

RESULT_DIRS = {"stratified": ROOT / "tables", "temporal": ROOT / "tables" / "alt_temporal"}
SCHEME_LABELS = {"stratified": "stratified random split", "temporal": "time-ordered split"}
MODELS = ["logreg", "nb", "knn", "tree", "rf", "adaboost", "gb"]  # the seven tuned models
METRICS = ["f1_macro", "accuracy", "roc_auc", "pr_auc"]
print("seed:", SEED)


# %%
def load_configs(scheme: str) -> tuple[dict, dict]:
    """Selected models of Questions 2 and 4 for one scheme: ({name: entry}, metadata)."""
    models, meta = {}, {}
    for name in ("q2_final_configs", "q4_final_configs"):
        path = RESULT_DIRS[scheme] / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run tools/run_all.sh (main study) and "
                "tools/run_all.sh temporal before this notebook."
            )
        cfg = json.loads(path.read_text())
        if cfg.get("split_scheme", scheme) != scheme:
            raise RuntimeError(f"{path} was written under scheme {cfg['split_scheme']!r}.")
        models.update(cfg["models"])
        meta.update({k: v for k, v in cfg.items() if k != "models"})
    return models, meta


configs, config_meta = {}, {}
for scheme in RESULT_DIRS:
    configs[scheme], config_meta[scheme] = load_configs(scheme)

pd.DataFrame(config_meta).loc[["selection_metric", "cv", "best_non_tree"]]

# %% [markdown]
# ## 1. The two splits
#
# Rows, arrival dates and cancellation rate of each partition under each scheme
# (`tables/alt_split_description`). The temporal assignment of every row is written to
# `data/processed/hotel_split_temporal.csv`; rows of the test partition keep the label
# `test` and are not used. `tables/alt_split_crosstab` counts how the rows of the fixed
# split are distributed over the temporal partitions.

# %%
partitions = {scheme: load_partitions(scheme=scheme) for scheme in RESULT_DIRS}

split_rows = []
for scheme, parts in partitions.items():
    for name, frame in parts.items():
        dates = arrival_date(frame)
        split_rows.append(
            {
                "scheme": scheme,
                "partition": name,
                "rows": len(frame),
                "first_arrival": f"{dates.min():%Y-%m-%d}",
                "last_arrival": f"{dates.max():%Y-%m-%d}",
                "cancel_rate": frame[TARGET].mean(),
            }
        )
split_description = pd.DataFrame(split_rows).set_index(["scheme", "partition"])
save_table(split_description, "alt_split_description")
split_description

# %%
clean = load_hotel_clean()
fixed_partition = pd.read_csv(SPLIT_PATH, index_col="row_id")["partition"]
temporal_partition = temporal_partitions(clean, fixed_partition).rename("partition")

for name in ("train", "val"):  # the saved assignment is the one load_partitions() uses
    assert temporal_partition.index[temporal_partition == name].equals(partitions["temporal"][name].index)
temporal_partition.to_csv(DATA_PROCESSED / "hotel_split_temporal.csv")

split_crosstab = pd.crosstab(
    fixed_partition.rename("fixed split (notebook 01)"),
    temporal_partition.rename("temporal scheme"),
)
save_table(split_crosstab, "alt_split_crosstab")
split_crosstab

# %% [markdown]
# The temporal scheme orders rows by **arrival** date. The booking date can be derived as
# arrival date minus `lead_time`; the table below counts, for each temporal partition, how
# many rows were booked before the first arrival date of the validation period
# (`tables/alt_booking_dates`).

# %%
cut_date = arrival_date(partitions["temporal"]["val"]).min()
booking_rows = []
for name, frame in partitions["temporal"].items():
    booked = arrival_date(frame) - pd.to_timedelta(frame["lead_time"], unit="D")
    booking_rows.append(
        {
            "partition": name,
            "rows": len(frame),
            "first_booking": f"{booked.min():%Y-%m-%d}",
            "last_booking": f"{booked.max():%Y-%m-%d}",
            "booked_before_cut": int((booked < cut_date).sum()),
            "share_booked_before_cut": float((booked < cut_date).mean()),
            "rows_arriving_on_cut_date": int((arrival_date(frame) == cut_date).sum()),
        }
    )
booking_dates = pd.DataFrame(booking_rows).set_index("partition")
booking_dates.attrs["cut_date"] = f"{cut_date:%Y-%m-%d}"
save_table(booking_dates, "alt_booking_dates")
print(f"First arrival date of the temporal validation period: {cut_date:%Y-%m-%d}")
booking_dates

# %% [markdown]
# ## 2. Selected hyperparameters under each scheme
#
# The configuration with the highest mean cross-validated Macro-F1 on the training rows of
# each scheme, as stored by notebooks 02 and 04 (`tables/alt_selected_hyperparameters`).


# %%
def format_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items()) if params else "(none)"


hyper_rows = []
for model in MODELS:
    main_params = configs["stratified"][model]["params"]
    alt_params = configs["temporal"][model]["params"]
    differing = [k for k in sorted(set(main_params) | set(alt_params)) if main_params.get(k) != alt_params.get(k)]
    hyper_rows.append(
        {
            "model": DISPLAY_NAMES[model],
            "stratified": format_params(main_params),
            "temporal": format_params(alt_params),
            "identical": not differing,
            "differs_in": ", ".join(differing) if differing else "(nothing)",
        }
    )
selected_hyperparameters = pd.DataFrame(hyper_rows).set_index("model")
save_table(selected_hyperparameters, "alt_selected_hyperparameters")
selected_hyperparameters

# %% [markdown]
# ## 3. Metrics per model under each scheme
#
# For every model and scheme: mean and standard deviation of the cross-validated Macro-F1
# (five folds inside the training rows), validation Macro-F1, accuracy, ROC-AUC, PR-AUC,
# recall and precision on the canceled class, and the gap between the cross-validation
# mean and the validation score, also expressed in fold standard deviations
# (`tables/alt_metrics_by_scheme`). `tables/alt_metric_shift` holds temporal minus
# stratified for each validation metric.

# %%
metric_rows = []
for model in ["dummy"] + MODELS:
    for scheme in RESULT_DIRS:
        entry = configs[scheme][model]
        cv_mean, cv_std = entry["cv_mean"]["f1_macro"], entry["cv_std"]["f1_macro"]
        gap = cv_mean - entry["val"]["f1_macro"]
        metric_rows.append(
            {
                "model": DISPLAY_NAMES[model],
                "scheme": scheme,
                "cv_f1_macro_mean": cv_mean,
                "cv_f1_macro_std": cv_std,
                "val_f1_macro": entry["val"]["f1_macro"],
                "val_accuracy": entry["val"]["accuracy"],
                "val_roc_auc": entry["val"]["roc_auc"],
                "val_pr_auc": entry["val"]["pr_auc"],
                "val_recall_canceled": entry["val"]["recall_1"],
                "val_precision_canceled": entry["val"]["precision_1"],
                "cv_minus_val_f1_macro": gap,
                "gap_in_cv_std": gap / cv_std if cv_std > 1e-6 else np.nan,
            }
        )
metrics_by_scheme = pd.DataFrame(metric_rows).set_index(["model", "scheme"])
save_table(metrics_by_scheme, "alt_metrics_by_scheme")
metrics_by_scheme

# %%
val_columns = [c for c in metrics_by_scheme.columns if c.startswith("val_")]
wide = metrics_by_scheme[val_columns].unstack("scheme")
metric_shift = (wide.xs("temporal", axis=1, level="scheme") - wide.xs("stratified", axis=1, level="scheme")).loc[
    [DISPLAY_NAMES[m] for m in ["dummy"] + MODELS]
]
metric_shift.columns = [f"{c}_temporal_minus_stratified" for c in metric_shift.columns]
save_table(metric_shift, "alt_metric_shift")
metric_shift

# %%
SCHEME_MARKERS = {"stratified": "o", "temporal": "D"}


def scheme_handles() -> list[Line2D]:
    """Legend entries for the two schemes (marker shape and fill; colour stays with the model)."""
    return [
        Line2D([], [], marker="o", ls="", color=TEXT_MUTED, markersize=8, label=SCHEME_LABELS["stratified"]),
        Line2D([], [], marker="D", ls="", markerfacecolor=SURFACE, markeredgecolor=TEXT_MUTED,
               markeredgewidth=2, markersize=7, label=SCHEME_LABELS["temporal"]),
    ]


def dumbbell(ax, values: pd.DataFrame, xlabel: str) -> None:
    """One row per model: filled circle = stratified scheme, open diamond = temporal scheme."""
    for row, model in enumerate(MODELS):
        color = MODEL_COLORS[model]
        a, b = values.loc[model, "stratified"], values.loc[model, "temporal"]
        ax.plot([a, b], [row, row], color=color, lw=2, zorder=2)
        ax.plot(a, row, marker="o", color=color, markeredgecolor=SURFACE, markeredgewidth=1.5, markersize=9, zorder=3)
        ax.plot(b, row, marker="D", markerfacecolor=SURFACE, markeredgecolor=color, markeredgewidth=2,
                markersize=7.5, zorder=3)
    ax.set_yticks(range(len(MODELS)), [DISPLAY_NAMES[m] for m in MODELS])
    ax.set_ylim(len(MODELS) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
for ax, (metric, label) in zip(axes, [("f1_macro", "Validation Macro-F1"), ("roc_auc", "Validation ROC-AUC")]):
    values = pd.DataFrame({s: {m: configs[s][m]["val"][metric] for m in MODELS} for s in RESULT_DIRS})
    dumbbell(ax, values, "")
    ax.set_title(label)
fig.legend(handles=scheme_handles(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
save_fig(fig, "alt_validation_by_scheme")
plt.show()

# %% [markdown]
# ## 4. Rankings and the selected model
#
# Rank (1 = best) of the seven tuned models by cross-validated Macro-F1 and by validation
# Macro-F1 under each scheme (`tables/alt_rankings`), Spearman and Kendall correlations
# between these rankings (`tables/alt_rank_correlations`), and the model each scheme selects
# with the study's rule, the highest mean cross-validated Macro-F1
# (`tables/alt_selected_model`).

# %%
score_columns = {
    f"{scheme} {source}": pd.Series(
        {
            m: configs[scheme][m]["cv_mean"]["f1_macro"] if source == "CV" else configs[scheme][m]["val"]["f1_macro"]
            for m in MODELS
        }
    )
    for scheme in RESULT_DIRS
    for source in ("CV", "validation")
}
scores = pd.DataFrame(score_columns)
ranks = scores.rank(ascending=False, method="min").astype(int)

rankings = pd.concat({"macro_f1": scores, "rank": ranks}, axis=1)
rankings.index = pd.Index([DISPLAY_NAMES[m] for m in rankings.index], name="model")
save_table(rankings, "alt_rankings")
rankings

# %%
pairs = [
    ("stratified CV", "temporal CV"),
    ("stratified validation", "temporal validation"),
    ("stratified CV", "stratified validation"),
    ("temporal CV", "temporal validation"),
    ("stratified CV", "temporal validation"),
]
corr_rows = []
for a, b in pairs:
    corr_rows.append(
        {
            "ranking_a": a,
            "ranking_b": b,
            "n_models": len(MODELS),
            "spearman": spearmanr(scores[a], scores[b]).statistic,
            "kendall": kendalltau(scores[a], scores[b]).statistic,
            "same_top_model": scores[a].idxmax() == scores[b].idxmax(),
        }
    )
rank_correlations = pd.DataFrame(corr_rows).set_index(["ranking_a", "ranking_b"])
save_table(rank_correlations, "alt_rank_correlations")
rank_correlations

# %%
selected_rows = []
for scheme in RESULT_DIRS:
    by_cv = scores[f"{scheme} CV"].idxmax()
    by_val = scores[f"{scheme} validation"].idxmax()
    runner_up = scores[f"{scheme} CV"].drop(by_cv).idxmax()
    selected_rows.append(
        {
            "scheme": scheme,
            "selected_by_cv": DISPLAY_NAMES[by_cv],
            "cv_f1_macro": scores.loc[by_cv, f"{scheme} CV"],
            "cv_f1_macro_std": configs[scheme][by_cv]["cv_std"]["f1_macro"],
            "val_f1_macro_of_selected": scores.loc[by_cv, f"{scheme} validation"],
            "runner_up_by_cv": DISPLAY_NAMES[runner_up],
            "cv_margin_over_runner_up": scores.loc[by_cv, f"{scheme} CV"] - scores.loc[runner_up, f"{scheme} CV"],
            "best_on_validation": DISPLAY_NAMES[by_val],
            "val_f1_macro_of_best": scores.loc[by_val, f"{scheme} validation"],
            "cv_choice_is_best_on_validation": by_cv == by_val,
            "best_non_tree_by_cv": DISPLAY_NAMES[config_meta[scheme]["best_non_tree"]],
        }
    )
selected_model = pd.DataFrame(selected_rows).set_index("scheme")
save_table(selected_model.T, "alt_selected_model")
selected_model.T

# %% [markdown]
# ## New fits used by sections 5 and 6
#
# Each task fits one pipeline on the training rows of one scheme and predicts the validation
# rows of that scheme:
#
# - `stratified`: main-study hyperparameters on the stratified training rows;
# - `temporal`: re-tuned hyperparameters on the earlier period;
# - `frozen`: main-study hyperparameters on the earlier period (skipped when the two
#   configurations are identical, in which case the `temporal` fit is reused).
#
# For the first two, out-of-fold probabilities on the training rows are also computed with the
# study's five folds (section 6). `tables/alt_consistency_check` compares the validation
# Macro-F1 recomputed here with the value stored by notebooks 02 and 04.


# %%
def fit_predict(name: str, params: dict, X_train, y_train, X_val, with_oof: bool) -> dict:
    """Fit on the training rows, predict validation; optionally out-of-fold training probabilities."""
    from sklearn.model_selection import cross_val_predict

    from src.evaluation import make_cv
    from src.models import build_model

    model = build_model(name, **params).fit(X_train, y_train)
    out = {"val_pred": model.predict(X_val), "val_score": model.predict_proba(X_val)[:, 1]}
    if with_oof:
        out["oof_score"] = cross_val_predict(
            build_model(name, **params), X_train, y_train, cv=make_cv(), method="predict_proba"
        )[:, 1]
    return out


xy = {scheme: {name: split_xy(frame) for name, frame in parts.items()} for scheme, parts in partitions.items()}

tasks = {}
for model in MODELS:
    main_params = configs["stratified"][model]["params"]
    alt_params = configs["temporal"][model]["params"]
    tasks[("stratified", model)] = ("stratified", main_params, True)
    tasks[("temporal", model)] = ("temporal", alt_params, True)
    if main_params != alt_params:
        tasks[("frozen", model)] = ("temporal", main_params, False)

results = Parallel(n_jobs=-1)(
    delayed(fit_predict)(
        model, params, xy[scheme]["train"][0], xy[scheme]["train"][1], xy[scheme]["val"][0], with_oof
    )
    for (_, model), (scheme, params, with_oof) in tasks.items()
)
fits = dict(zip(tasks, results))

# k-NN: with many identical feature vectors, ties at the k-th neighbour are broken differently
# when the neighbour search runs with a different number of threads (worker processes get
# fewer threads than the notebook kernel). Its validation predictions are therefore recomputed
# here, in the kernel process, exactly as notebooks 02 and 04 computed them.
for (kind, model), (scheme, params, _) in tasks.items():
    if model == "knn":
        fits[(kind, model)].update(
            fit_predict(model, params, xy[scheme]["train"][0], xy[scheme]["train"][1], xy[scheme]["val"][0], False)
        )

for model in MODELS:  # identical configurations: the temporal fit is the frozen fit
    fits.setdefault(("frozen", model), fits[("temporal", model)])
print(f"{len(tasks)} pipelines fitted")

# %%
y_val = {scheme: xy[scheme]["val"][1] for scheme in RESULT_DIRS}
y_train = {scheme: xy[scheme]["train"][1] for scheme in RESULT_DIRS}

consistency_rows = []
for scheme in RESULT_DIRS:
    for model in MODELS:
        fit = fits[(scheme, model)]
        recomputed = classification_metrics(y_val[scheme], fit["val_pred"], fit["val_score"])
        stored = configs[scheme][model]["val"]
        consistency_rows.append(
            {
                "scheme": scheme,
                "model": DISPLAY_NAMES[model],
                "val_f1_macro_stored": stored["f1_macro"],
                "val_f1_macro_recomputed": recomputed["f1_macro"],
                "max_abs_difference_all_metrics": max(abs(recomputed[k] - stored[k]) for k in stored),
            }
        )
consistency_check = pd.DataFrame(consistency_rows).set_index(["scheme", "model"])
# A larger difference means the saved configurations and this code no longer match
# (re-run notebooks 02 and 04 under both schemes first).
assert consistency_check["max_abs_difference_all_metrics"].max() < 2e-3, "stored results are out of date"
save_table(consistency_check, "alt_consistency_check", float_format="%.6f")
consistency_check

# %% [markdown]
# ## 5. Split effect without re-tuning
#
# The hyperparameters selected in the main study are fitted on the earlier period and scored
# on the later period, next to the configuration re-tuned inside the earlier period
# (`tables/alt_frozen_vs_retuned`). Both columns use the same training and validation rows;
# only the hyperparameters differ.

# %%
frozen_rows = []
for model in MODELS:
    frozen = classification_metrics(
        y_val["temporal"], fits[("frozen", model)]["val_pred"], fits[("frozen", model)]["val_score"]
    )
    retuned = classification_metrics(
        y_val["temporal"], fits[("temporal", model)]["val_pred"], fits[("temporal", model)]["val_score"]
    )
    row = {
        "model": DISPLAY_NAMES[model],
        "identical_hyperparameters": configs["stratified"][model]["params"] == configs["temporal"][model]["params"],
    }
    for metric in METRICS:
        row[f"{metric}_main_config"] = frozen[metric]
        row[f"{metric}_retuned"] = retuned[metric]
        row[f"{metric}_retuned_minus_main"] = retuned[metric] - frozen[metric]
    frozen_rows.append(row)
frozen_vs_retuned = pd.DataFrame(frozen_rows).set_index("model")
save_table(frozen_vs_retuned, "alt_frozen_vs_retuned")
frozen_vs_retuned

# %% [markdown]
# ## 6. Decision threshold and base rate
#
# For each model and scheme:
#
# - cancellation rate of the training and validation rows, and the share of rows the model
#   predicts as canceled (out-of-fold on training, and on validation);
# - validation Macro-F1 with the pipeline's default decision rule;
# - the threshold that maximises Macro-F1 on the out-of-fold training probabilities (grid
#   0.05 to 0.95 in steps of 0.01, first maximum), chosen without the validation rows, and
#   the validation Macro-F1 at that threshold;
# - as a diagnostic only, the threshold that maximises Macro-F1 on the validation rows
#   themselves (an upper bound that could not be used for selection);
# - ROC-AUC on the out-of-fold training probabilities and on validation.
#
# Saved as `tables/alt_threshold_analysis`. `tables/alt_shift_decomposition` puts the
# stratified and temporal validation scores of each model next to the temporal score with the
# training-chosen threshold.

# %%
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def macro_f1_by_threshold(y_true, score) -> np.ndarray:
    return np.array([f1_score(y_true, (score >= t).astype(int), average="macro") for t in THRESHOLDS])


threshold_rows = []
for scheme in RESULT_DIRS:
    for model in MODELS:
        fit = fits[(scheme, model)]
        oof_curve = macro_f1_by_threshold(y_train[scheme], fit["oof_score"])
        val_curve = macro_f1_by_threshold(y_val[scheme], fit["val_score"])
        chosen = int(np.argmax(oof_curve))
        oracle = int(np.argmax(val_curve))
        default_f1 = f1_score(y_val[scheme], fit["val_pred"], average="macro")
        threshold_rows.append(
            {
                "scheme": scheme,
                "model": DISPLAY_NAMES[model],
                "train_cancel_rate": y_train[scheme].mean(),
                "val_cancel_rate": y_val[scheme].mean(),
                "oof_predicted_positive_rate": float((fit["oof_score"] > 0.5).mean()),
                "val_predicted_positive_rate": float(np.mean(fit["val_pred"])),
                "val_f1_macro_default": default_f1,
                "threshold_from_oof": THRESHOLDS[chosen],
                "oof_f1_macro_at_threshold": oof_curve[chosen],
                "val_f1_macro_at_oof_threshold": val_curve[chosen],
                "gain_from_oof_threshold": val_curve[chosen] - default_f1,
                "val_best_threshold_diagnostic": THRESHOLDS[oracle],
                "val_f1_macro_at_best_threshold_diagnostic": val_curve[oracle],
                "oof_roc_auc": roc_auc_score(y_train[scheme], fit["oof_score"]),
                "val_roc_auc": roc_auc_score(y_val[scheme], fit["val_score"]),
            }
        )
threshold_analysis = pd.DataFrame(threshold_rows).set_index(["scheme", "model"])
save_table(threshold_analysis, "alt_threshold_analysis")
threshold_analysis

# %%
strat = threshold_analysis.xs("stratified", level="scheme")
temp = threshold_analysis.xs("temporal", level="scheme")
shift_decomposition = pd.DataFrame(
    {
        "val_f1_macro_stratified_default": strat["val_f1_macro_default"],
        "val_f1_macro_temporal_default": temp["val_f1_macro_default"],
        "val_f1_macro_temporal_oof_threshold": temp["val_f1_macro_at_oof_threshold"],
        "change_default_temporal_minus_stratified": temp["val_f1_macro_default"] - strat["val_f1_macro_default"],
        "change_with_oof_threshold": temp["val_f1_macro_at_oof_threshold"] - strat["val_f1_macro_default"],
        "val_roc_auc_stratified": strat["val_roc_auc"],
        "val_roc_auc_temporal": temp["val_roc_auc"],
        "change_roc_auc": temp["val_roc_auc"] - strat["val_roc_auc"],
        "temporal_val_predicted_positive_rate": temp["val_predicted_positive_rate"],
        "temporal_val_cancel_rate": temp["val_cancel_rate"],
    }
)
save_table(shift_decomposition, "alt_shift_decomposition")
shift_decomposition

# %%
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for row, model in enumerate(MODELS):
    color, name = MODEL_COLORS[model], DISPLAY_NAMES[model]
    a = shift_decomposition.loc[name, "val_f1_macro_stratified_default"]
    b = shift_decomposition.loc[name, "val_f1_macro_temporal_default"]
    c = shift_decomposition.loc[name, "val_f1_macro_temporal_oof_threshold"]
    # The three conditions sit on three sub-rows so that near-equal values stay visible.
    ax.plot([min(a, b, c), max(a, b, c)], [row, row], color=color, lw=1.2, alpha=0.45, zorder=2)
    ax.plot(a, row - 0.22, marker="o", color=color, markeredgecolor=SURFACE, markeredgewidth=1.5, markersize=9, zorder=3)
    ax.plot(b, row, marker="D", markerfacecolor=SURFACE, markeredgecolor=color, markeredgewidth=2, markersize=7.5, zorder=3)
    ax.plot(c, row + 0.22, marker="s", color=color, markeredgecolor=SURFACE, markeredgewidth=1.5, markersize=8, zorder=3)
ax.set_yticks(range(len(MODELS)), [DISPLAY_NAMES[m] for m in MODELS])
ax.set_ylim(len(MODELS) - 0.5, -0.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Validation Macro-F1")
ax.set_title("Validation Macro-F1: split scheme and decision threshold")
handles = scheme_handles()
handles[0].set_label("stratified split, default rule")
handles[1].set_label("time-ordered split, default rule")
handles.append(
    Line2D([], [], marker="s", ls="", color=TEXT_MUTED, markersize=7.5,
           label="time-ordered split, threshold chosen on training folds")
)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
save_fig(fig, "alt_threshold_effect")
plt.show()

# %% [markdown]
# ## 7. Permutation feature importance under both schemes
#
# Permutation importance on the validation rows (drop in Macro-F1 when a raw input column is
# shuffled), as saved by notebook 04 under each scheme. `tables/alt_importance_top10` lists
# the ten highest-ranked features per tree model and scheme;
# `tables/alt_importance_rank_agreement` gives, per model, the Spearman correlation over all
# features, the overlap of the two top-ten sets and the top three features of each scheme.

# %%
TREE_MODELS = ["tree", "rf", "adaboost", "gb"]
importance = {}
for scheme, folder in RESULT_DIRS.items():
    path = folder / "q4_feature_importance.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run notebook 04 under the {scheme} scheme first.")
    table = pd.read_csv(path, header=[0, 1], index_col=0)
    importance[scheme] = table.xs("permutation_val_mean", axis=1, level=1)[[DISPLAY_NAMES[m] for m in TREE_MODELS]]

top_rows, agreement_rows = [], []
for model in TREE_MODELS:
    name = DISPLAY_NAMES[model]
    a = importance["stratified"][name].sort_values(ascending=False, kind="stable")
    b = importance["temporal"][name].sort_values(ascending=False, kind="stable")
    for rank in range(10):
        top_rows.append(
            {
                "model": name,
                "rank": rank + 1,
                "stratified_feature": a.index[rank],
                "stratified_importance": a.iloc[rank],
                "temporal_feature": b.index[rank],
                "temporal_importance": b.iloc[rank],
            }
        )
    common = a.index.intersection(b.index)
    agreement_rows.append(
        {
            "model": name,
            "n_features": len(common),
            "spearman": spearmanr(a[common], b[common]).statistic,
            "kendall": kendalltau(a[common], b[common]).statistic,
            "top10_overlap": len(set(a.index[:10]) & set(b.index[:10])),
            "top3_stratified": ", ".join(a.index[:3]),
            "top3_temporal": ", ".join(b.index[:3]),
        }
    )
importance_top10 = pd.DataFrame(top_rows).set_index(["model", "rank"])
importance_rank_agreement = pd.DataFrame(agreement_rows).set_index("model")
save_table(importance_top10, "alt_importance_top10")
save_table(importance_rank_agreement, "alt_importance_rank_agreement")
importance_rank_agreement

# %%
importance_top10

# %% [markdown]
# ## Files written

# %%
written = sorted(p.relative_to(ROOT).as_posix() for folder in ("tables", "figures") for p in (ROOT / folder).glob("alt_*"))
written.append((DATA_PROCESSED / "hotel_split_temporal.csv").relative_to(ROOT).as_posix())
print("\n".join(written))

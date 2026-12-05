# %% [markdown]
# # Question 2 – Classification Algorithms and Error Analysis
#
# **Dataset and split:** the Resort Hotel bookings and the fixed partitions of notebook 01
# (`load_partitions()`; the test partition is not read in this notebook).
#
# **Protocol used for every model**
# - Hyperparameters are chosen by 5-fold stratified cross-validation on the training
#   partition (`src.evaluation.make_cv()`), selection metric Macro-F1.
# - The selected configuration of each model is refitted on the whole training partition
#   and evaluated on the validation partition. Validation scores are never used to choose
#   a hyperparameter.
# - Every model is a `Pipeline` (preprocessing + estimator), so preprocessing is fitted on
#   the training rows of each fit only.
#
# Every table is saved to `tables/q2_*.csv|tex`, every figure to `figures/q2_*.pdf|png`,
# and the selected configurations to `tables/q2_final_configs.json`.

# %%
import sys

sys.path.insert(0, "..")

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import cross_val_predict

from src.config import SCHEME, SEED, TABLES, FIGURES, ROOT, save_fig, save_json, save_table, set_seed
from src.data import CATEGORICAL, FEATURES, METADATA, NUMERIC, TARGET, load_partitions, split_xy
from src.evaluation import (
    CLASS_NAMES,
    N_SPLITS,
    SCORING,
    SELECTION_METRIC,
    classification_metrics,
    confusion_table,
    cv_summary,
    make_cv,
    positive_scores,
)
from src.models import DISPLAY_NAMES, build_model
from src.plotting import GRID, MODEL_COLORS, MODEL_MARKERS, SURFACE, TEXT, TEXT_MUTED, apply_style

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
apply_style()
pd.set_option("display.max_columns", 60, "display.width", 220, "display.float_format", "{:.4f}".format)

T_START = time.perf_counter()
MODELS = ["dummy", "logreg", "nb", "knn"]
TUNED = ["logreg", "nb", "knn"]
METRICS = list(SCORING)  # accuracy, f1_macro, roc_auc, pr_auc
THRESHOLD = 0.5  # the default decision is the model's own predict(): canceled when score > 0.5


def predict_at(scores, threshold: float) -> np.ndarray:
    """Predictions at an explicitly chosen threshold (rule: score >= threshold -> canceled).

    Used only for thresholds chosen on out-of-fold training predictions. Default-threshold
    predictions always come from the fitted model's predict(), which sends an exact 0.5
    tie to class 0, the same rule scikit-learn's CV scorers use.
    """
    return (np.asarray(scores) >= threshold).astype(int)


parts = load_partitions()
train, val = parts["train"], parts["val"]
X_train, y_train = split_xy(train)
X_val, y_val = split_xy(val)
print(f"split scheme: {SCHEME} | seed: {SEED}")
print(f"train: {len(train):,} rows, cancel rate {y_train.mean():.4f}")
print(f"val:   {len(val):,} rows, cancel rate {y_val.mean():.4f}")

# %% [markdown]
# ## 2a. Models and feature representations
#
# Four models: a majority-class dummy baseline, Logistic Regression, Naive Bayes and k-NN
# (`src/models_classical.py`). The table lists the representation each model receives and
# the number of columns it produces when the preprocessing is fitted on the training
# partition. Naive Bayes is implemented with three representations, compared in 2b:
#
# - `gaussian`: the dense matrix used by Logistic Regression, every column Gaussian;
# - `mixed`: the same matrix, Gaussian likelihood for numeric columns and Bernoulli
#   likelihood for one-hot columns;
# - `bernoulli`: numeric columns quantile-binned and one-hot encoded, Bernoulli likelihood
#   for every column.

# %%
REPRESENTATIONS = [
    ("dummy", {}, "DummyClassifier(most_frequent)", "ignored", "ignored"),
    ("logreg", {}, "LogisticRegression (L2, lbfgs)", "median impute + standardise", "one-hot"),
    ("knn", {}, "KNeighborsClassifier (Euclidean)", "median impute + standardise", "one-hot"),
    ("nb", {"representation": "gaussian"}, "GaussianNB", "median impute + standardise", "one-hot (treated as Gaussian)"),
    ("nb", {"representation": "mixed"}, "MixedNB = GaussianNB + BernoulliNB", "median impute + standardise (Gaussian)", "one-hot (Bernoulli)"),
    ("nb", {"representation": "bernoulli", "n_bins": 5}, "BernoulliNB", "median impute + quantile bins + one-hot (Bernoulli)", "one-hot (Bernoulli)"),
]

rows = []
for name, params, estimator, numeric_handling, categorical_handling in REPRESENTATIONS:
    prep = build_model(name, **params)["prep"].fit(X_train, y_train)
    n_out = prep.transform(X_train.head(5)).shape[1]
    n_num_out = prep.named_transformers_["num"].transform(X_train[NUMERIC].head(5)).shape[1]
    rows.append(
        {
            "model": DISPLAY_NAMES[name] + (f" ({params['representation']})" if "representation" in params else ""),
            "estimator": estimator,
            "numeric columns": numeric_handling,
            "categorical columns": categorical_handling,
            "columns from numeric": n_num_out,
            "columns from categorical": n_out - n_num_out,
            "total columns": n_out,
        }
    )
representations = pd.DataFrame(rows).set_index("model")
save_table(representations, "q2_representations")
representations

# %% [markdown]
# ## 2b. Hyperparameter search
#
# Two or more hyperparameters per model, all evaluated with the same 5-fold CV on the
# training partition and the same four metrics. The standard deviation is the sample
# standard deviation over the five folds. For each model the configuration with the
# highest mean CV Macro-F1 is selected (ties: first in grid order).

# %%
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
K_GRID = [1, 3, 5, 9, 15, 25, 35, 51, 75, 101, 151]
VAR_SMOOTHING_GRID = [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
ALPHA_GRID = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]
MIXED_ALPHA_GRID = [0.1, 1.0, 10.0]
N_BINS_GRID = [3, 5, 10]

SEARCH_SPACE = {
    "logreg": [{"C": C, "class_weight": cw} for cw in (None, "balanced") for C in C_GRID],
    "nb": (
        [{"representation": "gaussian", "var_smoothing": v} for v in VAR_SMOOTHING_GRID]
        + [
            {"representation": "mixed", "alpha": a, "var_smoothing": v}
            for a in MIXED_ALPHA_GRID
            for v in VAR_SMOOTHING_GRID
        ]
        + [
            {"representation": "bernoulli", "n_bins": b, "alpha": a}
            for b in N_BINS_GRID
            for a in ALPHA_GRID
        ]
    ),
    "knn": [{"n_neighbors": k, "weights": w} for w in ("uniform", "distance") for k in K_GRID],
}

search_space = pd.DataFrame(
    [
        ("Logistic Regression", "C (inverse L2 strength)", C_GRID),
        ("Logistic Regression", "class_weight", ["none", "balanced"]),
        ("Naive Bayes", "representation", ["gaussian", "mixed", "bernoulli"]),
        ("Naive Bayes", "var_smoothing (gaussian, mixed)", VAR_SMOOTHING_GRID),
        ("Naive Bayes", "alpha (mixed)", MIXED_ALPHA_GRID),
        ("Naive Bayes", "alpha (bernoulli)", ALPHA_GRID),
        ("Naive Bayes", "n_bins (bernoulli)", N_BINS_GRID),
        ("k-NN", "n_neighbors", K_GRID),
        ("k-NN", "weights", ["uniform", "distance"]),
    ],
    columns=["model", "hyperparameter", "values"],
)
search_space["values"] = search_space["values"].map(lambda v: ", ".join(f"{x:g}" if isinstance(x, float) else str(x) for x in v))
search_space["configurations of the model"] = search_space["model"].map(
    {DISPLAY_NAMES[m]: len(SEARCH_SPACE[m]) for m in TUNED}
)
save_table(search_space, "q2_search_space", index=False)
search_space


# %%
def cv_row(name: str, params: dict, return_train_score: bool = True, expect_no_convergence: bool = False) -> dict:
    """5-fold CV of one configuration on the training partition: mean and std of all metrics.

    No warning is silenced, except ConvergenceWarning when ``expect_no_convergence`` is
    set (only for the unscaled logistic regression of the scaling ablation, whose
    iteration count is reported in the table).
    """
    with warnings.catch_warnings():
        if expect_no_convergence:
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
        res = cv_summary(
            build_model(name, **params), X_train, y_train, n_jobs=1, return_train_score=return_train_score
        )
    row = {}
    for metric in METRICS:
        row[f"cv_{metric}_mean"] = res["mean"][f"test_{metric}"]
        row[f"cv_{metric}_std"] = res["std"][f"test_{metric}"]
    if return_train_score:
        row[f"train_{SELECTION_METRIC}_mean"] = res["mean"][f"train_{SELECTION_METRIC}"]
    return row


def fmt_params(params: dict) -> str:
    if not params:
        return "–"
    return ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())


def run_search(name: str) -> pd.DataFrame:
    grid = SEARCH_SPACE[name]
    rows = Parallel(n_jobs=-1)(delayed(cv_row)(name, params) for params in grid)
    table = pd.concat([pd.DataFrame(grid), pd.DataFrame(rows)], axis=1)
    table.index.name = "config"
    table["rank"] = table[f"cv_{SELECTION_METRIC}_mean"].rank(ascending=False, method="first").astype(int)
    return table


searches, selected = {}, {}
for name in TUNED:
    t0 = time.perf_counter()
    searches[name] = run_search(name)
    best = int(searches[name][f"cv_{SELECTION_METRIC}_mean"].idxmax())
    selected[name] = dict(SEARCH_SPACE[name][best])
    out = searches[name].copy()
    if "class_weight" in out:
        out["class_weight"] = out["class_weight"].fillna("none")
    save_table(out, f"q2_search_{name}")
    print(f"{DISPLAY_NAMES[name]}: {len(out)} configurations in {time.perf_counter() - t0:.0f} s -> selected {selected[name]}")
selected["dummy"] = {}

# %%
searches["logreg"].assign(class_weight=lambda d: d["class_weight"].fillna("none")).sort_values("rank").head(8)

# %%
searches["nb"].sort_values("rank").groupby("representation").head(3)

# %%
searches["knn"].sort_values("rank").head(8)

# %%
score, spread = f"cv_{SELECTION_METRIC}_mean", f"cv_{SELECTION_METRIC}_std"
STYLES = [("-", "o"), ("--", "s"), (":", "^")]


def draw_curves(ax, table, x, groups, color, selected_row):
    """One line per group (label -> boolean mask), +/- 1 std band, ring on the selected configuration."""
    for (label, mask), (linestyle, marker) in zip(groups.items(), STYLES):
        sub = table[mask].sort_values(x)
        ax.plot(sub[x], sub[score], linestyle=linestyle, marker=marker, color=color, label=label)
        ax.fill_between(sub[x], sub[score] - sub[spread], sub[score] + sub[spread], color=color, alpha=0.12, linewidth=0)
    if selected_row is not None:
        ax.scatter([selected_row[x]], [selected_row[score]], s=190, facecolor="none", edgecolor=TEXT, linewidth=1.4, zorder=5)
    ax.set_xscale("log")


fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
axes[0, 1].sharey(axes[0, 0])

lr = searches["logreg"]
draw_curves(
    axes[0, 0], lr, "C",
    {"class_weight = none": lr["class_weight"].isna(), "class_weight = balanced": lr["class_weight"].notna()},
    MODEL_COLORS["logreg"], lr.loc[lr["rank"].idxmin()],
)
axes[0, 0].set(title="Logistic Regression", xlabel="C (inverse regularisation strength)", ylabel="CV Macro-F1")
axes[0, 0].legend(loc="lower right")

knn = searches["knn"]
draw_curves(
    axes[0, 1], knn, "n_neighbors",
    {"weights = uniform": knn["weights"] == "uniform", "weights = distance": knn["weights"] == "distance"},
    MODEL_COLORS["knn"], knn.loc[knn["rank"].idxmin()],
)
axes[0, 1].set(title="k-NN", xlabel="n_neighbors (k)")
axes[0, 1].legend(loc="lower center")

nb = searches["nb"]
nb_best = nb.loc[nb["rank"].idxmin()]
mixed = nb[nb["representation"] == "mixed"]
mixed_alpha = mixed.loc[mixed["rank"].idxmin(), "alpha"]
draw_curves(
    axes[1, 0], nb, "var_smoothing",
    {
        "gaussian": nb["representation"] == "gaussian",
        f"mixed (alpha = {mixed_alpha:g})": (nb["representation"] == "mixed") & (nb["alpha"] == mixed_alpha),
    },
    MODEL_COLORS["nb"],
    nb_best if nb_best["representation"] == "gaussian" or (nb_best["representation"] == "mixed") else None,
)
axes[1, 0].set(title="Naive Bayes: Gaussian likelihoods", xlabel="var_smoothing", ylabel="CV Macro-F1")
axes[1, 0].legend(loc="lower right")

# The all-binary configurations differ by less than the line width, so they are shown as
# an annotated grid (rows: alpha, columns: n_bins) instead of overlapping curves. The grid
# has few, wide columns so the cell values can be large: 13.5 pt here is about 8 pt when the
# 10.5-inch figure is printed 16 cm wide.
bern = nb[nb["representation"] == "bernoulli"].pivot(index="alpha", columns="n_bins", values=score)
ax = axes[1, 1]
oranges = LinearSegmentedColormap.from_list("oranges", [SURFACE, "#f7c4ad", "#eb6834"])
ax.imshow(bern.to_numpy(), cmap=oranges, aspect="auto", vmin=bern.to_numpy().min() - 0.002, vmax=bern.to_numpy().max())
for i in range(bern.shape[0]):
    for j in range(bern.shape[1]):
        ax.text(j, i, f"{bern.iat[i, j]:.4f}", ha="center", va="center", fontsize=13.5, color=TEXT)
if nb_best["representation"] == "bernoulli":
    i, j = bern.index.get_loc(nb_best["alpha"]), bern.columns.get_loc(nb_best["n_bins"])
    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.6))
ax.set_xticks(range(bern.shape[1]), [f"{int(b)}" for b in bern.columns])
ax.set_yticks(range(bern.shape[0]), [f"{a:g}" for a in bern.index])
ax.tick_params(labelsize=12)
ax.set(title="Naive Bayes: all-binary (CV Macro-F1)", xlabel="n_bins", ylabel="alpha (additive smoothing)")
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(length=0)

fig.suptitle(
    f"Hyperparameter search: mean {N_SPLITS}-fold CV Macro-F1 on the training partition "
    "(band: ± 1 std, ring or box: selected)",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q2_tuning_curves")
plt.show()

# %% [markdown]
# ### Controlled preprocessing comparison: with and without standardisation
#
# The selected Logistic Regression and k-NN configurations are cross-validated again with
# the `StandardScaler` step removed; nothing else changes.

# %%
scaling_rows = []
for name in ("logreg", "knn"):
    for scale in (True, False):
        unscaled_logreg = name == "logreg" and not scale
        row = cv_row(name, {**selected[name], "scale": scale}, return_train_score=False, expect_no_convergence=unscaled_logreg)
        iterations = np.nan
        if name == "logreg":  # optimiser iterations of one fit on the whole training partition
            with warnings.catch_warnings():
                if unscaled_logreg:
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                fitted = build_model(name, **selected[name], scale=scale).fit(X_train, y_train)
            iterations = int(fitted["clf"].n_iter_[0])
        scaling_rows.append(
            {
                "model": DISPLAY_NAMES[name],
                "numeric columns standardised": scale,
                **row,
                "lbfgs_iterations_full_fit": iterations,
                "lbfgs_max_iter": 5000 if name == "logreg" else np.nan,
            }
        )
scaling_ablation = pd.DataFrame(scaling_rows).set_index(["model", "numeric columns standardised"])
save_table(scaling_ablation, "q2_scaling_ablation")
scaling_ablation

# %% [markdown]
# ### Control for the Naive Bayes comparison: same representation, different model
#
# Logistic Regression is fitted on exactly the all-binary representation of the
# Bernoulli Naive Bayes (same `QuantileBinner`, same one-hot columns, same `n_bins`,
# inside the Pipeline, same CV folds). Logistic Regression uses the selected `C`, once with
# the selected class weighting and once without, so that both the representation and the
# imbalance treatment can be held fixed. If the selected Naive Bayes is not the Bernoulli
# variant, the best Bernoulli configuration of the search is used.

# %%
bernoulli_rows = searches["nb"][searches["nb"]["representation"] == "bernoulli"]
nb_bernoulli = dict(SEARCH_SPACE["nb"][int(bernoulli_rows[f"cv_{SELECTION_METRIC}_mean"].idxmax())])
n_bins_control = int(nb_bernoulli["n_bins"])
lr_C = selected["logreg"]["C"]
lr_cw = selected["logreg"].get("class_weight")

CONTROL = [
    ("Naive Bayes (Bernoulli)", "all-binary", "nb", nb_bernoulli),
    ("Logistic Regression", "all-binary", "logreg", {"C": lr_C, "class_weight": None, "representation": "binned", "n_bins": n_bins_control}),
    ("Logistic Regression", "dense (own)", "logreg", {"C": lr_C, "class_weight": None}),
]
if lr_cw is not None:
    CONTROL += [
        ("Logistic Regression", "all-binary", "logreg", {"C": lr_C, "class_weight": lr_cw, "representation": "binned", "n_bins": n_bins_control}),
        ("Logistic Regression", "dense (own)", "logreg", {"C": lr_C, "class_weight": lr_cw}),
    ]
control_rows = Parallel(n_jobs=-1)(delayed(cv_row)(name, params, return_train_score=False) for _, _, name, params in CONTROL)
nb_vs_lr = pd.DataFrame(
    [
        {
            "model": label,
            "representation": representation,
            "class_weight": params.get("class_weight") or "none",
            "hyperparameters": fmt_params({k: v for k, v in params.items() if k not in ("representation", "class_weight")}),
            **row,
        }
        for (label, representation, _, params), row in zip(CONTROL, control_rows)
    ]
).set_index(["model", "representation", "class_weight"])
save_table(nb_vs_lr, "q2_nb_vs_lr_same_representation")
nb_vs_lr

# %% [markdown]
# ## 2c. Evaluation of the selected configurations
#
# Each selected configuration is refitted on the whole training partition and evaluated on
# the validation partition: Accuracy, Macro-F1, per-class precision / recall / F1,
# confusion matrix, ROC-AUC and PR-AUC. CV mean ± std on the training partition is
# reported next to it. The positive class is "canceled" (label 1). Default predictions are
# the fitted model's own `predict()` (a score of exactly 0.5 goes to class 0), the same rule
# scikit-learn's CV scorers use; the table `q2_threshold_ties` counts how many validation
# scores are exactly 0.5. Explicitly chosen thresholds use `score >= threshold`.

# %%
final_models, val_scores, val_pred, cv_results = {}, {}, {}, {}
for name in MODELS:
    cv_results[name] = cv_summary(build_model(name, **selected[name]), X_train, y_train)
    final_models[name] = build_model(name, **selected[name]).fit(X_train, y_train)
    val_scores[name] = positive_scores(final_models[name], X_val)
    val_pred[name] = final_models[name].predict(X_val)

threshold_ties = pd.DataFrame(
    {
        DISPLAY_NAMES[m]: {
            "validation scores exactly 0.5": int((val_scores[m] == THRESHOLD).sum()),
            "predictions that would differ under the rule score >= 0.5": int(
                (predict_at(val_scores[m], THRESHOLD) != val_pred[m]).sum()
            ),
        }
        for m in MODELS
    }
).T
threshold_ties.index.name = "model"
save_table(threshold_ties, "q2_threshold_ties")
threshold_ties

validation_metrics = pd.DataFrame(
    {DISPLAY_NAMES[m]: classification_metrics(y_val, val_pred[m], val_scores[m]) for m in MODELS}
).T
validation_metrics.index.name = "model"
save_table(validation_metrics, "q2_validation_metrics")

cv_metrics = pd.DataFrame(
    {
        DISPLAY_NAMES[m]: {
            f"{metric}_{stat}": cv_results[m][stat][f"test_{metric}"] for metric in METRICS for stat in ("mean", "std")
        }
        for m in MODELS
    }
).T
cv_metrics.index.name = "model"
save_table(cv_metrics, "q2_cv_metrics")

selected_configs = pd.DataFrame(
    {
        DISPLAY_NAMES[m]: {
            "selected hyperparameters": fmt_params(selected[m]),
            **{
                f"CV {metric}": f"{cv_results[m]['mean'][f'test_{metric}']:.4f} ± {cv_results[m]['std'][f'test_{metric}']:.4f}"
                for metric in METRICS
            },
            **{f"validation {metric}": validation_metrics.loc[DISPLAY_NAMES[m], metric] for metric in METRICS},
        }
        for m in MODELS
    }
).T
selected_configs.index.name = "model"
save_table(selected_configs, "q2_selected_configs")
selected_configs

# %%
validation_metrics

# %%
support = y_val.value_counts().sort_index()
per_class = pd.DataFrame(
    [
        {
            "model": DISPLAY_NAMES[m],
            "class": CLASS_NAMES[label],
            "precision": validation_metrics.loc[DISPLAY_NAMES[m], f"precision_{label}"],
            "recall": validation_metrics.loc[DISPLAY_NAMES[m], f"recall_{label}"],
            "f1": validation_metrics.loc[DISPLAY_NAMES[m], f"f1_{label}"],
            "support": int(support[label]),
        }
        for m in MODELS
        for label in (0, 1)
    ]
).set_index(["model", "class"])
save_table(per_class, "q2_per_class_metrics")
per_class

# %%
confusions = {m: confusion_table(y_val, val_pred[m]) for m in MODELS}
confusion_long = pd.concat(
    {
        DISPLAY_NAMES[m]: pd.DataFrame(
            {
                "count": cm.stack(),
                "share_of_true_class": cm.div(cm.sum(axis=1), axis=0).stack(),
            }
        )
        for m, cm in confusions.items()
    },
    names=["model"],
)
save_table(confusion_long, "q2_confusion_matrices")

blues = LinearSegmentedColormap.from_list("blues", [SURFACE, "#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.7), sharey=True)
for ax, m in zip(axes, MODELS):
    cm = confusions[m]
    share = cm.div(cm.sum(axis=1), axis=0).to_numpy()
    ax.imshow(share, cmap=blues, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm.iat[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center", fontsize=10,
                color="white" if share[i, j] > 0.55 else TEXT,
            )
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES, rotation=90, va="center")
    ax.set_xlabel("Predicted class")
    ax.set_title(DISPLAY_NAMES[m])
    ax.grid(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
axes[0].set_ylabel("True class")
fig.suptitle(
    "Validation confusion matrices (count and share of the true class)",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q2_confusion_matrices")
plt.show()

# %%
prevalence = y_val.mean()
fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.9))
for m in TUNED:
    color, label = MODEL_COLORS[m], DISPLAY_NAMES[m]
    metrics = validation_metrics.loc[label]
    fpr, tpr, _ = roc_curve(y_val, val_scores[m])
    ax_roc.plot(fpr, tpr, color=color, label=f"{label} (AUC {metrics['roc_auc']:.3f})")
    precision, recall, _ = precision_recall_curve(y_val, val_scores[m])
    ax_pr.plot(recall, precision, color=color, label=f"{label} (AUC {metrics['pr_auc']:.3f})")
    # operating point of the 0.5 threshold
    cm = confusions[m].to_numpy()
    ax_roc.scatter([cm[0, 1] / cm[0].sum()], [metrics["recall_1"]], s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=5)
    ax_pr.scatter([metrics["recall_1"]], [metrics["precision_1"]], s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=5)
dummy_label = DISPLAY_NAMES["dummy"]
ax_roc.plot([0, 1], [0, 1], color=MODEL_COLORS["dummy"], linestyle="--", linewidth=1.5,
            label=f"{dummy_label} (AUC {validation_metrics.loc[dummy_label, 'roc_auc']:.3f})")
ax_pr.axhline(prevalence, color=MODEL_COLORS["dummy"], linestyle="--", linewidth=1.5,
              label=f"{dummy_label} (AUC {validation_metrics.loc[dummy_label, 'pr_auc']:.3f})")
ax_roc.set(title="ROC curves (validation)", xlabel="False positive rate", ylabel="True positive rate (recall of canceled)",
           xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
ax_pr.set(title="Precision–recall curves (validation)", xlabel="Recall of canceled", ylabel="Precision of canceled",
          xlim=(-0.01, 1.01), ylim=(-0.01, 1.01))
for ax, loc in ((ax_roc, "lower right"), (ax_pr, "upper right")):
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", linestyle="", color=TEXT_MUTED, markeredgecolor=SURFACE, markersize=8))
    labels.append("operating point at threshold 0.5")
    ax.legend(handles, labels, loc=loc)
fig.tight_layout()
save_fig(fig, "q2_roc_pr_curves")
plt.show()

# %% [markdown]
# ### Reference levels and model rankings under each measure
#
# Numbers needed to judge the measures: class prior, the scores a model obtains without
# using any feature, and the rank of each model under each measure (1 = best).

# %%
dummy_row = validation_metrics.loc[DISPLAY_NAMES["dummy"]]
metric_context = pd.Series(
    {
        "Share of canceled bookings, training partition": y_train.mean(),
        "Share of canceled bookings, validation partition": prevalence,
        "Accuracy of always predicting 'not canceled' (validation)": dummy_row["accuracy"],
        "Macro-F1 of always predicting 'not canceled' (validation)": dummy_row["f1_macro"],
        "Recall of canceled, majority dummy (validation)": dummy_row["recall_1"],
        "ROC-AUC of a constant score": dummy_row["roc_auc"],
        "PR-AUC of a constant score (= prevalence)": dummy_row["pr_auc"],
    },
    name="value",
).to_frame()
save_table(metric_context, "q2_metric_context")

RANKED = ["accuracy", "f1_macro", "roc_auc", "pr_auc", "recall_1", "precision_1"]
metric_rankings = validation_metrics[RANKED].rank(ascending=False, method="min").astype(int).add_prefix("rank_")
metric_rankings = pd.concat([validation_metrics[RANKED], metric_rankings], axis=1)
save_table(metric_rankings, "q2_metric_rankings")
display(metric_context)
metric_rankings

# %% [markdown]
# ## 2d. Class imbalance
#
# ### Class-wise errors of the selected configurations (validation)

# %%
classwise_rows = {}
for m in MODELS:
    cm = confusions[m].to_numpy()
    (tn, fp), (fn, tp) = cm
    classwise_rows[DISPLAY_NAMES[m]] = {
        "canceled bookings missed (FN)": fn,
        "miss rate among canceled": fn / (fn + tp),
        "kept bookings flagged (FP)": fp,
        "false-alarm rate among not canceled": fp / (fp + tn),
        "all errors": fn + fp,
        "share of errors that are FN": fn / (fn + fp),
        "accuracy": validation_metrics.loc[DISPLAY_NAMES[m], "accuracy"],
        "f1_macro": validation_metrics.loc[DISPLAY_NAMES[m], "f1_macro"],
    }
classwise_errors = pd.DataFrame(classwise_rows).T
classwise_errors.index.name = "model"
save_table(classwise_errors, "q2_classwise_errors")
classwise_errors

# %% [markdown]
# ### Controlled interventions
#
# For each model the hyperparameters selected in 2b are kept fixed and only the
# imbalance treatment changes (for Logistic Regression the reference uses
# `class_weight=None` with the selected `C`):
#
# - **none**: reference;
# - **class weights**: `class_weight="balanced"` (Logistic Regression only);
# - **random over-sampling / random under-sampling**: `ResampledClassifier` resamples the
#   rows the classifier is fitted on. It sits after preprocessing inside the Pipeline, so in
#   CV only the training folds are resampled and validation rows are never resampled;
# - **decision threshold**: the reference model with the threshold that maximises Macro-F1
#   on out-of-fold predictions of the training partition (`cross_val_predict`), then applied
#   unchanged to the validation partition.

# %%
THRESHOLDS = np.round(np.arange(0.02, 0.981, 0.01), 2)


def threshold_scores(y_true, scores) -> pd.DataFrame:
    """Accuracy, Macro-F1 and class-1 precision/recall for every threshold in THRESHOLDS."""
    rows = []
    for t in THRESHOLDS:
        m = classification_metrics(y_true, predict_at(scores, t))
        rows.append({"threshold": t, **{k: m[k] for k in ("accuracy", "f1_macro", "precision_1", "recall_1")}})
    return pd.DataFrame(rows)


reference_params = {m: dict(selected[m]) for m in TUNED}
reference_params["logreg"]["class_weight"] = None

oof_scores, threshold_curves, best_threshold = {}, {}, {}
for m in TUNED:
    oof_scores[m] = cross_val_predict(
        build_model(m, **reference_params[m]), X_train, y_train, cv=make_cv(), method="predict_proba", n_jobs=-1
    )[:, 1]
    threshold_curves[m] = threshold_scores(y_train, oof_scores[m])
    best_threshold[m] = float(threshold_curves[m].loc[threshold_curves[m]["f1_macro"].idxmax(), "threshold"])
threshold_curve_table = pd.concat({DISPLAY_NAMES[m]: threshold_curves[m] for m in TUNED}, names=["model"]).droplevel(1)
save_table(threshold_curve_table.set_index("threshold", append=True), "q2_threshold_curves")
pd.Series({DISPLAY_NAMES[m]: best_threshold[m] for m in TUNED}, name="threshold maximising out-of-fold Macro-F1")

# %%
INTERVENTIONS = {
    "none": {},
    "class weights": {"class_weight": "balanced"},
    "random over-sampling": {"resample": "over"},
    "random under-sampling": {"resample": "under"},
}


def intervention_row(name: str, label: str) -> dict:
    """CV on train and validation scores of one model under one intervention."""
    if label == "decision threshold":
        model = build_model(name, **reference_params[name]).fit(X_train, y_train)
        scores = positive_scores(model, X_val)
        pred = predict_at(scores, best_threshold[name])
        cv = {f"cv_{k}_{s}": np.nan for k in ("f1_macro", "accuracy") for s in ("mean", "std")}
        detail = f"threshold = {best_threshold[name]:.2f}"
    else:
        params = {**reference_params[name], **INTERVENTIONS[label]}
        res = cv_row(name, params, return_train_score=False)
        cv = {f"cv_{k}_{s}": res[f"cv_{k}_{s}"] for k in ("f1_macro", "accuracy") for s in ("mean", "std")}
        model = build_model(name, **params).fit(X_train, y_train)
        scores = positive_scores(model, X_val)
        pred = model.predict(X_val)
        clf = model["clf"]
        detail = f"classifier fitted on {getattr(clf, 'n_rows_fitted_', len(X_train)):,} rows"
    val_m = classification_metrics(y_val, pred, scores)
    cm = confusion_table(y_val, pred).to_numpy()
    return {
        "model": DISPLAY_NAMES[name],
        "intervention": label,
        "detail": detail,
        **cv,
        "val_accuracy": val_m["accuracy"],
        "val_f1_macro": val_m["f1_macro"],
        "val_recall_canceled": val_m["recall_1"],
        "val_precision_canceled": val_m["precision_1"],
        "val_recall_not_canceled": val_m["recall_0"],
        "val_precision_not_canceled": val_m["precision_0"],
        "val_FN": cm[1, 0],
        "val_FP": cm[0, 1],
        "val_roc_auc": val_m["roc_auc"],
        "val_pr_auc": val_m["pr_auc"],
    }


jobs = [
    (m, label)
    for m in TUNED
    for label in [*INTERVENTIONS, "decision threshold"]
    if not (label == "class weights" and m != "logreg")
]
interventions = pd.DataFrame(Parallel(n_jobs=-1)(delayed(intervention_row)(m, label) for m, label in jobs))
interventions = interventions.set_index(["model", "intervention"])
save_table(interventions, "q2_imbalance_interventions")
interventions

# %%
fig, (ax_f1, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
for m in TUNED:
    curve = threshold_curves[m]
    for ax, column in ((ax_f1, "f1_macro"), (ax_acc, "accuracy")):
        ax.plot(curve["threshold"], curve[column], color=MODEL_COLORS[m], label=DISPLAY_NAMES[m])
        chosen = curve[curve["threshold"] == best_threshold[m]].iloc[0]
        ax.scatter([chosen["threshold"]], [chosen[column]], s=80, color=MODEL_COLORS[m], edgecolor=SURFACE, linewidth=2, zorder=5)
for ax, title in ((ax_f1, "Macro-F1"), (ax_acc, "Accuracy")):
    ax.axvline(0.5, color=TEXT_MUTED, linestyle=":", linewidth=1.2)
    ax.set(title=f"{title} against the decision threshold", xlabel="Threshold on the predicted probability of 'canceled'", ylabel=title)
ax_acc.axhline(1 - y_train.mean(), color=MODEL_COLORS["dummy"], linestyle="--", linewidth=1.5)
handles, labels = ax_f1.get_legend_handles_labels()
handles += [
    Line2D([], [], marker="o", linestyle="", color=TEXT_MUTED, markeredgecolor=SURFACE, markersize=8),
    Line2D([], [], color=TEXT_MUTED, linestyle=":", linewidth=1.2),
    Line2D([], [], color=MODEL_COLORS["dummy"], linestyle="--", linewidth=1.5),
]
labels += ["threshold with the highest Macro-F1", "default threshold 0.5", f"{DISPLAY_NAMES['dummy']} accuracy"]
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.11))
fig.suptitle(
    "Out-of-fold predictions on the training partition (reference configurations)",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q2_threshold_curves")
plt.show()

# %%
PLOTTED = [("val_accuracy", "Accuracy", "o"), ("val_f1_macro", "Macro-F1", "D"), ("val_recall_canceled", "Recall of canceled", "s")]
order = [*INTERVENTIONS, "decision threshold"]
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), sharex=True, sharey=True)
for ax, m in zip(axes, TUNED):
    sub = interventions.loc[DISPLAY_NAMES[m]]
    for label in sub.index:
        y_pos = order.index(label)
        values = [sub.loc[label, column] for column, _, _ in PLOTTED]
        ax.plot([min(values), max(values)], [y_pos, y_pos], color=GRID, linewidth=2, zorder=1)
        for (column, _, marker), filled in zip(PLOTTED, (True, False, True)):
            ax.scatter(
                [sub.loc[label, column]], [y_pos], marker=marker, s=75, zorder=3, linewidth=1.8,
                facecolor=MODEL_COLORS[m] if filled else SURFACE, edgecolor=MODEL_COLORS[m],
            )
    ax.set_title(DISPLAY_NAMES[m])
    ax.set_xlabel("Validation score")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(order)), order)
axes[0].set_ylim(len(order) - 0.5, -0.5)
handles = [
    Line2D([], [], marker=marker, linestyle="", markersize=8, markeredgewidth=1.8,
           markerfacecolor=TEXT_MUTED if filled else SURFACE, markeredgecolor=TEXT_MUTED)
    for (_, _, marker), filled in zip(PLOTTED, (True, False, True))
]
fig.legend(handles, [label for _, label, _ in PLOTTED], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
fig.suptitle(
    "Effect of the imbalance interventions on the validation partition",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q2_imbalance_interventions")
plt.show()

# %% [markdown]
# ## 2e. Error analysis of a finalized candidate
#
# The candidate is the non-dummy model with the highest CV Macro-F1 (chosen by CV, not by
# validation score). Its validation errors are examined; the test partition is not touched.
#
# ### Misclassified validation examples
#
# A validation booking has an *exact training twin* when at least one training booking has
# exactly the same values in all model features (rows were de-duplicated before the split,
# so twins differ only in columns that are not features). Examples are selected by fixed
# rules, in this order, without overlap:
#
# 1. the 6 false negatives with the lowest predicted probability of cancellation among
#    validation bookings **without** a training twin;
# 2. the 6 false positives with the highest predicted probability among bookings without a
#    training twin;
# 3. the 4 remaining errors without a twin whose score is closest to the threshold 0.5;
# 4. shown separately: the 2 most confident false negatives and the 2 most confident false
#    positives **with** a training twin.
#
# Ties are broken by row id (ascending). The twin counts are saved in `q2_twin_counts`.

# %%
best_non_tree = max(TUNED, key=lambda m: cv_results[m]["mean"][f"test_{SELECTION_METRIC}"])
print("finalized candidate analysed:", DISPLAY_NAMES[best_non_tree], selected[best_non_tree])

def outcome_frame(m: str) -> pd.DataFrame:
    """Validation rows with the true label, the prediction of model ``m`` and the outcome type."""
    frame = val[FEATURES + METADATA].copy()
    frame.insert(0, "p_canceled", val_scores[m])
    frame.insert(0, "predicted", val_pred[m])
    frame.insert(0, "true", y_val)
    frame["outcome"] = np.select(
        [(frame["true"] == 1) & (frame["predicted"] == 1), (frame["true"] == 1) & (frame["predicted"] == 0),
         (frame["true"] == 0) & (frame["predicted"] == 1)],
        ["TP", "FN", "FP"], default="TN",
    )
    frame["error"] = frame["true"] != frame["predicted"]
    return frame


def feature_key(X: pd.DataFrame) -> pd.Series:
    """One hash per row over all feature values (used to find identical feature vectors)."""
    return pd.util.hash_pandas_object(X[FEATURES], index=False)


twins = pd.DataFrame({"key": feature_key(X_train), "y": y_train}).groupby("key")["y"].agg(["size", "mean"])
val_key = feature_key(X_val)
identical_in_train = val_key.map(twins["size"]).fillna(0).astype(int)
identical_cancel_rate = val_key.map(twins["mean"])

errors = outcome_frame(best_non_tree)

errors["has_training_twin"] = identical_in_train > 0
errors["distance_to_threshold"] = (errors["p_canceled"] - THRESHOLD).abs()


def pick(frame: pd.DataFrame, n: int, by: str, ascending: bool, label: str) -> pd.DataFrame:
    """The first ``n`` rows ordered by ``by``, ties broken by ascending row id."""
    ordered = frame.reset_index().sort_values([by, "row_id"], ascending=[ascending, True], kind="stable")
    return ordered.head(n).set_index("row_id").assign(selection=label)


wrong = errors[errors["error"]].sort_index()
no_twin, with_twin = wrong[~wrong["has_training_twin"]], wrong[wrong["has_training_twin"]]
confident_fn = pick(no_twin[no_twin["outcome"] == "FN"], 6, "p_canceled", True, "most confident false negative (no training twin)")
confident_fp = pick(no_twin[no_twin["outcome"] == "FP"], 6, "p_canceled", False, "most confident false positive (no training twin)")
borderline = pick(
    no_twin.drop(index=confident_fn.index.union(confident_fp.index)), 4, "distance_to_threshold", True,
    "closest to the threshold (no training twin)",
)
twin_fn = pick(with_twin[with_twin["outcome"] == "FN"], 2, "p_canceled", True, "false negative WITH an exact training twin")
twin_fp = pick(with_twin[with_twin["outcome"] == "FP"], 2, "p_canceled", False, "false positive WITH an exact training twin")
examples = pd.concat([confident_fn, confident_fp, borderline, twin_fn, twin_fp])
assert examples.index.is_unique and len(examples) >= 12
examples.insert(0, "identical_in_train", identical_in_train.loc[examples.index])
examples.insert(1, "cancel_rate_of_identical_in_train", identical_cancel_rate.loc[examples.index])
examples = examples[
    ["selection", "outcome", "true", "predicted", "p_canceled", "identical_in_train",
     "cancel_rate_of_identical_in_train", *FEATURES, *METADATA]
]
save_table(examples, "q2_misclassified_examples")
print(f"{int(errors['error'].sum()):,} validation errors in total; {len(examples)} examples saved")
display(examples)

# Twin counts: how many validation bookings have an exact training twin, and how each model does on them.
twin_group = pd.Series(
    np.select(
        [identical_in_train == 0, identical_cancel_rate == 0, identical_cancel_rate == 1],
        ["no training twin", "twin(s), all kept", "twin(s), all canceled"],
        default="twin(s), mixed outcomes",
    ),
    index=val.index,
)
twin_rows = []
for group in ["no training twin", "twin(s), all kept", "twin(s), all canceled", "twin(s), mixed outcomes", "any training twin"]:
    mask = (twin_group != "no training twin") if group == "any training twin" else (twin_group == group)
    row = {
        "validation bookings": int(mask.sum()),
        "share of validation": mask.mean(),
        "cancel rate": y_val[mask].mean() if mask.any() else np.nan,
        "training rows matched": int(identical_in_train[mask].sum()),
    }
    for m in TUNED:
        row[f"error rate {DISPLAY_NAMES[m]}"] = (val_pred[m][mask.to_numpy()] != y_val[mask]).mean() if mask.any() else np.nan
    twin_rows.append({"group": group, **row})
twin_counts = pd.DataFrame(twin_rows).set_index("group")
save_table(twin_counts, "q2_twin_counts")
twin_counts

# %% [markdown]
# ### Error patterns by input characteristic
#
# For each group of validation bookings: size, cancellation rate, overall error rate,
# miss rate among canceled bookings (FN rate) and false-alarm rate among kept bookings
# (FP rate). All groupings are fixed rules on feature values; the agent and price groups
# use training-partition frequencies and quartiles. `country` is not a feature (it is
# corrected at check-in, see `src/data.py`) and is not used here either.

# %%
top_agents = X_train["agent"].value_counts().head(5).index
adr_edges = X_train["adr"].quantile([0.25, 0.5, 0.75]).to_numpy()
nights = val["stays_in_weekend_nights"] + val["stays_in_week_nights"]

# Groupings depend on feature values only, so they are the same for every model.
GROUPINGS = {
    "lead_time (days)": pd.cut(val["lead_time"], [-1, 7, 30, 90, 180, np.inf], labels=["0–7", "8–30", "31–90", "91–180", "181+"]),
    "deposit_type": val["deposit_type"],
    "market_segment": val["market_segment"],
    "distribution_channel": val["distribution_channel"],
    "customer_type": val["customer_type"],
    "is_repeated_guest": val["is_repeated_guest"].map({0: "no", 1: "yes"}),
    "previous_cancellations": pd.Series(np.where(val["previous_cancellations"] > 0, "1 or more", "0"), index=val.index),
    "total_of_special_requests": val["total_of_special_requests"].clip(upper=2).map({0: "0", 1: "1", 2: "2 or more"}),
    "agent (5 most frequent in training)": (
        ("agent " + val["agent"].astype(str)).where(val["agent"].isin(top_agents), "other agent").where(val["agent"].notna(), "missing (no agent)")
    ),
    "company": pd.Series(np.where(val["company"].isna(), "missing (no company)", "company recorded"), index=val.index),
    "total nights": pd.cut(nights, [-1, 1, 3, 7, np.inf], labels=["0–1", "2–3", "4–7", "8+"]),
    "adr (training quartiles)": pd.cut(val["adr"], [-np.inf, *adr_edges, np.inf], labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]),
    "meal": val["meal"],
    "reserved_room_type": val["reserved_room_type"],
    "arrival_date_year (metadata)": val["arrival_date_year"].astype(str),
    "identical feature vector in training": twin_group,
}
ORDERED = ["lead_time (days)", "total_of_special_requests", "total nights", "adr (training quartiles)"]


def pattern_table(frame: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Error statistics of ``frame`` per group (binned groups keep their natural order)."""
    g = frame.groupby(groups, sort=True, observed=True)
    size = g.size()
    n_pos = g["true"].sum()
    n_neg = size - n_pos
    fn = g["outcome"].agg(lambda o: int((o == "FN").sum()))
    fp = g["outcome"].agg(lambda o: int((o == "FP").sum()))
    table = pd.DataFrame(
        {
            "n": size,
            "share_of_validation": size / len(frame),
            "cancel_rate": g["true"].mean(),
            "mean_p_canceled": g["p_canceled"].mean(),
            "error_rate": g["error"].mean(),
            "FN": fn,
            "FN_rate": fn / n_pos.where(n_pos > 0),
            "FP": fp,
            "FP_rate": fp / n_neg.where(n_neg > 0),
            "share_of_all_errors": (fn + fp) / frame["error"].sum(),
        }
    )
    table.index = table.index.astype(str)
    return table


def all_patterns(frame: pd.DataFrame) -> pd.DataFrame:
    everything = pd.Series("all validation bookings", index=frame.index)
    tables = {"overall": pattern_table(frame, everything)}
    tables |= {name: pattern_table(frame, groups) for name, groups in GROUPINGS.items()}
    return pd.concat(tables, names=["characteristic", "group"])


error_patterns = all_patterns(errors)
save_table(error_patterns, "q2_error_patterns")

# The same table for all three tuned models (the figure and the examples use the candidate above).
error_patterns_all = pd.concat({DISPLAY_NAMES[m]: all_patterns(outcome_frame(m)) for m in TUNED}, names=["model"])
save_table(error_patterns_all, "q2_error_patterns_all_models")
error_patterns.loc[["overall", "lead_time (days)", "deposit_type", "market_segment", "total_of_special_requests", "previous_cancellations", "agent (5 most frequent in training)", "identical feature vector in training"]]

# %%
PANELS = ["lead_time (days)", "market_segment", "agent (5 most frequent in training)", "adr (training quartiles)", "deposit_type", "customer_type"]
MIN_GROUP = 30
color = MODEL_COLORS[best_non_tree]
fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2), sharex=True)
for ax, name in zip(axes.ravel(), PANELS):
    sub = error_patterns.loc[name]
    sub = sub[sub["n"] >= MIN_GROUP]
    if name not in ORDERED:
        sub = sub.sort_values("n", ascending=False)
    y_pos = np.arange(len(sub))
    ax.hlines(y_pos, sub[["FN_rate", "FP_rate"]].min(axis=1), sub[["FN_rate", "FP_rate"]].max(axis=1), color=GRID, linewidth=2, zorder=1)
    ax.scatter(sub["FN_rate"], y_pos, s=75, facecolor=color, edgecolor=color, linewidth=1.8, zorder=3)
    ax.scatter(sub["FP_rate"], y_pos, s=75, facecolor=SURFACE, edgecolor=color, linewidth=1.8, zorder=3)
    ax.set_yticks(y_pos, [f"{group}  (n={n:,})" for group, n in zip(sub.index, sub["n"])])
    ax.set_ylim(len(sub) - 0.5, -0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_title(name)
    ax.grid(axis="y", visible=False)
for ax in axes[1]:
    ax.set_xlabel("Rate on the validation partition")
handles = [
    Line2D([], [], marker="o", linestyle="", markersize=8, markeredgewidth=1.8, markerfacecolor=color, markeredgecolor=color),
    Line2D([], [], marker="o", linestyle="", markersize=8, markeredgewidth=1.8, markerfacecolor=SURFACE, markeredgecolor=color),
]
fig.legend(
    handles,
    ["FN rate: canceled bookings predicted 'not canceled'", "FP rate: kept bookings predicted 'canceled'"],
    loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05),
)
fig.suptitle(
    f"Error rates of {DISPLAY_NAMES[best_non_tree]} by booking characteristic (groups with at least {MIN_GROUP} validation bookings)",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q2_error_patterns")
plt.show()

# %% [markdown]
# ### Numeric profile of each outcome
#
# Mean of every numeric feature for the four outcomes, so that missed cancellations (FN)
# can be compared with detected ones (TP) and false alarms (FP) with correct rejections (TN).

# %%
numeric_contrast = errors.groupby("outcome")[["p_canceled", *NUMERIC]].mean().T[["TP", "FN", "TN", "FP"]]
numeric_contrast.loc["n bookings"] = errors["outcome"].value_counts()
save_table(numeric_contrast, "q2_error_numeric_profile")
numeric_contrast

# %% [markdown]
# ### Reliability of the predicted probabilities and error overlap between models
#
# Observed cancellation rate per predicted-probability bin (validation), and how many
# validation bookings are misclassified by one, two or all three tuned models.

# %%
bins = np.linspace(0, 1, 11)
reliability_rows = []
for m in TUNED:
    binned = pd.cut(pd.Series(val_scores[m], index=y_val.index), bins, include_lowest=True)
    table = pd.DataFrame({"p": val_scores[m], "y": y_val.to_numpy(), "err": (val_pred[m] != y_val).to_numpy()}, index=y_val.index)
    grouped = table.groupby(binned, observed=True)
    part = pd.DataFrame(
        {"n": grouped.size(), "mean_predicted": grouped["p"].mean(), "observed_cancel_rate": grouped["y"].mean(), "error_rate": grouped["err"].mean()}
    )
    part.index = part.index.astype(str)
    reliability_rows.append(part.assign(model=DISPLAY_NAMES[m]).set_index("model", append=True).swaplevel())
reliability = pd.concat(reliability_rows)
reliability.index.names = ["model", "predicted probability bin"]
save_table(reliability, "q2_reliability")

fig, ax = plt.subplots(figsize=(5.6, 5.0))
ax.plot([0, 1], [0, 1], color=TEXT_MUTED, linestyle=":", linewidth=1.2, label="perfect calibration")
for m in TUNED:
    sub = reliability.loc[DISPLAY_NAMES[m]]
    sub = sub[sub["n"] >= MIN_GROUP]
    ax.plot(sub["mean_predicted"], sub["observed_cancel_rate"], marker=MODEL_MARKERS[m], color=MODEL_COLORS[m], label=f"{DISPLAY_NAMES[m]} ({fmt_params(selected[m])})")
ax.set(title="Reliability of predicted probabilities (validation)", xlabel="Mean predicted probability of 'canceled' in the bin",
       ylabel="Observed share of canceled bookings", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
save_fig(fig, "q2_reliability")
plt.show()

wrong = pd.DataFrame({DISPLAY_NAMES[m]: (val_pred[m] != y_val) for m in TUNED})
error_overlap = (
    wrong.groupby(list(wrong.columns)).size().rename("validation bookings").reset_index()
    .assign(**{"models wrong": lambda d: d[list(wrong.columns)].sum(axis=1)})
    .sort_values(["models wrong", "validation bookings"], ascending=[True, False])
)
error_overlap["share_of_validation"] = error_overlap["validation bookings"] / len(y_val)
save_table(error_overlap, "q2_error_overlap", index=False)
display(reliability.loc[DISPLAY_NAMES[best_non_tree]])
error_overlap

# %% [markdown]
# ## Selected configurations for Questions 4 and 5
#
# `tables/q2_final_configs.json` stores, for each model, the keyword arguments of
# `src.models.build_model`, the CV mean and std on the training partition and the
# validation scores. `best_non_tree` is the non-dummy model with the highest CV Macro-F1.

# %%
final_configs = {
    "selection_metric": SELECTION_METRIC,
    "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) on the training partition",
    "split_scheme": SCHEME,
    "models": {
        m: {
            "params": selected[m],
            "cv_mean": {metric: cv_results[m]["mean"][f"test_{metric}"] for metric in METRICS},
            "cv_std": {metric: cv_results[m]["std"][f"test_{metric}"] for metric in METRICS},
            "val": validation_metrics.loc[DISPLAY_NAMES[m]].to_dict(),
        }
        for m in MODELS
    },
    "best_non_tree": best_non_tree,
}
save_json(final_configs, "q2_final_configs")
print("best non-tree model:", best_non_tree, selected[best_non_tree])

# %%
written = sorted(p.relative_to(ROOT).as_posix() for folder in (TABLES, FIGURES) for p in folder.glob("q2_*"))
print(f"{len(written)} files written")
print("\n".join(written))
print(f"\nnotebook run time: {time.perf_counter() - T_START:.0f} s")

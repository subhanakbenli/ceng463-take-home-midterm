# %% [markdown]
# # Question 4 – Decision Trees, Bagging, and Boosting
#
# **Task:** the classification task of Questions 1–2 (hotel booking cancellation), on the
# fixed train / validation partitions created in notebook 01. The test partition is not read.
#
# **Models:** Decision Tree, Random Forest, AdaBoost, Gradient Boosting, plus the strongest
# non-tree classifier of Question 2 as a reference.
#
# **Protocol (the same as Question 2):** every hyperparameter is selected by 5-fold
# stratified cross-validation on the training partition, using Macro-F1. The validation
# partition is used for the model comparison, for the training-versus-validation
# parameter studies and for permutation importance.
#
# Every table is saved to `tables/q4_*` and every figure to `figures/q4_*`.

# %%
import sys

sys.path.insert(0, "..")

import itertools
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.tree import plot_tree

from src.config import SCHEME, SEED, load_json, save_fig, save_json, save_table, set_seed
from src.data import CATEGORICAL, FEATURES, NUMERIC, load_partitions, split_xy
from src.evaluation import (
    CLASS_NAMES,
    N_SPLITS,
    SCORING,
    SELECTION_METRIC,
    classification_metrics,
    confusion_table,
    cv_summary,
    evaluate_fitted,
    make_cv,
    time_model,
)
from src.models import DISPLAY_NAMES, build_model
from src.models_trees import TREE_MODELS, build_tree_estimator
from src.plotting import AQUA, BLUE, GRID, MODEL_COLORS, MODEL_MARKERS, ORANGE, TEXT, TEXT_MUTED, apply_style
from src.preprocessing import make_preprocessor

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
apply_style()
pd.set_option("display.max_columns", 60, "display.width", 220, "display.float_format", "{:.4f}".format)
NOTEBOOK_START = time.perf_counter()
METRICS = list(SCORING)  # accuracy, f1_macro, roc_auc, pr_auc
print("seed:", SEED, "| split scheme:", SCHEME, "| selection metric:", SELECTION_METRIC)

# %% [markdown]
# ## Data and shared helpers
#
# `load_partitions()` returns the training and validation partitions only.
#
# Two encodings of the same data are used below:
#
# * **Pipelines** (`build_model`) for every reported score: preprocessing is fitted on the
#   rows the model is fitted on.
# * **Pre-encoded arrays** for the studies that inspect individual trees or boosting
#   stages. `FOLDS` holds, for each of the five CV folds, the training-fold and held-out-fold
#   matrices produced by a preprocessor fitted on that training fold only. `XTR` / `XVA` are
#   the training and validation partitions encoded by a preprocessor fitted on the training
#   partition only. Fitting an estimator on these arrays is the same computation the
#   Pipeline performs.

# %%
parts = load_partitions()
train, val = parts["train"], parts["val"]
X_train, y_train = split_xy(train)
X_val, y_val = split_xy(val)

partition_sizes = pd.DataFrame(
    {
        "rows": {"train": len(train), "validation": len(val)},
        "canceled_rate": {"train": y_train.mean(), "validation": y_val.mean()},
    }
)
partition_sizes


# %%
def encode_folds(X: pd.DataFrame, y: pd.Series) -> list[tuple]:
    """Per CV fold: (X_fit, y_fit, X_held_out, y_held_out), encoded by a fold-fitted preprocessor."""
    folds = []
    for fit_idx, held_idx in make_cv().split(X, y):
        pre = make_preprocessor(scale=False).fit(X.iloc[fit_idx])
        folds.append(
            (
                pre.transform(X.iloc[fit_idx]).astype(np.float32),  # trees cast to float32 anyway
                y.iloc[fit_idx].to_numpy(),
                pre.transform(X.iloc[held_idx]).astype(np.float32),
                y.iloc[held_idx].to_numpy(),
            )
        )
    return folds


FOLDS = encode_folds(X_train, y_train)

PRE_FULL = make_preprocessor(scale=False).fit(X_train)
ENCODED_NAMES = list(PRE_FULL.get_feature_names_out())
XTR = PRE_FULL.transform(X_train).astype(np.float32)
XVA = PRE_FULL.transform(X_val).astype(np.float32)
YTR, YVA = y_train.to_numpy(), y_val.to_numpy()
print("encoded columns:", XTR.shape[1], "| folds:", [(f[0].shape[0], f[2].shape[0]) for f in FOLDS])


# %%
# Default decision, the same as a fitted model's predict(): the class with the larger
# probability, so canceled when P(canceled) > 0.5 and an exact tie goes to class 0.
THRESHOLD = 0.5


def default_decision(p_canceled: np.ndarray) -> np.ndarray:
    return (p_canceled > THRESHOLD).astype(int)



def f1m(y_true: np.ndarray, p_canceled: np.ndarray) -> float:
    """Macro-F1 of the default decision (canceled when P(canceled) > 0.5; zero_division = 0)."""
    pred, truth = default_decision(p_canceled).astype(bool), y_true.astype(bool)
    tp, tn = np.sum(pred & truth), np.sum(~pred & ~truth)
    fp, fn = np.sum(pred & ~truth), np.sum(~pred & truth)
    f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    return float((f1_pos + f1_neg) / 2)


_p = np.random.default_rng(SEED).random(len(YVA))
assert np.isclose(f1m(YVA, _p), f1_score(YVA, default_decision(_p), average="macro"))


def staged_positive_proba(name: str, est, X: np.ndarray):
    """Yield (n_estimators, P(canceled)) after each added tree of a fitted ensemble."""
    if name == "rf":  # a forest's probability is the mean of its trees' probabilities
        total = np.zeros(X.shape[0])
        for n, tree in enumerate(est.estimators_, start=1):
            total += tree.predict_proba(X)[:, 1]
            yield n, total / n
    else:
        for n, proba in enumerate(est.staged_predict_proba(X), start=1):
            yield n, proba[:, 1]


def as_label(value):
    """Table label of a hyperparameter value (None is written as "none")."""
    return "none" if value is None else value


def summarise_cv(long: pd.DataFrame, configs: list[dict], by: list[str]) -> pd.DataFrame:
    """Mean and std (ddof=1) of every metric across folds, one row per group in ``by``."""
    stats = long.groupby(by)[METRICS].agg(["mean", "std"])
    stats.columns = [f"cv_{metric}_{stat}" for metric, stat in stats.columns]
    labels = pd.DataFrame([{k: as_label(v) for k, v in params.items()} for params in configs], dtype=object)
    labels.index.name = "config_id"
    return labels.join(stats.reset_index().set_index("config_id")).reset_index()


def _staged_cv_job(name, config_id, params, n_max, checkpoints, fold_id, fold):
    """Fit one configuration with n_max trees on one training fold; score partial ensembles."""
    X_fit, y_fit, X_held, y_held = fold
    est = build_tree_estimator(name, n_estimators=n_max, **params).fit(X_fit, y_fit)
    rows, last = [], None
    for n, p in staged_positive_proba(name, est, X_held):
        last = p
        if n in checkpoints:
            scores = classification_metrics(y_held, default_decision(p), p)
            rows.append({"config_id": config_id, "fold": fold_id, "n_estimators": n, **{m: scores[m] for m in METRICS}})
    done = {r["n_estimators"] for r in rows}
    for n in checkpoints:  # boosting stopped early: the ensemble no longer changes
        if n not in done:
            scores = classification_metrics(y_held, default_decision(last), last)
            rows.append({"config_id": config_id, "fold": fold_id, "n_estimators": n, **{m: scores[m] for m in METRICS}})
    return rows


def staged_cv(name: str, grid: dict, n_max: int, checkpoints: list[int]):
    """5-fold CV over ``grid`` x ``checkpoints``.

    Each configuration is fitted once per fold with ``n_max`` trees; the scores for every
    smaller ``n_estimators`` in ``checkpoints`` come from the partial ensemble.
    Returns (configs, summary) with the mean and std (ddof=1) across folds.
    """
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    chunks = Parallel(n_jobs=-1)(
        delayed(_staged_cv_job)(name, config_id, params, n_max, checkpoints, fold_id, fold)
        for config_id, params in enumerate(configs)
        for fold_id, fold in enumerate(FOLDS)
    )
    long = pd.DataFrame([row for chunk in chunks for row in chunk])
    return configs, summarise_cv(long, configs, ["config_id", "n_estimators"])


def _tree_cv_job(config_id, params, folds):
    """Fit one single-tree configuration on every training fold; score the held-out folds."""
    rows = []
    for fold_id, (X_fit, y_fit, X_held, y_held) in enumerate(folds):
        est = build_tree_estimator("tree", **params).fit(X_fit, y_fit)
        p = est.predict_proba(X_held)[:, 1]
        scores = classification_metrics(y_held, default_decision(p), p)
        rows.append({"config_id": config_id, "fold": fold_id, **{m: scores[m] for m in METRICS}})
    return rows


def tree_cv(grid: dict):
    """5-fold CV over ``grid`` for the single decision tree (same folds as ``staged_cv``)."""
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    chunks = Parallel(n_jobs=-1)(
        delayed(_tree_cv_job)(config_id, params, FOLDS) for config_id, params in enumerate(configs)
    )
    long = pd.DataFrame([row for chunk in chunks for row in chunk])
    return configs, summarise_cv(long, configs, ["config_id"])


def best_of(configs: list[dict], summary: pd.DataFrame) -> tuple[dict, pd.Series]:
    """Configuration with the highest mean CV Macro-F1 (first one on ties)."""
    row = summary.loc[summary[f"cv_{SELECTION_METRIC}_mean"].idxmax()]
    return configs[int(row["config_id"])] | {"n_estimators": int(row["n_estimators"])}, row


def show_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def plain_log_x(ax, ticks: list[int]) -> None:
    """Log-scaled x axis with ordinary numbers as tick labels."""
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()


# %% [markdown]
# ## 4a. Search spaces
#
# Only the hyperparameters named in the exam are searched; every other setting is the
# scikit-learn default and is listed in the `fixed settings` rows of
# `tables/q4_search_spaces`.
#
# * Decision Tree (4b): `criterion` (Gini vs entropy), `max_depth`, `min_samples_leaf`, and
#   `ccp_alpha` (cost-complexity pruning) as the further complexity control.
# * Random Forest (4c): number of trees, `max_depth`, `max_features`.
# * AdaBoost and Gradient Boosting (4d): number of estimators and learning rate.
#
# For the three ensembles, `n_estimators` is searched through partial ensembles: each
# configuration is fitted once per fold with the largest value.

# %%
TREE_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 7, 10, 15, 20, None],
    "min_samples_leaf": [1, 5, 20, 50],
    "ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3, 2e-3],
}
RF_GRID = {
    "max_depth": [5, 10, 20, 30, None],
    "max_features": ["log2", "sqrt", 0.3, 0.5],
}
RF_CHECKPOINTS = [25, 50, 100, 200, 300, 400, 500]
ADA_GRID = {"learning_rate": [0.1, 0.3, 1.0, 1.5, 2.0]}
GB_GRID = {"learning_rate": [0.03, 0.1, 0.3, 0.6]}
BOOST_CHECKPOINTS = [25, 50, 100, 200, 300, 400, 600, 800, 1000, 1500]

FIXED_SETTINGS = {
    "tree": "class_weight=None (default)",
    "rf": "min_samples_leaf=1, class_weight=None, bootstrap=True (defaults)",
    "adaboost": "base learner: depth-1 decision stump, algorithm SAMME (defaults)",
    "gb": "max_depth=3, subsample=1.0, loss=log_loss (defaults)",
}
BASE_NOTE = {"adaboost": "depth-1 stumps", "gb": "trees of depth 3"}

search_spaces = pd.DataFrame(
    [
        {"model": DISPLAY_NAMES[name], "hyperparameter": key, "values": ", ".join(map(str, values))}
        for name, grid in [
            ("tree", TREE_GRID),
            ("rf", RF_GRID | {"n_estimators": RF_CHECKPOINTS}),
            ("adaboost", ADA_GRID | {"n_estimators": BOOST_CHECKPOINTS}),
            ("gb", GB_GRID | {"n_estimators": BOOST_CHECKPOINTS}),
        ]
        for key, values in (grid | {"fixed settings": [FIXED_SETTINGS[name]]}).items()
    ]
).set_index(["model", "hyperparameter"])
save_table(search_spaces, "q4_search_spaces")
search_spaces

# %% [markdown]
# ## 4b. Single decision tree
#
# ### Grid search (criterion, max_depth, min_samples_leaf, ccp_alpha)
#
# Every configuration is fitted on each training fold and scored on the held-out fold
# (pre-encoded folds, see above). scikit-learn's `"entropy"` and `"log_loss"` criteria are
# the same split rule, so one of them is searched. The full result grid is saved to
# `tables/q4_tree_search_results`.

# %%
tree_configs, tree_results = tree_cv(TREE_GRID)
tree_best_row = tree_results.loc[tree_results[f"cv_{SELECTION_METRIC}_mean"].idxmax()]
tree_params = tree_configs[int(tree_best_row["config_id"])]
save_table(tree_results, "q4_tree_search_results", index=False)
print("configurations:", len(tree_results))
print("selected:", show_params(tree_params))
tree_results.sort_values(f"cv_{SELECTION_METRIC}_mean", ascending=False).head(10)

# %% [markdown]
# ### Gini impurity versus entropy
#
# Controlled comparison from the grid above: every combination of the other four
# hyperparameters was run with both criteria on the same folds.
#
# * `best_*`: the best configuration found for each criterion.
# * `grid_*`: all paired settings (same other hyperparameters, criterion swapped).
# * `selected_*`: the selected configuration refitted with each criterion (other
#   hyperparameters fixed at the selected values): CV scores, validation scores, tree size,
#   median training time of five fits.

# %%
other_keys = [k for k in TREE_GRID if k != "criterion"]
paired = tree_results.assign(setting=tree_results[other_keys].astype(str).agg(" | ".join, axis=1)).pivot(
    index="setting", columns="criterion", values=f"cv_{SELECTION_METRIC}_mean"
)
paired_difference = paired["gini"] - paired["entropy"]

criterion_rows = {}
for criterion in TREE_GRID["criterion"]:
    other = "entropy" if criterion == "gini" else "gini"
    subset = tree_results[tree_results["criterion"] == criterion]
    best = subset.loc[subset[f"cv_{SELECTION_METRIC}_mean"].idxmax()]
    fixed = {k: v for k, v in tree_params.items() if k != "criterion"}
    model = build_model("tree", criterion=criterion, **fixed)
    cv = cv_summary(model, X_train, y_train)
    fitted = clone(model).fit(X_train, y_train)
    val_scores = evaluate_fitted(fitted, X_val, y_val)
    criterion_rows[criterion] = {
        "best_cv_f1_macro_mean": best[f"cv_{SELECTION_METRIC}_mean"],
        "best_cv_f1_macro_std": best[f"cv_{SELECTION_METRIC}_std"],
        "best_other_settings": ", ".join(f"{k}={best[k]}" for k in other_keys),
        "grid_mean_cv_f1_macro": subset[f"cv_{SELECTION_METRIC}_mean"].mean(),
        "grid_settings_won": int((paired[criterion] > paired[other]).sum()),
        "grid_settings_tied": int((paired[criterion] == paired[other]).sum()),
        "grid_settings_total": len(paired),
        "grid_max_gain_over_other": float((paired[criterion] - paired[other]).max()),
        "selected_cv_f1_macro_mean": cv["mean"]["test_f1_macro"],
        "selected_cv_f1_macro_std": cv["std"]["test_f1_macro"],
        "selected_cv_accuracy_mean": cv["mean"]["test_accuracy"],
        "selected_cv_roc_auc_mean": cv["mean"]["test_roc_auc"],
        "selected_val_f1_macro": val_scores["f1_macro"],
        "selected_val_accuracy": val_scores["accuracy"],
        "selected_val_roc_auc": val_scores["roc_auc"],
        "selected_leaves": fitted.named_steps["clf"].get_n_leaves(),
        "selected_depth": fitted.named_steps["clf"].get_depth(),
        "selected_train_time_s": time_model(model, X_train, y_train, X_val, repeats=5)["train_time_s"],
    }
gini_vs_entropy = pd.DataFrame(criterion_rows)
save_table(gini_vs_entropy, "q4_gini_vs_entropy")
print(
    f"paired difference gini - entropy over {len(paired)} settings: "
    f"mean {paired_difference.mean():+.4f}, min {paired_difference.min():+.4f}, max {paired_difference.max():+.4f}"
)
gini_vs_entropy

# %% [markdown]
# ### Complexity curve: maximum depth
#
# Trees with the selected criterion but no other complexity control
# (`min_samples_leaf=1`, `ccp_alpha=0`), for increasing `max_depth`. For each depth: Macro-F1
# on the training partition (tree fitted on it), 5-fold CV mean ± std, and Macro-F1 on the
# validation partition.

# %%
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]
free_tree = {"criterion": tree_params["criterion"]}

depth_rows = []
for depth in DEPTHS:
    model = build_model("tree", max_depth=depth, **free_tree)
    cv = cv_summary(model, X_train, y_train, return_train_score=True)
    fitted = clone(model).fit(X_train, y_train)
    clf = fitted.named_steps["clf"]
    depth_rows.append(
        {
            "max_depth": depth,
            "reached_depth": clf.get_depth(),
            "leaves": clf.get_n_leaves(),
            "train_f1_macro": f1_score(y_train, fitted.predict(X_train), average="macro"),
            "cv_train_folds_f1_macro": cv["mean"]["train_f1_macro"],
            "cv_f1_macro_mean": cv["mean"]["test_f1_macro"],
            "cv_f1_macro_std": cv["std"]["test_f1_macro"],
            "val_f1_macro": f1_score(y_val, fitted.predict(X_val), average="macro"),
        }
    )
depth_curve = pd.DataFrame(depth_rows).set_index("max_depth")
save_table(depth_curve, "q4_tree_depth_curve")
depth_curve

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(depth_curve.index, depth_curve["train_f1_macro"], color=BLUE, marker="o", markersize=5, label="Training partition")
ax.plot(depth_curve.index, depth_curve["cv_f1_macro_mean"], color=AQUA, marker="s", markersize=5, label="5-fold CV (mean ± std)")
ax.fill_between(
    depth_curve.index,
    depth_curve["cv_f1_macro_mean"] - depth_curve["cv_f1_macro_std"],
    depth_curve["cv_f1_macro_mean"] + depth_curve["cv_f1_macro_std"],
    color=AQUA,
    alpha=0.2,
    linewidth=0,
)
ax.plot(depth_curve.index, depth_curve["val_f1_macro"], color=ORANGE, marker="D", markersize=5, label="Validation partition")
ax.set_xlabel("max_depth (min_samples_leaf = 1, ccp_alpha = 0)")
ax.set_ylabel("Macro-F1")
ax.set_title("Decision tree: training vs validation score by depth")
ax.legend(loc="lower right")
save_fig(fig, "q4_tree_depth_curve")
plt.show()

# %% [markdown]
# ### A small tree and its decision paths
#
# A depth-3 tree with the selected criterion, fitted on the training partition; the
# proportions shown in each node are plain row proportions. It is used for visualisation
# only. `tables/q4_tree_decision_paths` lists every
# root-to-leaf path as a rule, with the number of training rows that reach the leaf, their
# cancellation rate, and the same two numbers for the validation rows that follow the rule.

# %%
small_tree = build_model("tree", criterion=tree_params["criterion"], max_depth=3).fit(X_train, y_train)
small_clf = small_tree.named_steps["clf"]
small_names = list(small_tree.named_steps["pre"].get_feature_names_out())

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(
    small_clf,
    feature_names=small_names,
    class_names=["stay", "cancel"],
    label="root",
    proportion=True,
    impurity=False,
    rounded=True,
    precision=2,
    fontsize=11,
    ax=ax,
)
ax.set_title(
    f"Depth-3 decision tree ({tree_params['criterion']}): share of training rows, "
    "[P(stay), P(cancel)], majority class; left = condition true",
    fontsize=11,
)
ax.grid(False)
save_fig(fig, "q4_small_tree")
plt.show()


# %%
def readable_condition(feature: str, threshold: float, goes_left: bool) -> str:
    """Turn 'onehot_column <= 0.5' into 'column != level' and keep numeric thresholds."""
    for column in sorted(CATEGORICAL, key=len, reverse=True):
        if feature.startswith(column + "_"):
            level = feature[len(column) + 1 :]
            level = "other (rare or unseen)" if level == "infrequent_sklearn" else level
            return f"{column} {'!=' if goes_left else '='} {level}"
    return f"{feature} {'<=' if goes_left else '>'} {threshold:g}"


def leaf_rules(clf, feature_names: list[str]) -> dict[int, list[str]]:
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


leaf_of_train = small_clf.apply(small_tree.named_steps["pre"].transform(X_train))
leaf_of_val = small_clf.apply(small_tree.named_steps["pre"].transform(X_val))
path_rows = []
for leaf, conditions in leaf_rules(small_clf, small_names).items():
    in_train, in_val = leaf_of_train == leaf, leaf_of_val == leaf
    path_rows.append(
        {
            "leaf": leaf,
            "rule": " AND ".join(conditions),
            "train_rows": int(in_train.sum()),
            "train_share": in_train.mean(),
            "train_cancel_rate": YTR[in_train].mean(),
            "predicted": CLASS_NAMES[int(default_decision(np.array([YTR[in_train].mean()]))[0])],
            "val_rows": int(in_val.sum()),
            "val_cancel_rate": YVA[in_val].mean() if in_val.any() else np.nan,
        }
    )
decision_paths = pd.DataFrame(path_rows).sort_values("train_rows", ascending=False).set_index("leaf")
save_table(decision_paths, "q4_tree_decision_paths")
with pd.option_context("display.max_colwidth", None):
    display(decision_paths)

# %% [markdown]
# Size and validation scores of the depth-3 tree next to the tree selected by the grid search.

# %%
tuned_tree = build_model("tree", **tree_params).fit(X_train, y_train)
small_vs_tuned = pd.DataFrame(
    {
        label: {
            "leaves": model.named_steps["clf"].get_n_leaves(),
            "depth": model.named_steps["clf"].get_depth(),
            **{f"val_{k}": v for k, v in evaluate_fitted(model, X_val, y_val).items() if k in METRICS},
        }
        for label, model in [("depth-3 tree (visualised)", small_tree), ("selected tree", tuned_tree)]
    }
).T
save_table(small_vs_tuned, "q4_small_tree_vs_selected")
small_vs_tuned

# %% [markdown]
# ## 4c. Random Forest
#
# ### Cross-validated search
#
# Grid over `max_depth` and `max_features`; each
# configuration is fitted once per fold with the largest `n_estimators`, and smaller forests
# are scored from the first trees. `max_features` counts columns after one-hot encoding.

# %%
rf_configs, rf_cv = staged_cv("rf", RF_GRID, max(RF_CHECKPOINTS), RF_CHECKPOINTS)
rf_params, rf_best_row = best_of(rf_configs, rf_cv)
save_table(rf_cv, "q4_rf_search_results", index=False)
print("configurations x n_estimators:", len(rf_cv))
print("selected:", show_params(rf_params))
rf_cv.sort_values(f"cv_{SELECTION_METRIC}_mean", ascending=False).head(10)


# %% [markdown]
# ### Parameter studies: number of trees, maximum depth, max_features
#
# One parameter is varied at a time around the selected configuration; the forest is fitted
# on the training partition. For each forest:
#
# * `train_f1_macro`: Macro-F1 on the training partition (rows the trees were grown on);
# * `oob_f1_macro`: Macro-F1 on the training partition where each row is predicted only by
#   the trees whose bootstrap sample did not contain it (out-of-bag);
# * `val_f1_macro`: Macro-F1 on the validation partition;
# * `mean_single_tree_val_f1_macro`, `std_single_tree_val_f1_macro`: average and standard
#   deviation of the validation Macro-F1 of the individual trees;
# * `mean_pairwise_tree_correlation`: average Pearson correlation between the validation
#   probabilities of two different trees;
# * `mean_tree_variance`: variance of the trees' probabilities for a validation row,
#   averaged over rows.

# %%
def forest_report(forest, checkpoints: list[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """Scores of the partial forests at ``checkpoints`` and diversity statistics of the full one."""
    n_trees = len(forest.estimators_)
    checkpoints = [n_trees] if checkpoints is None else checkpoints
    sum_train, sum_val = np.zeros(len(YTR)), np.zeros(len(YVA))
    sum_oob, count_oob = np.zeros(len(YTR)), np.zeros(len(YTR))
    tree_val, rows = [], []
    for n, (tree, in_bag) in enumerate(zip(forest.estimators_, forest.estimators_samples_), start=1):
        p_train, p_val = tree.predict_proba(XTR)[:, 1], tree.predict_proba(XVA)[:, 1]
        sum_train += p_train
        sum_val += p_val
        out_of_bag = np.ones(len(YTR), dtype=bool)
        out_of_bag[in_bag] = False
        sum_oob[out_of_bag] += p_train[out_of_bag]
        count_oob[out_of_bag] += 1
        tree_val.append(p_val)
        if n in checkpoints:
            seen = count_oob > 0
            rows.append(
                {
                    "n_estimators": n,
                    "train_f1_macro": f1m(YTR, sum_train / n),
                    "oob_f1_macro": f1m(YTR[seen], sum_oob[seen] / count_oob[seen]),
                    "oob_rows_share": seen.mean(),
                    "val_f1_macro": f1m(YVA, sum_val / n),
                }
            )
    tree_val = np.stack(tree_val)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(tree_val)
    single_tree_scores = np.array([f1m(YVA, p) for p in tree_val])
    diversity = {
        "mean_single_tree_val_f1_macro": float(single_tree_scores.mean()),
        "std_single_tree_val_f1_macro": float(single_tree_scores.std(ddof=1)),
        "mean_pairwise_tree_correlation": float(np.nanmean(corr[np.triu_indices_from(corr, k=1)])),
        "mean_tree_variance": float(tree_val.var(axis=0).mean()),
        "mean_tree_depth": float(np.mean([t.get_depth() for t in forest.estimators_])),
        "mean_tree_leaves": float(np.mean([t.get_n_leaves() for t in forest.estimators_])),
    }
    return pd.DataFrame(rows), diversity


def fit_forest(**override):
    return build_tree_estimator("rf", **(rf_params | override), n_jobs=-1).fit(XTR, YTR)


RF_CURVE_TREES = max(RF_CHECKPOINTS)
RF_CURVE_POINTS = [1, 2, 3, 5, 10, 15, 25, 50, 75, 100, 150, 200, 300, 400, 500]  # plotted points
rf_big = fit_forest(n_estimators=RF_CURVE_TREES)
rf_trees_curve, _ = forest_report(rf_big, list(range(1, RF_CURVE_TREES + 1)))  # every forest size
rf_trees_curve = rf_trees_curve.set_index("n_estimators")
save_table(rf_trees_curve, "q4_rf_n_estimators_curve")
rf_trees_curve

# %%
RF_DEPTHS = [2, 4, 6, 8, 10, 15, 20, 30, None]
rows = []
for depth in RF_DEPTHS:
    scores, diversity = forest_report(fit_forest(max_depth=depth))
    rows.append({"max_depth": str(as_label(depth)), **scores.iloc[-1].drop("oob_rows_share").to_dict(), **diversity})
rf_depth_study = pd.DataFrame(rows).set_index("max_depth").drop(columns="n_estimators")
save_table(rf_depth_study, "q4_rf_max_depth_study")
rf_depth_study

# %%
n_encoded = XTR.shape[1]
RF_MAX_FEATURES = sorted({1, 2, 4, int(np.log2(n_encoded)), int(np.sqrt(n_encoded)), 25, 50, 100, n_encoded})
RF_MAX_FEATURES = [m for m in RF_MAX_FEATURES if m <= n_encoded]
rows = []
for max_features in RF_MAX_FEATURES:
    scores, diversity = forest_report(fit_forest(max_features=max_features))
    rows.append(
        {
            "max_features": max_features,
            "share_of_columns": max_features / n_encoded,
            **scores.iloc[-1].drop("oob_rows_share").to_dict(),
            **diversity,
        }
    )
rf_features_study = pd.DataFrame(rows).set_index("max_features").drop(columns="n_estimators")
save_table(rf_features_study, "q4_rf_max_features_study")
print(
    f"encoded columns: {n_encoded} | log2 -> {int(np.log2(n_encoded))}, sqrt -> {int(np.sqrt(n_encoded))}, "
    f"{n_encoded} = all columns (bagged trees without feature sampling)"
)
rf_features_study

# %%
SCORE_STYLE = {
    "train_f1_macro": ("Training partition", BLUE, "o"),
    "oob_f1_macro": ("Out-of-bag (training rows)", AQUA, "s"),
    "val_f1_macro": ("Validation partition", ORANGE, "D"),
}
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
LOG_TICKS = [t for t in (1, 10, 100) if t <= n_encoded / 2] + [n_encoded]  # skip a tick that would touch the last one
panels = [
    (rf_trees_curve.loc[[n for n in RF_CURVE_POINTS if n <= RF_CURVE_TREES]], "Number of trees (log scale)", [1, 10, 100, RF_CURVE_TREES], "Number of trees"),
    (rf_depth_study, "max_depth", None, "Maximum depth"),
    (rf_features_study, "max_features (encoded columns, log scale)", LOG_TICKS, "Features tried per split"),
]
for ax, (frame, xlabel, log_ticks, title) in zip(axes, panels):
    ax.set_title(title)
    x = frame.index if log_ticks else np.arange(len(frame))
    for column, (series_label, color, marker) in SCORE_STYLE.items():
        ax.plot(x, frame[column], color=color, marker=marker, markersize=5, label=series_label)
    if log_ticks:
        plain_log_x(ax, log_ticks)
    else:
        ax.set_xticks(x, frame.index)
    ax.set_xlabel(xlabel)
axes[0].set_ylabel("Macro-F1")
fig.suptitle("Random Forest: one parameter varied at a time (others at the selected values)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.09))
fig.tight_layout()
save_fig(fig, "q4_rf_parameter_study")
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
x = rf_features_study.index
axes[0].plot(x, rf_features_study["mean_pairwise_tree_correlation"], color=BLUE, marker="o")
axes[0].set_ylabel("Mean pairwise correlation")
axes[0].set_title("Correlation between trees")
axes[1].plot(x, rf_features_study["mean_tree_variance"], color=BLUE, marker="o")
axes[1].set_ylabel("Mean variance across trees")
axes[1].set_title("Spread of tree predictions")
axes[2].plot(x, rf_features_study["mean_single_tree_val_f1_macro"], color=AQUA, marker="s", label="Average single tree")
axes[2].plot(x, rf_features_study["val_f1_macro"], color=ORANGE, marker="D", label="Whole forest")
axes[2].set_ylabel("Validation Macro-F1")
axes[2].set_title("Single tree vs forest")
axes[2].legend(loc="lower right")
for ax in axes:
    plain_log_x(ax, LOG_TICKS)
    ax.set_xlabel("max_features (encoded columns, log scale)")
fig.tight_layout()
save_fig(fig, "q4_rf_tree_correlation")
plt.show()

# %% [markdown]
# ## 4d. AdaBoost and Gradient Boosting
#
# ### Cross-validated search over number of estimators and learning rate
#
# Each configuration is fitted once per fold with the largest `n_estimators`; the scores of
# smaller ensembles come from the staged predictions of the same fit.

# %%
ada_configs, ada_cv = staged_cv("adaboost", ADA_GRID, max(BOOST_CHECKPOINTS), BOOST_CHECKPOINTS)
ada_params, ada_best_row = best_of(ada_configs, ada_cv)
save_table(ada_cv, "q4_adaboost_search_results", index=False)
print("AdaBoost selected:", show_params(ada_params))
ada_cv.sort_values(f"cv_{SELECTION_METRIC}_mean", ascending=False).head(8)

# %%
gb_configs, gb_cv = staged_cv("gb", GB_GRID, max(BOOST_CHECKPOINTS), BOOST_CHECKPOINTS)
gb_params, gb_best_row = best_of(gb_configs, gb_cv)
save_table(gb_cv, "q4_gb_search_results", index=False)
print("Gradient Boosting selected:", show_params(gb_params))
gb_cv.sort_values(f"cv_{SELECTION_METRIC}_mean", ascending=False).head(8)


# %% [markdown]
# CV Macro-F1 for every `learning_rate` × `n_estimators` combination.

# %%
def lr_by_trees(summary: pd.DataFrame) -> pd.DataFrame:
    """CV Macro-F1 grid: learning rate x n_estimators."""
    return summary.pivot(index="learning_rate", columns="n_estimators", values=f"cv_{SELECTION_METRIC}_mean")


boost_grids = {"adaboost": lr_by_trees(ada_cv), "gb": lr_by_trees(gb_cv)}
boosting_cv_grid = pd.concat({DISPLAY_NAMES[name]: grid for name, grid in boost_grids.items()}, names=["model"])
save_table(boosting_cv_grid, "q4_boosting_cv_grid")

BLUE_RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#cde2fb", "#2a78d6", "#0d366b"])
all_cells = np.concatenate([grid.to_numpy(dtype=float).ravel() for grid in boost_grids.values()])
vmin, vmax = float(np.quantile(all_cells, 0.05)), float(all_cells.max())  # low outliers share the lightest colour
# One panel per row at the printed width of the report (6.3 in = 16 cm): cell values print at 8 pt.
with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9}):
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 5.4), constrained_layout=True)
    for ax, (name, grid) in zip(axes, boost_grids.items()):
        image = ax.imshow(grid.to_numpy(dtype=float), cmap=BLUE_RAMP, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(grid.shape[1]), grid.columns)
        ax.set_yticks(range(grid.shape[0]), grid.index)
        for i, j in itertools.product(range(grid.shape[0]), range(grid.shape[1])):
            value = grid.iloc[i, j]
            dark_cell = (value - vmin) / (vmax - vmin) > 0.4
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8, color="white" if dark_cell else TEXT)
        ax.set_title(f"{DISPLAY_NAMES[name]} ({BASE_NOTE[name]})")
        ax.set_xlabel("Number of estimators")
        ax.set_ylabel("Learning rate")
        ax.grid(False)
    fig.colorbar(image, ax=axes, label="5-fold CV Macro-F1", shrink=0.9, extend="min", pad=0.02)
    save_fig(fig, "q4_boosting_cv_heatmap")
    plt.show()
boosting_cv_grid


# %% [markdown]
# ### Training and validation score against ensemble size
#
# Each ensemble is fitted once on the training partition with the largest number of trees
# and scored after every added tree, on the training and on the validation partition.
# `tables/q4_boosting_staged_curves` holds one curve per learning rate at the selected depth
# and class weight of each boosting method.

# %%
def boosting_curve(name: str, params: dict, n_max: int) -> pd.DataFrame:
    est = build_tree_estimator(name, **(params | {"n_estimators": n_max})).fit(XTR, YTR)
    train_curve = [f1m(YTR, p) for _, p in staged_positive_proba(name, est, XTR)]
    val_curve = [f1m(YVA, p) for _, p in staged_positive_proba(name, est, XVA)]
    return pd.DataFrame(
        {"n_estimators": range(1, len(val_curve) + 1), "train_f1_macro": train_curve, "val_f1_macro": val_curve}
    )


BOOST_N_MAX = max(BOOST_CHECKPOINTS)
curve_jobs = [
    (name, learning_rate, params | {"learning_rate": learning_rate})
    for name, params, grid in [("adaboost", ada_params, ADA_GRID), ("gb", gb_params, GB_GRID)]
    for learning_rate in grid["learning_rate"]
]
curves = Parallel(n_jobs=-1)(delayed(boosting_curve)(name, params, BOOST_N_MAX) for name, _, params in curve_jobs)
boosting_staged = pd.concat(
    [curve.assign(model=name, learning_rate=lr) for (name, lr, _), curve in zip(curve_jobs, curves)]
).set_index(["model", "learning_rate", "n_estimators"])
save_table(boosting_staged, "q4_boosting_staged_curves")

BLUE_STEPS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]  # one hue, light to dark = small to large learning rate


def lr_colors(n: int) -> list[str]:
    return [BLUE_STEPS[i] for i in np.linspace(0, len(BLUE_STEPS) - 1, n).round().astype(int)]


fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
for ax, (name, grid) in zip(axes, [("adaboost", ADA_GRID), ("gb", GB_GRID)]):
    LR_COLORS = lr_colors(len(grid["learning_rate"]))
    for learning_rate, color in zip(grid["learning_rate"], LR_COLORS):
        curve = boosting_staged.loc[(name, learning_rate)]
        ax.plot(curve.index, curve["val_f1_macro"], color=color, linewidth=1.8)
        ax.plot(curve.index, curve["train_f1_macro"], color=color, linewidth=1.2, linestyle="--")
    ax.set_title(f"{DISPLAY_NAMES[name]} ({BASE_NOTE[name]})")
    ax.set_xlabel("Number of estimators")
    handles = [Line2D([], [], color=c, label=f"learning rate {lr}") for lr, c in zip(grid["learning_rate"], LR_COLORS)]
    handles += [
        Line2D([], [], color=TEXT_MUTED, label="validation"),
        Line2D([], [], color=TEXT_MUTED, linestyle="--", linewidth=1.2, label="training"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)
axes[0].set_ylabel("Macro-F1")
fig.tight_layout()
save_fig(fig, "q4_boosting_learning_rate_curves")
plt.show()

# %% [markdown]
# Random Forest, AdaBoost and Gradient Boosting on one axis, each with its selected
# configuration: Macro-F1 on the training and validation partitions as trees are added.
# The marker shows the `n_estimators` selected by cross-validation.

# %%
staged_selected = {
    "rf": rf_trees_curve.rename_axis("n_estimators")[["train_f1_macro", "val_f1_macro"]],
    "adaboost": boosting_staged.loc[("adaboost", ada_params["learning_rate"])],
    "gb": boosting_staged.loc[("gb", gb_params["learning_rate"])],
}
selected_n = {"rf": rf_params["n_estimators"], "adaboost": ada_params["n_estimators"], "gb": gb_params["n_estimators"]}
ensemble_staged = pd.concat(
    {DISPLAY_NAMES[name]: curve for name, curve in staged_selected.items()}, names=["model"]
)
save_table(ensemble_staged, "q4_ensemble_staged_curves")

MARK_AT = [1, 3, 10, 30, 100, 300, 1000]
fig, ax = plt.subplots(figsize=(8, 5))
for name, curve in staged_selected.items():
    color, marker = MODEL_COLORS[name], MODEL_MARKERS[name]
    marks = [curve.index.get_loc(n) for n in MARK_AT if n in curve.index]
    ax.plot(curve.index, curve["val_f1_macro"], color=color, linewidth=2.2, marker=marker, markersize=8, markevery=marks)
    ax.plot(curve.index, curve["train_f1_macro"], color=color, linestyle="--", linewidth=1.4)
    n = selected_n[name]
    if n in curve.index:
        ax.plot(n, curve.loc[n, "val_f1_macro"], marker=marker, markersize=14, color=color, markeredgecolor=TEXT, markeredgewidth=1.5)
handles = [
    Line2D([], [], color=MODEL_COLORS[name], marker=MODEL_MARKERS[name], markersize=8, label=DISPLAY_NAMES[name])
    for name in staged_selected
]
handles += [
    Line2D([], [], color=TEXT_MUTED, label="validation"),
    Line2D([], [], color=TEXT_MUTED, linestyle="--", linewidth=1.4, label="training"),
    Line2D([], [], color=TEXT_MUTED, marker="o", markersize=11, markeredgecolor=TEXT, linestyle="", label="selected by CV"),
]
ax.tick_params(labelsize=11)
plain_log_x(ax, [1, 10, 100, BOOST_N_MAX])
ax.tick_params(labelsize=11)
ax.set_xlabel("Number of trees (log scale)", fontsize=12)
ax.set_ylabel("Macro-F1", fontsize=12)
ax.set_title("Bagging vs boosting: score as trees are added", fontsize=12)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3, fontsize=11)
save_fig(fig, "q4_ensemble_staged_curves")
plt.show()

# %% [markdown]
# ### Staged curves: peak versus selected ensemble size
#
# `tables/q4_staged_peak`: for each ensemble with its selected configuration, the number of
# trees at which the validation Macro-F1 of the staged curve above is highest, that value,
# the value at the `n_estimators` selected by CV, and the training Macro-F1 at both points.
# The validation peak is descriptive only; it is not used to choose anything.

# %%
peak_rows = {}
for name, curve in staged_selected.items():
    peak_n = int(curve["val_f1_macro"].idxmax())
    n = selected_n[name]
    peak_rows[DISPLAY_NAMES[name]] = {
        "curve_max_trees": int(curve.index.max()),
        "peak_n_estimators": peak_n,
        "peak_val_f1_macro": curve.loc[peak_n, "val_f1_macro"],
        "train_f1_macro_at_peak": curve.loc[peak_n, "train_f1_macro"],
        "selected_n_estimators": n,
        "val_f1_macro_at_selected": curve.loc[n, "val_f1_macro"],
        "train_f1_macro_at_selected": curve.loc[n, "train_f1_macro"],
    }
staged_peak = pd.DataFrame(peak_rows).T
staged_peak = staged_peak.astype({"curve_max_trees": int, "peak_n_estimators": int, "selected_n_estimators": int})
staged_peak.index.name = "model"
save_table(staged_peak, "q4_staged_peak")

staged_peak

# %% [markdown]
# ### Position of the selected values inside the search grids
#
# For every searched hyperparameter: the selected value and where it lies in its grid.
# Numeric grids are listed in increasing order (`log2` < `sqrt` < 0.3 < 0.5 encoded columns
# for `max_features`). Position labels:
#
# * `interior`: neither end of a numeric range;
# * `first` / `last`: an end of a numeric range that could be extended;
# * `lowest possible`: the smallest value the parameter accepts (`min_samples_leaf=1`,
#   `ccp_alpha=0`), so the range cannot be extended below it;
# * `unbounded`: `max_depth=None` (no depth limit);
# * `categorical`: `criterion`, which has no order.
#
# For the three ensembles the second table gives the CV Macro-F1 at the selected
# `n_estimators` and at the previous value of the grid (all other hyperparameters as
# selected), next to the fold-to-fold std.

# %%
SEARCHED = {
    "tree": (TREE_GRID, tree_params),
    "rf": (RF_GRID | {"n_estimators": RF_CHECKPOINTS}, rf_params),
    "adaboost": (ADA_GRID | {"n_estimators": BOOST_CHECKPOINTS}, ada_params),
    "gb": (GB_GRID | {"n_estimators": BOOST_CHECKPOINTS}, gb_params),
}
CATEGORICAL_PARAMS = {"criterion"}
LOWEST_POSSIBLE = {"min_samples_leaf": 1, "ccp_alpha": 0.0}


def grid_position(key, value, values) -> str:
    if key in CATEGORICAL_PARAMS:
        return "categorical"
    if value is None:
        return "unbounded"
    if key in LOWEST_POSSIBLE and value == LOWEST_POSSIBLE[key]:
        return "lowest possible"
    numeric_values = [v for v in values if v is not None]
    position = numeric_values.index(value)
    if position == 0:
        return "first"
    return "last" if position == len(numeric_values) - 1 else "interior"


edge_rows = []
for name, (grid, params) in SEARCHED.items():
    for key, values in grid.items():
        edge_rows.append(
            {
                "model": DISPLAY_NAMES[name],
                "hyperparameter": key,
                "selected": str(as_label(params[key])),
                "grid": ", ".join(str(as_label(v)) for v in values),
                "position_in_grid": grid_position(key, params[key], values),
            }
        )
grid_positions = pd.DataFrame(edge_rows).set_index(["model", "hyperparameter"])
save_table(grid_positions, "q4_grid_positions")

gain_rows = {}
for name, summary, best_row in [("rf", rf_cv, rf_best_row), ("adaboost", ada_cv, ada_best_row), ("gb", gb_cv, gb_best_row)]:
    same_config = summary[summary["config_id"] == best_row["config_id"]].set_index("n_estimators").sort_index()
    selected = int(best_row["n_estimators"])
    smaller = [n for n in same_config.index if n < selected]
    previous = max(smaller) if smaller else selected
    gain_rows[DISPLAY_NAMES[name]] = {
        "previous_n_estimators": previous,
        "selected_n_estimators": selected,
        "cv_f1_macro_previous": same_config.loc[previous, f"cv_{SELECTION_METRIC}_mean"],
        "cv_f1_macro_selected": same_config.loc[selected, f"cv_{SELECTION_METRIC}_mean"],
        "gain": same_config.loc[selected, f"cv_{SELECTION_METRIC}_mean"] - same_config.loc[previous, f"cv_{SELECTION_METRIC}_mean"],
        "cv_f1_macro_std_selected": same_config.loc[selected, f"cv_{SELECTION_METRIC}_std"],
    }
n_estimators_gain = pd.DataFrame(gain_rows).T.astype({"previous_n_estimators": int, "selected_n_estimators": int})
n_estimators_gain.index.name = "model"
save_table(n_estimators_gain, "q4_n_estimators_gain")
display(grid_positions)
n_estimators_gain

# %% [markdown]
# ## 4a. Finalized models and comparison
#
# The reference is the strongest non-tree classifier of Question 2, read from
# `tables/q2_final_configs.json` and rebuilt with `build_model`. Each model is scored with
# the same 5-fold CV on the training partition (mean ± std across folds) and, after fitting
# on the whole training partition, on the validation partition.

# %%
q2_configs = load_json("q2_final_configs")
reference_name = q2_configs["best_non_tree"]
reference_params = q2_configs["models"][reference_name]["params"]

FINAL_PARAMS = {
    reference_name: reference_params,
    "tree": tree_params,
    "rf": rf_params,
    "adaboost": ada_params,
    "gb": gb_params,
}
MODEL_ORDER = list(FINAL_PARAMS)
LABELS = {name: DISPLAY_NAMES[name] + (" (Q2 reference)" if name == reference_name else "") for name in MODEL_ORDER}

selected_hyperparameters = pd.DataFrame(
    {"selected hyperparameters": {LABELS[name]: show_params(params) for name, params in FINAL_PARAMS.items()}}
)
selected_hyperparameters.index.name = "model"
save_table(selected_hyperparameters, "q4_selected_hyperparameters")
with pd.option_context("display.max_colwidth", None):
    display(selected_hyperparameters)

# %%
cv_results, fitted_models, val_results = {}, {}, {}
for name, params in FINAL_PARAMS.items():
    model = build_model(name, **params)
    cv_results[name] = cv_summary(model, X_train, y_train)
    fitted_models[name] = clone(model).fit(X_train, y_train)
    val_results[name] = evaluate_fitted(fitted_models[name], X_val, y_val)

model_comparison = pd.DataFrame(
    {
        LABELS[name]: {
            **{f"cv_{m}_mean": cv_results[name]["mean"][f"test_{m}"] for m in METRICS},
            **{f"cv_{m}_std": cv_results[name]["std"][f"test_{m}"] for m in METRICS},
            **{f"val_{m}": val_results[name][m] for m in METRICS},
        }
        for name in MODEL_ORDER
    }
).T
model_comparison = model_comparison[
    [c for m in METRICS for c in (f"cv_{m}_mean", f"cv_{m}_std")] + [f"val_{m}" for m in METRICS]
]
model_comparison.index.name = "model"
save_table(model_comparison, "q4_model_comparison")
model_comparison

# %%
per_class = pd.DataFrame(
    {
        (LABELS[name], CLASS_NAMES[label]): {
            "precision": val_results[name][f"precision_{label}"],
            "recall": val_results[name][f"recall_{label}"],
            "f1": val_results[name][f"f1_{label}"],
        }
        for name in MODEL_ORDER
        for label in (0, 1)
    }
).T
per_class.index.names = ["model", "class"]
save_table(per_class, "q4_per_class_metrics")

confusion = pd.concat(
    {LABELS[name]: confusion_table(y_val, fitted_models[name].predict(X_val)) for name in MODEL_ORDER},
    names=["model"],
)
save_table(confusion, "q4_confusion_matrices")
display(per_class)
confusion

# %% [markdown]
# Consistency check: the CV Macro-F1 of the selected configuration as computed by the
# searches above (pre-encoded folds; partial ensembles for the three ensembles) next to the
# CV Macro-F1 of the finalized Pipeline (`cross_validate` with the same splitter). Both use
# the default decision of `predict` (canceled when P(canceled) > 0.5). For the tree and the
# forest the last two columns count the held-out rows with P(canceled) exactly 0.5 and give
# the CV score had those ties been assigned to the canceled class instead.

# %%
search_scores = {
    "tree": tree_best_row[f"cv_{SELECTION_METRIC}_mean"],
    "rf": rf_best_row[f"cv_{SELECTION_METRIC}_mean"],
    "adaboost": ada_best_row[f"cv_{SELECTION_METRIC}_mean"],
    "gb": gb_best_row[f"cv_{SELECTION_METRIC}_mean"],
}
cv_consistency = pd.DataFrame(
    {
        "search_cv_f1_macro": search_scores,
        "pipeline_cv_f1_macro": {name: cv_results[name]["mean"]["test_f1_macro"] for name in TREE_MODELS},
    }
)
cv_consistency["absolute_difference"] = (cv_consistency["search_cv_f1_macro"] - cv_consistency["pipeline_cv_f1_macro"]).abs()
cv_consistency.index = [DISPLAY_NAMES[name] for name in cv_consistency.index]


def tie_diagnostic(name: str, params: dict) -> dict:
    """Held-out rows with P(canceled) exactly 0.5, and CV Macro-F1 if ties went to class 1.

    Only the single tree and the forest are checked: their probabilities are leaf
    proportions (and averages of them), so exact ties can occur.
    """
    ties, ge = 0, []
    for X_fit, y_fit, X_held, y_held in FOLDS:
        est = build_tree_estimator(name, **params, **({"n_jobs": -1} if name == "rf" else {})).fit(X_fit, y_fit)
        p = est.predict_proba(X_held)[:, 1]
        ties += int(np.sum(p == THRESHOLD))
        ge.append(f1_score(y_held, p >= THRESHOLD, average="macro"))
    return {
        "held_out_rows_with_p_exactly_0.5": ties,
        "cv_f1_macro_if_ties_to_canceled": float(np.mean(ge)),
    }


ties = pd.DataFrame({DISPLAY_NAMES[name]: tie_diagnostic(name, FINAL_PARAMS[name]) for name in ("tree", "rf")}).T
cv_consistency = cv_consistency.join(ties)
save_table(cv_consistency, "q4_cv_consistency_check", float_format="%.6f")
cv_consistency

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.6))
positions = np.arange(len(MODEL_ORDER))[::-1]
for y, name in zip(positions, MODEL_ORDER):
    color, marker = MODEL_COLORS[name], MODEL_MARKERS[name]
    ax.errorbar(
        cv_results[name]["mean"]["test_f1_macro"],
        y + 0.12,
        xerr=cv_results[name]["std"]["test_f1_macro"],
        fmt=marker,
        markersize=8,
        color=color,
        capsize=3,
    )
    ax.plot(
        val_results[name]["f1_macro"], y - 0.12, marker=marker, markersize=8, color=color,
        markerfacecolor="white", markeredgewidth=1.8, linestyle="",
    )
ax.set_yticks(positions, [LABELS[name] for name in MODEL_ORDER])
ax.set_ylim(-0.6, len(MODEL_ORDER) - 0.4)
ax.set_xlabel("Macro-F1")
ax.set_title("Finalized models: cross-validation and validation Macro-F1")
ax.legend(
    handles=[
        Line2D([], [], color=TEXT_MUTED, marker="o", linestyle="", label="filled: 5-fold CV mean ± std (training partition)"),
        Line2D([], [], color=TEXT_MUTED, marker="o", markerfacecolor="white", markeredgewidth=1.8, linestyle="", label="hollow: validation partition"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.2),
    ncols=2,
)
save_fig(fig, "q4_model_comparison")
plt.show()

# %% [markdown]
# ## 4e. Cost and feature importance
#
# ### Training and inference time
#
# Wall-clock time of each finalized Pipeline (preprocessing included): fitting on the
# training partition and predicting the validation partition, median of three runs.
# `src.evaluation.time_model` sets `n_jobs=1` on every estimator and limits the numerical
# libraries (BLAS, OpenMP) to one thread, so every number is a single-core time.

# %%
TIMING_REPEATS = 3
timing = {}
for name, params in FINAL_PARAMS.items():
    timing[name] = time_model(build_model(name, **params), X_train, y_train, X_val, repeats=TIMING_REPEATS)
timing_table = pd.DataFrame({LABELS[name]: values for name, values in timing.items()}).T
timing_table.insert(0, "model_key", list(timing))
timing_table["estimator_n_jobs"] = 1
timing_table["library_threads"] = 1
timing_table["cpu"] = (
    __import__("subprocess").run("grep -m1 'model name' /proc/cpuinfo", shell=True, capture_output=True, text=True).stdout.split(":")[-1].strip()
    or __import__("platform").processor()
)
timing_table["repeats"] = TIMING_REPEATS
timing_table.index.name = "model"
save_table(timing_table, "q4_timing")
timing_table


# %% [markdown]
# ### Built-in importance and permutation importance
#
# * **Impurity importance** (built in): computed by each tree model from the training
#   partition. The importances of the one-hot columns of a categorical feature are summed, so
#   both measures refer to the original input features.
# * **Permutation importance**: drop in validation Macro-F1 when one original input column
#   of the validation partition is shuffled before preprocessing (10 repeats), computed for
#   every finalized model including the reference.

# %%
def original_feature(encoded_name: str, numeric: list[str], categorical: list[str]) -> str:
    if encoded_name in numeric:
        return encoded_name
    for column in sorted(categorical, key=len, reverse=True):
        if encoded_name.startswith(column + "_"):
            return column
    raise ValueError(encoded_name)


def impurity_by_feature(model: Pipeline, numeric=NUMERIC, categorical=CATEGORICAL) -> pd.Series:
    """Built-in importance summed over the encoded columns of each original feature."""
    names = model.named_steps["pre"].get_feature_names_out()
    importances = model.named_steps["clf"].feature_importances_
    owners = [original_feature(name, numeric, categorical) for name in names]
    return pd.Series(importances, index=owners).groupby(level=0).sum()


def permutation_by_feature(model: Pipeline, X: pd.DataFrame, y: pd.Series, n_repeats: int = 10) -> pd.DataFrame:
    result = permutation_importance(
        model, X, y, scoring=SELECTION_METRIC, n_repeats=n_repeats, random_state=SEED, n_jobs=-1
    )
    return pd.DataFrame({"mean": result.importances_mean, "std": result.importances_std}, index=X.columns)


permutation_val = {name: permutation_by_feature(fitted_models[name], X_val, y_val) for name in MODEL_ORDER}
impurity_train = {name: impurity_by_feature(fitted_models[name]) for name in TREE_MODELS}

importance_columns = {}
for name in MODEL_ORDER:
    if name in impurity_train:
        importance_columns[(LABELS[name], "impurity_train")] = impurity_train[name]
    importance_columns[(LABELS[name], "permutation_val_mean")] = permutation_val[name]["mean"]
    importance_columns[(LABELS[name], "permutation_val_std")] = permutation_val[name]["std"]
feature_importance = pd.DataFrame(importance_columns).loc[X_val.columns]
feature_importance.index.name = "feature"
save_table(feature_importance, "q4_feature_importance")
feature_importance

# %%
rank_rows = {}
for name in TREE_MODELS:
    impurity, permutation = impurity_train[name], permutation_val[name]["mean"]
    rho, p_value = spearmanr(impurity.loc[X_val.columns], permutation.loc[X_val.columns])
    top_impurity = list(impurity.sort_values(ascending=False).index[:5])
    top_permutation = list(permutation.sort_values(ascending=False).index[:5])
    rank_rows[DISPLAY_NAMES[name]] = {
        "spearman_rho": rho,
        "p_value": p_value,
        "top5_overlap": len(set(top_impurity) & set(top_permutation)),
        "top5_impurity": ", ".join(top_impurity),
        "top5_permutation": ", ".join(top_permutation),
    }
importance_agreement = pd.DataFrame(rank_rows).T
importance_agreement.index.name = "model"
save_table(importance_agreement, "q4_importance_rank_agreement")
with pd.option_context("display.max_colwidth", None):
    display(importance_agreement)

# %%
# Drawn at the printed width of the report (6.3 in = 16 cm), so fonts print at their nominal size.
TOP_FEATURES = 10
common_order = (
    pd.concat([permutation_val[name]["mean"] for name in TREE_MODELS], axis=1).mean(axis=1).sort_values().index[-TOP_FEATURES:]
)
y_pos = np.arange(len(common_order))
with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9}):
    fig, axes = plt.subplots(len(TREE_MODELS), 2, figsize=(6.3, 2.05 * len(TREE_MODELS) + 0.5), sharey=True)
    for row, name in enumerate(TREE_MODELS):
        color = MODEL_COLORS[name]
        axes[row, 0].barh(y_pos, impurity_train[name].loc[common_order], color=color, height=0.7)
        axes[row, 1].barh(
            y_pos,
            permutation_val[name]["mean"].loc[common_order],
            xerr=permutation_val[name]["std"].loc[common_order],
            color=color,
            height=0.7,
            error_kw={"ecolor": TEXT_MUTED, "elinewidth": 1},
        )
        axes[row, 0].set_title(DISPLAY_NAMES[name])   # left: impurity, right: permutation (x-labels below)
        for ax in axes[row]:
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axes[0, 0].set_yticks(y_pos, common_order)
    axes[-1, 0].set_xlabel("Impurity importance\n(training, sums to 1)")
    axes[-1, 1].set_xlabel("Permutation importance\n(drop in validation Macro-F1)")
    fig.tight_layout(h_pad=0.8)
    save_fig(fig, "q4_feature_importance")
    plt.show()
print(f"top {TOP_FEATURES} features by mean permutation importance over the tree models; all features in tables/q4_feature_importance")

# %% [markdown]
# ### Summary table (Macro-F1, Accuracy, training time, inference time, feature importance)

# %%
summary = pd.DataFrame(
    {
        LABELS[name]: {
            "cv_f1_macro_mean": cv_results[name]["mean"]["test_f1_macro"],
            "cv_f1_macro_std": cv_results[name]["std"]["test_f1_macro"],
            "val_f1_macro": val_results[name]["f1_macro"],
            "val_accuracy": val_results[name]["accuracy"],
            "train_time_s": timing[name]["train_time_s"],
            "inference_ms_per_1000_rows": timing[name]["inference_ms_per_1000_rows"],
            "top3_permutation_val": ", ".join(permutation_val[name]["mean"].sort_values(ascending=False).index[:3]),
            "top3_impurity_train": (
                ", ".join(impurity_train[name].sort_values(ascending=False).index[:3])
                if name in impurity_train
                else "not available"
            ),
        }
        for name in MODEL_ORDER
    }
).T
summary.index.name = "model"
save_table(summary, "q4_summary")
with pd.option_context("display.max_colwidth", None):
    display(summary)

# %% [markdown]
# ### When feature importance misleads: measured cases
#
# **Case 1 – random features.** Two columns that carry no information are added to the
# training and validation partitions (side experiment only): `noise_numeric` (standard
# normal draws) and `noise_category` (100 random levels). Three models are refitted with
# them: a fully grown tree, the selected tree and the selected forest. For each noise
# column the table reports its impurity importance and rank among all features, the
# number of real features ranked below it, and its permutation importance on the training
# partition and on the validation partition.

# %%
rng = np.random.default_rng(SEED)


def with_noise(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    out["noise_numeric"] = rng.normal(size=len(X))
    out["noise_category"] = pd.Series(rng.integers(0, 100, size=len(X)), index=X.index).map("L{:02d}".format).astype(object)
    return out


NOISE_NUMERIC, NOISE_CATEGORICAL = NUMERIC + ["noise_numeric"], CATEGORICAL + ["noise_category"]
X_train_noise, X_val_noise = with_noise(X_train), with_noise(X_val)


def side_pipeline(estimator, numeric: list[str], categorical: list[str]) -> Pipeline:
    return Pipeline([("pre", make_preprocessor(scale=False, numeric=numeric, categorical=categorical)), ("clf", estimator)])


noise_models = {
    "Decision Tree (fully grown)": build_tree_estimator("tree", criterion=tree_params["criterion"]),
    "Decision Tree (selected)": build_tree_estimator("tree", **tree_params),
    "Random Forest (selected)": build_tree_estimator("rf", **rf_params),
}
noise_rows = {}
for label, estimator in noise_models.items():
    model = side_pipeline(estimator, NOISE_NUMERIC, NOISE_CATEGORICAL).fit(X_train_noise, y_train)
    impurity = impurity_by_feature(model, NOISE_NUMERIC, NOISE_CATEGORICAL)
    ranks = impurity.rank(ascending=False)
    perm_train = permutation_by_feature(model, X_train_noise, y_train)
    perm_val = permutation_by_feature(model, X_val_noise, y_val)
    for feature in ("noise_numeric", "noise_category"):
        noise_rows[(label, feature)] = {
            "impurity_train": impurity[feature],
            "impurity_rank": int(ranks[feature]),
            "n_features": len(impurity),
            "real_features_ranked_below": int((impurity.drop(["noise_numeric", "noise_category"]) < impurity[feature]).sum()),
            "permutation_train_mean": perm_train.loc[feature, "mean"],
            "permutation_val_mean": perm_val.loc[feature, "mean"],
            "permutation_val_std": perm_val.loc[feature, "std"],
        }
noise_importance = pd.DataFrame(noise_rows).T
noise_importance.index.names = ["model", "feature"]
noise_importance[["impurity_rank", "n_features"]] = noise_importance[["impurity_rank", "n_features"]].astype(int)
noise_importance["real_features_ranked_below"] = noise_importance["real_features_ranked_below"].astype(int)
save_table(noise_importance, "q4_importance_noise_features")
noise_importance

# %% [markdown]
# **Case 2 – a duplicated feature.** The feature with the highest permutation importance in
# the selected forest is copied into a second column (`<feature>_copy`), and the forest and
# Gradient Boosting are refitted with their selected hyperparameters. The table reports,
# before and after duplication, the impurity importance and the validation permutation
# importance of the feature, of its copy, and of both columns shuffled together with the
# same permutation.

# %%
top_feature = permutation_val["rf"]["mean"].idxmax()
copy_name = f"{top_feature}_copy"
dup_numeric = NUMERIC + [copy_name] if top_feature in NUMERIC else NUMERIC
dup_categorical = CATEGORICAL + [copy_name] if top_feature in CATEGORICAL else CATEGORICAL
X_train_dup, X_val_dup = X_train.assign(**{copy_name: X_train[top_feature]}), X_val.assign(**{copy_name: X_val[top_feature]})


def joint_permutation(model: Pipeline, X: pd.DataFrame, y: pd.Series, columns: list[str], n_repeats: int = 10):
    """Drop in Macro-F1 when ``columns`` are shuffled together (same row permutation)."""
    generator = np.random.default_rng(SEED)
    baseline = f1_score(y, model.predict(X), average="macro")
    drops = []
    for _ in range(n_repeats):
        shuffled = X.copy()
        shuffled[columns] = X[columns].to_numpy()[generator.permutation(len(X))]
        drops.append(baseline - f1_score(y, model.predict(shuffled), average="macro"))
    return float(np.mean(drops)), float(np.std(drops))


duplicate_rows = {}
for name, params in [("rf", rf_params), ("gb", gb_params)]:
    label = DISPLAY_NAMES[name]
    duplicate_rows[(label, "original data", top_feature)] = {
        "impurity_train": impurity_train[name][top_feature],
        "permutation_val_mean": permutation_val[name].loc[top_feature, "mean"],
        "permutation_val_std": permutation_val[name].loc[top_feature, "std"],
        "val_f1_macro": val_results[name]["f1_macro"],
    }
    model = side_pipeline(build_tree_estimator(name, **params), dup_numeric, dup_categorical).fit(X_train_dup, y_train)
    impurity = impurity_by_feature(model, dup_numeric, dup_categorical)
    permutation = permutation_by_feature(model, X_val_dup, y_val)
    val_score = f1_score(y_val, model.predict(X_val_dup), average="macro")
    for feature in (top_feature, copy_name):
        duplicate_rows[(label, "with duplicate", feature)] = {
            "impurity_train": impurity[feature],
            "permutation_val_mean": permutation.loc[feature, "mean"],
            "permutation_val_std": permutation.loc[feature, "std"],
            "val_f1_macro": val_score,
        }
    joint_mean, joint_std = joint_permutation(model, X_val_dup, y_val, [top_feature, copy_name])
    duplicate_rows[(label, "with duplicate", "both shuffled together")] = {
        "impurity_train": impurity[top_feature] + impurity[copy_name],
        "permutation_val_mean": joint_mean,
        "permutation_val_std": joint_std,
        "val_f1_macro": val_score,
    }
duplicate_importance = pd.DataFrame(duplicate_rows).T
duplicate_importance.index.names = ["model", "data", "column"]
save_table(duplicate_importance, "q4_importance_duplicate_feature")
print("duplicated feature:", top_feature)
duplicate_importance

# %% [markdown]
# ## Saved configurations
#
# `tables/q4_final_configs.json` stores the selected hyperparameters with their CV and
# validation scores; Question 5 rebuilds the models from it with `build_model`.

# %%
final_configs = {
    "selection_metric": SELECTION_METRIC,
    "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) on the training partition",
    "split_scheme": SCHEME,
    "models": {
        name: {
            "params": FINAL_PARAMS[name],
            "cv_mean": {m: cv_results[name]["mean"][f"test_{m}"] for m in METRICS},
            "cv_std": {m: cv_results[name]["std"][f"test_{m}"] for m in METRICS},
            "val": val_results[name],
        }
        for name in TREE_MODELS
    },
    "reference_non_tree": reference_name,
}
save_json(final_configs, "q4_final_configs")

from src.config import FIGURES, ROOT, TABLES

written = sorted(p for folder in (TABLES, FIGURES) for p in folder.glob("q4_*"))
print(f"{len(written)} files written")
for path in written:
    print(" ", path.relative_to(ROOT))
print(f"notebook run time: {(time.perf_counter() - NOTEBOOK_START) / 60:.1f} min")

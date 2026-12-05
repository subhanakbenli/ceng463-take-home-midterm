# %% [markdown]
# # Question 3 – Numerical Regression, Regularization, and Generalization
#
# **Dataset:** Communities and Crime (M. Redmond, UCI Machine Learning Repository, dataset 183).
# **Task:** regression, `ViolentCrimesPerPop` (violent crimes per capita).
#
# Every numeric column, including the target, is published already normalised to the range
# 0.00–1.00 by the donor. All errors in this notebook (MAE, RMSE, residuals) are therefore in
# units of the **normalised 0–1 violent-crime rate**, not in crimes per 100,000 inhabitants.
#
# The notebook creates a fixed train / validation / test split, audits the data, fits the
# required models inside leakage-safe pipelines and saves every table to `tables/q3_*.csv|tex`
# and every figure to `figures/q3_*.pdf|png`. No model is fitted or scored on the test
# partition here: the notebook ends by freezing the selected configurations in
# `tables/q3_final_configs.json`, and the separate notebook `03b_regression_test_check.ipynb`
# scores them on the test partition.

# %%
import sys

sys.path.insert(0, "..")

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate, learning_curve

from src.config import SEED, save_fig, save_json, save_table, set_seed
from src.data_reg import (
    CRIME_SPLIT_PATH,
    NON_PREDICTIVE,
    N_STRATA,
    SPLIT_FRACTIONS,
    TARGET,
    feature_names,
    load_crime,
    load_crime_partitions,
    make_crime_partitions,
    read_names_file,
    save_crime_partitions,
    split_xy,
)
from src.models_reg import (
    N_SPLITS,
    REG_DISPLAY_NAMES,
    REG_SCORING,
    SELECTION_SCORER,
    SPARSE_THRESHOLD,
    build_reg,
    linear_coefficients,
    make_reg_cv,
    regression_metrics,
)
from src.plotting import AQUA, BLUE, GRID, ORANGE, SURFACE, TEXT, TEXT_MUTED, apply_style

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
apply_style()
pd.set_option("display.max_columns", 50, "display.width", 200, "display.float_format", "{:.4f}".format)
T0 = time.perf_counter()
print("seed:", SEED)

# %% [markdown]
# ## 3a. Dataset, audit, partitions and preprocessing
#
# ### Dataset description and column roles
#
# Column names are parsed from the `@attribute` lines of `communities.names`; `?` is read as
# missing. The five columns that the dataset description declares non-predictive are excluded
# from the features. The cell also checks that no other crime-count column is present.

# %%
crime = load_crime()
features = feature_names(crime)
names_text = read_names_file()

crime_keywords = ("murd", "rape", "robb", "assault", "burgl", "larc", "autotheft", "arson", "crime", "viol")
crime_like = [c for c in crime.columns if any(k in c.lower() for k in crime_keywords)]
assert crime_like == [TARGET], crime_like
assert "(122 predictive, 5 non-predictive, 1 goal)" in names_text

dataset_summary = pd.Series(
    {
        "rows (communities)": len(crime),
        "columns in file": crime.shape[1],
        "non-predictive columns (excluded)": ", ".join(NON_PREDICTIVE),
        "predictive features": len(features),
        "target": TARGET,
        "columns with a crime-related name": ", ".join(crime_like),
        "numeric features": int(crime[features].dtypes.map(pd.api.types.is_numeric_dtype).sum()),
        "features with missing values": int(crime[features].isna().any().sum()),
        "exact duplicate rows": int(crime.duplicated().sum()),
        "duplicate rows on features + target": int(crime[features + [TARGET]].duplicated().sum()),
        "states": int(crime["state"].nunique()),
        "smallest value in features/target": float(crime[features + [TARGET]].min().min()),
        "largest value in features/target": float(crime[features + [TARGET]].max().max()),
    },
    name="value",
).to_frame()
save_table(dataset_summary, "q3_dataset_summary")
dataset_summary

# %% [markdown]
# ### Fixed partitions
#
# 60 / 20 / 20 split with seed 42, made before any fitted transformation and saved to
# `data/processed/crime_split.csv`. The split is stratified on quantile bins of the target;
# the table compares it with a plain random split made with the same seed. Row counts are given
# for all three partitions; target statistics only for the training and validation partitions.
# The test partition's target values enter only the split itself (the quantile bins used for
# stratification are computed over all rows) and the dataset-level checks in the table above
# (value range of all columns, duplicate rows); no other statistic or model uses them.
# `mean_minus_development` is the partition mean minus the mean of the training and validation
# rows of the same sampling scheme.

# %%
PARTITIONS = ["train", "val", "test"]
part = make_crime_partitions(crime[TARGET])
save_crime_partitions(part)
part_random = make_crime_partitions(crime[TARGET], stratify=False)


DEVELOPMENT = ["train", "val"]


def partition_stats(assignment: pd.Series) -> pd.DataFrame:
    rows = assignment.value_counts().reindex(PARTITIONS).rename("rows")
    dev = assignment.isin(DEVELOPMENT)
    y_dev = crime.loc[dev, TARGET]
    stats = y_dev.groupby(assignment[dev]).agg(
        mean="mean", median="median", std="std", share_above_0_5=lambda s: (s > 0.5).mean()
    )
    stats["mean_minus_development"] = stats["mean"] - y_dev.mean()
    return pd.concat([rows, stats.reindex(PARTITIONS)], axis=1)


split_summary = pd.concat(
    {f"stratified on {N_STRATA} target quantile bins": partition_stats(part), "plain random": partition_stats(part_random)},
    names=["sampling", "partition"],
)
save_table(split_summary, "q3_split_summary")
print("fractions:", SPLIT_FRACTIONS, "| saved:", CRIME_SPLIT_PATH.name)
split_summary

# %% [markdown]
# From here on only the training and validation partitions are loaded.
#
# The communities come from a limited number of US states. The table reports how the split
# distributes states over the partitions (identifiers only, no target values).

# %%
parts = load_crime_partitions()
train, val = parts["train"], parts["val"]
X_train, y_train = split_xy(train)
X_val, y_val = split_xy(val)

train_states = set(train["state"])
rows_per_state = crime["state"].value_counts()
state_overlap = pd.Series(
    {
        "states in the data": crime["state"].nunique(),
        "states in training partition": len(train_states),
        "states in validation partition": val["state"].nunique(),
        "validation states also in training": int(val["state"].drop_duplicates().isin(train_states).sum()),
        "validation rows whose state is in training": int(val["state"].isin(train_states).sum()),
        "validation rows": len(val),
        "median rows per state": float(rows_per_state.median()),
        "rows in the largest state": int(rows_per_state.max()),
        "states with fewer than 10 rows": int((rows_per_state < 10).sum()),
    },
    name="value",
).to_frame()
save_table(state_overlap, "q3_state_overlap", float_format="%.1f")
state_overlap

# %% [markdown]
# ### Per-feature audit
#
# Missing counts are given for all rows; every other statistic, including the correlation
# with the target, is computed on the training partition only. A feature is marked *dropped
# (sparse)* when more than half of its training values are missing (the rule implemented by
# `DropSparseColumns` inside the pipeline).

# %%
audit = pd.DataFrame(
    {
        "missing_all_rows": crime[features].isna().sum(),
        "missing_pct_train": 100 * X_train.isna().mean(),
        "mean_train": X_train.mean(),
        "std_train": X_train.std(),
        "min_train": X_train.min(),
        "max_train": X_train.max(),
        "share_at_0_train": (X_train == 0).mean(),
        "share_at_1_train": (X_train == 1).mean(),
        "skew_train": X_train.skew(),
        "corr_with_target_train": X_train.corrwith(y_train),
    }
)
audit["decision"] = np.where(audit["missing_pct_train"] > 100 * SPARSE_THRESHOLD, "dropped (sparse)", "kept")
audit.index.name = "feature"
save_table(audit, "q3_audit_table", float_format="%.3f")

sparse_cols = audit.index[audit["decision"] == "dropped (sparse)"].tolist()
kept = audit.index[audit["decision"] == "kept"].tolist()
print(f"{len(features)} features: {len(kept)} kept, {len(sparse_cols)} dropped as sparse")
audit.sort_values("corr_with_target_train", key=abs, ascending=False).head(12)

# %%
missing_summary = audit.loc[audit["missing_all_rows"] > 0, ["missing_all_rows", "missing_pct_train", "decision"]].copy()
missing_summary.insert(1, "missing_pct_all_rows", 100 * missing_summary["missing_all_rows"] / len(crime))
save_table(missing_summary, "q3_missing_summary", float_format="%.2f")
missing_summary

# %% [markdown]
# The sparse columns are missing for the same communities (checked below). The table compares
# communities with and without these values on the training partition.

# %%
sparse_missing = X_train[sparse_cols].isna()
assert (sparse_missing.all(axis=1) == sparse_missing.any(axis=1)).all()
group = np.where(sparse_missing.all(axis=1), "sparse columns missing", "sparse columns observed")
missing_mechanism = train.groupby(group).agg(
    rows=(TARGET, "size"),
    population_mean=("population", "mean"),
    population_median=("population", "median"),
    target_mean=(TARGET, "mean"),
    target_median=(TARGET, "median"),
)
save_table(missing_mechanism, "q3_missing_mechanism")
missing_mechanism

# %% [markdown]
# ### Target distribution (training partition)

# %%
target_summary = y_train.describe().to_frame("value")
target_summary.loc["skewness"] = y_train.skew()
target_summary.loc["rows at 0.00"] = (y_train == 0).sum()
target_summary.loc["rows at 1.00"] = (y_train == 1).sum()
target_summary.loc["distinct values"] = y_train.nunique()
q1, q3 = y_train.quantile([0.25, 0.75])
upper_fence = q3 + 1.5 * (q3 - q1)
target_summary.loc["upper IQR fence (Q3 + 1.5 IQR)"] = upper_fence
target_summary.loc["rows above the upper fence"] = (y_train > upper_fence).sum()
save_table(target_summary, "q3_target_summary")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.hist(y_train, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor=SURFACE, linewidth=1.5)
ax.axvline(y_train.mean(), color=ORANGE, linewidth=2, label=f"mean {y_train.mean():.3f}")
ax.axvline(y_train.median(), color=AQUA, linewidth=2, linestyle="--", label=f"median {y_train.median():.3f}")
ax.set_xlabel("ViolentCrimesPerPop (normalised 0–1)")
ax.set_ylabel("Communities")
ax.set_title("Target distribution (training partition)")
ax.grid(axis="x", visible=False)
ax.legend()
save_fig(fig, "q3_target_distribution")
plt.show()
target_summary

# %% [markdown]
# ### Highly correlated predictors (training partition)
#
# Pearson correlations between the kept features. A pair is listed when |r| > 0.9. The
# variance inflation factor (VIF) of a feature is the corresponding diagonal element of the
# inverse correlation matrix.

# %%
X_train_kept = X_train[kept].fillna(X_train[kept].median())
corr = X_train_kept.corr()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
upper.index.names = ["feature_a", "feature_b"]
high_pairs = upper[upper.abs() > 0.9].sort_values(key=abs, ascending=False).rename("r").reset_index()
save_table(high_pairs, "q3_high_correlation_pairs", index=False)

vif = pd.Series(np.diag(np.linalg.inv(corr.to_numpy())), index=corr.index, name="vif")
standardised = (X_train_kept - X_train_kept.mean()) / X_train_kept.std()
in_high_pair = sorted(set(high_pairs["feature_a"]) | set(high_pairs["feature_b"]))
correlation_summary = pd.Series(
    {
        "kept features": len(kept),
        "feature pairs": len(upper),
        "pairs with |r| > 0.90": int((upper.abs() > 0.90).sum()),
        "pairs with |r| > 0.95": int((upper.abs() > 0.95).sum()),
        "pairs with |r| > 0.99": int((upper.abs() > 0.99).sum()),
        "features in at least one |r| > 0.90 pair": len(in_high_pair),
        "features with VIF > 10": int((vif > 10).sum()),
        "largest VIF": float(vif.max()),
        "feature with the largest VIF": vif.idxmax(),
        "condition number of the standardised design matrix": float(np.linalg.cond(standardised.to_numpy())),
    },
    name="value",
).to_frame()
save_table(correlation_summary, "q3_correlation_summary")
save_table(vif.sort_values(ascending=False).to_frame(), "q3_vif", float_format="%.2f")
display(correlation_summary)
high_pairs.head(15)

# %%
heat_features = sorted(set(high_pairs.loc[high_pairs["r"].abs() > 0.95, "feature_a"]) | set(high_pairs.loc[high_pairs["r"].abs() > 0.95, "feature_b"]))
heat_corr = corr.loc[heat_features, heat_features]
order = leaves_list(linkage(heat_corr.to_numpy(), method="average"))
heat_corr = heat_corr.iloc[order, order]
diverging = LinearSegmentedColormap.from_list("blue_red", ["#184f95", BLUE, "#f0efec", "#e34948", "#a32a2a"])

fig, ax = plt.subplots(figsize=(8.2, 7.2))
image = ax.imshow(heat_corr, cmap=diverging, vmin=-1, vmax=1)
ax.set_xticks(range(len(heat_corr)), heat_corr.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(heat_corr)), heat_corr.index, fontsize=7)
ax.grid(False)
ax.set_title("Correlation between features that belong to a pair with |r| > 0.95\n(training partition)")
colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
colorbar.set_label("Pearson r")
colorbar.outline.set_visible(False)
save_fig(fig, "q3_correlation_heatmap")
plt.show()

# %% [markdown]
# ### Possible outliers (training partition)
#
# Because the donor clipped values more than 3 SD from the mean to 0.00 / 1.00, extreme
# communities appear as a pile-up at the ends of the range. The table lists, per kept feature,
# the share of training rows at exactly 1.00 and the share outside the 1.5 IQR fences.

# %%
q1f, q3f = X_train[kept].quantile(0.25), X_train[kept].quantile(0.75)
iqr = q3f - q1f
outside = (X_train[kept].lt(q1f - 1.5 * iqr, axis=1) | X_train[kept].gt(q3f + 1.5 * iqr, axis=1)).mean()
outliers = pd.DataFrame(
    {
        "share_outside_iqr_fences": outside,
        "share_at_1": audit.loc[kept, "share_at_1_train"],
        "share_at_0": audit.loc[kept, "share_at_0_train"],
        "skew": audit.loc[kept, "skew_train"],
    }
).sort_values("share_outside_iqr_fences", ascending=False)
outliers.index.name = "feature"
save_table(outliers, "q3_outlier_audit")

outlier_summary = pd.Series(
    {
        "kept features": len(kept),
        "median share of rows outside the IQR fences": float(outside.median()),
        "features with more than 5% of rows outside the fences": int((outside > 0.05).sum()),
        "features with more than 10% of rows outside the fences": int((outside > 0.10).sum()),
        "features with more than 1% of rows at exactly 1.00": int((outliers["share_at_1"] > 0.01).sum()),
        "features with |skew| > 2": int((outliers["skew"].abs() > 2).sum()),
        "target rows above the upper IQR fence": int((y_train > upper_fence).sum()),
        "target rows at exactly 1.00": int((y_train == 1).sum()),
    },
    name="value",
).to_frame()
save_table(outlier_summary, "q3_outlier_summary")
display(outlier_summary)
outliers.head(12)

# %% [markdown]
# ### Leakage-safe preprocessing and the missing-data decision
#
# Every model is a `Pipeline` (`src/models_reg.py`): drop sparse columns → median imputation →
# standardisation (linear models only) → estimator. All steps are fitted on the rows the
# pipeline is fitted on.
#
# Two ways of handling the sparse columns are compared with 5-fold CV on the training
# partition: dropping them, or keeping them with median imputation plus a missing indicator
# per incomplete column. The Ridge penalty is tuned in an inner CV for each strategy.
#
# **Decision rule (fixed before looking at the numbers):** use the simpler strategy (drop)
# unless imputation + indicators lowers the Ridge CV RMSE by more than two standard errors of
# the paired fold differences.

# %%
RIDGE_ALPHAS = np.logspace(-2, 4, 25)
LASSO_ALPHAS = np.logspace(-4.5, -0.5, 25)
STRATEGIES = {"drop sparse columns": "drop", "median impute + missing indicators": "impute_indicator"}


def fold_rmse(model, n_jobs=N_SPLITS) -> np.ndarray:
    res = cross_validate(model, X_train, y_train, cv=make_reg_cv(), scoring=SELECTION_SCORER, n_jobs=n_jobs)
    return -res["test_score"]


def strategy_models(missing: str) -> dict:
    return {
        "OLS": (build_reg("ols", missing=missing), N_SPLITS),
        "Ridge (alpha tuned in inner CV)": (
            GridSearchCV(build_reg("ridge", missing=missing), {"model__alpha": RIDGE_ALPHAS}, scoring=SELECTION_SCORER, cv=make_reg_cv()),
            N_SPLITS,
        ),
        "Random forest (300 trees)": (build_reg("rf", missing=missing, n_estimators=300), 1),
    }


strategy_folds = {
    (model_name, label): fold_rmse(model, n_jobs)
    for label, missing in STRATEGIES.items()
    for model_name, (model, n_jobs) in strategy_models(missing).items()
}
rows = []
for model_name in strategy_models("drop"):
    drop, keep = (strategy_folds[(model_name, label)] for label in STRATEGIES)
    diff = keep - drop
    rows.append(
        {
            "model": model_name,
            "cv_rmse_drop": drop.mean(),
            "cv_rmse_drop_std": drop.std(ddof=1),
            "cv_rmse_impute_indicator": keep.mean(),
            "cv_rmse_impute_indicator_std": keep.std(ddof=1),
            "paired_difference_mean": diff.mean(),
            "paired_difference_se": diff.std(ddof=1) / np.sqrt(len(diff)),
        }
    )
missing_strategy = pd.DataFrame(rows).set_index("model")
save_table(missing_strategy, "q3_missing_strategy")

ridge_row = missing_strategy.loc["Ridge (alpha tuned in inner CV)"]
MISSING = "impute_indicator" if ridge_row["paired_difference_mean"] < -2 * ridge_row["paired_difference_se"] else "drop"
print("missing-data strategy used in the rest of the notebook:", MISSING)
missing_strategy

# %% [markdown]
# ## 3b. Models
#
# Dummy regressor (training mean), ordinary least squares, Ridge, Lasso, a decision-tree
# regressor and a random-forest regressor. Linear models are standardised inside the pipeline;
# tree models are not scaled. Hyperparameters are chosen by 5-fold CV on the training partition
# (lowest mean RMSE).

# %%
SEARCH_SPACES = {
    "dummy": {},
    "ols": {},
    "ridge": {"model__alpha": RIDGE_ALPHAS},
    "lasso": {"model__alpha": LASSO_ALPHAS},
    "tree": {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, None], "model__min_samples_leaf": [1, 5, 10, 20, 40]},
    "rf": {"model__max_features": [0.2, 0.33, 0.5, 1.0], "model__min_samples_leaf": [1, 5, 10]},
}
FIXED_PARAMS = {"rf": {"n_estimators": 300}}


def describe_grid(values) -> str:
    values = list(values)
    if len(values) > 8:
        return f"{len(values)} values, log-spaced from {values[0]:.3g} to {values[-1]:.3g}"
    return ", ".join(str(v) for v in values)


search_spaces = pd.DataFrame(
    [
        {
            "model": REG_DISPLAY_NAMES[name],
            "scaled": name in ("ols", "ridge", "lasso"),
            "tuned hyperparameters": "; ".join(f"{k.replace('model__', '')}: {describe_grid(v)}" for k, v in grid.items()) or "none",
            "fixed": "; ".join(f"{k}={v}" for k, v in FIXED_PARAMS.get(name, {}).items()) or "defaults",
            "configurations": int(np.prod([len(v) for v in grid.values()])) if grid else 1,
        }
        for name, grid in SEARCH_SPACES.items()
    ]
).set_index("model")
save_table(search_spaces, "q3_search_spaces")
search_spaces

# %%
searches, best_params = {}, {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    for name, grid in SEARCH_SPACES.items():
        if not grid:
            best_params[name] = {}
            continue
        base = build_reg(name, missing=MISSING, **FIXED_PARAMS.get(name, {}))
        if name == "rf":
            base.set_params(model__n_jobs=1)
        search = GridSearchCV(base, grid, scoring=SELECTION_SCORER, cv=make_reg_cv(), n_jobs=-1, return_train_score=True)
        searches[name] = search.fit(X_train, y_train)
        best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}


def grid_table(name: str) -> pd.DataFrame:
    res = pd.DataFrame(searches[name].cv_results_)
    out = res[[c for c in res.columns if c.startswith("param_")]].rename(columns=lambda c: c.replace("param_model__", ""))
    out["cv_rmse_mean"] = -res["mean_test_score"]
    out["cv_rmse_std"] = res[[f"split{i}_test_score" for i in range(N_SPLITS)]].std(axis=1, ddof=1)
    out["cv_train_rmse_mean"] = -res["mean_train_score"]
    return out


for name in ("tree", "rf"):
    save_table(grid_table(name).sort_values("cv_rmse_mean"), f"q3_grid_{name}", index=False)

final_params = {name: {**FIXED_PARAMS.get(name, {}), **best_params[name]} for name in SEARCH_SPACES}
models = {name: build_reg(name, missing=MISSING, **params).fit(X_train, y_train) for name, params in final_params.items()}

selected_configs = pd.DataFrame(
    [{"model": REG_DISPLAY_NAMES[name], "selected hyperparameters": ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items()) or "none"} for name, params in final_params.items()]
).set_index("model")
save_table(selected_configs, "q3_selected_configs")
selected_configs

# %%
display(grid_table("tree").sort_values("cv_rmse_mean").head(8))
grid_table("rf").sort_values("cv_rmse_mean").head(8)

# %% [markdown]
# ## 3c. Underfitting and overfitting
#
# Model complexity is varied in three ways, each time with everything inside the pipeline:
#
# 1. depth of the decision tree;
# 2. number of features given to OLS (the k features with the highest univariate F statistic,
#    ranked on the training folds);
# 3. polynomial degree of an OLS model on the six highest-ranked features.
#
# For every setting the table records the RMSE on the CV training folds, on the CV held-out
# folds (mean and standard deviation), on the full training partition and on the validation
# partition.

# %%
def rmse(y_true, y_pred) -> float:
    return regression_metrics(y_true, y_pred)["rmse"]


def complexity_curve(make_model, values, label: str) -> pd.DataFrame:
    rows = []
    for value in values:
        model = make_model(value)
        res = cross_validate(model, X_train, y_train, cv=make_reg_cv(), scoring=SELECTION_SCORER, return_train_score=True, n_jobs=N_SPLITS)
        fitted = clone(model).fit(X_train, y_train)
        rows.append(
            {
                label: value,
                "cv_train_rmse": -res["train_score"].mean(),
                "cv_train_rmse_std": res["train_score"].std(ddof=1),
                "cv_heldout_rmse": -res["test_score"].mean(),
                "cv_heldout_rmse_std": res["test_score"].std(ddof=1),
                "train_partition_rmse": rmse(y_train, fitted.predict(X_train)),
                "validation_partition_rmse": rmse(y_val, fitted.predict(X_val)),
            }
        )
    return pd.DataFrame(rows).set_index(label)


POLY_FEATURES = 6
n_kept = len(kept) if MISSING == "drop" else models["ols"][:-1].get_feature_names_out().size
k_values = [k for k in (1, 2, 3, 5, 8, 12, 20, 30, 50, 75) if k < n_kept] + [n_kept]

curves = {
    "tree_depth": complexity_curve(lambda d: build_reg("tree", missing=MISSING, max_depth=d), range(1, 15), "max_depth"),
    "ols_n_features": complexity_curve(lambda k: build_reg("ols", missing=MISSING, select_k=k), k_values, "n_features"),
    "poly_degree": complexity_curve(lambda d: build_reg("ols", missing=MISSING, select_k=POLY_FEATURES, poly_degree=d), range(1, 6), "degree"),
}
poly_terms = pd.Series({d: build_reg("ols", missing=MISSING, select_k=POLY_FEATURES, poly_degree=d).fit(X_train, y_train)[-1].coef_.size for d in range(1, 6)}, name="polynomial_terms")
curves["poly_degree"].insert(0, "polynomial_terms", poly_terms)
for key, table in curves.items():
    save_table(table, f"q3_complexity_{key}")
    display(table)

# %%
panels = [
    ("tree_depth", "Decision tree: maximum depth", "Maximum depth", False, False),
    ("ols_n_features", "OLS: number of features", "Number of features (log scale)", True, False),
    ("poly_degree", f"OLS on {POLY_FEATURES} features: polynomial degree", "Polynomial degree", False, True),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for ax, (key, title, xlabel, logx, logy) in zip(axes, panels):
    table = curves[key]
    x = table.index.to_numpy(dtype=float)
    ax.plot(x, table["cv_train_rmse"], color=BLUE, marker="o", label="CV training folds")
    ax.plot(x, table["cv_heldout_rmse"], color=ORANGE, marker="o", label="CV held-out folds (± 1 SD)")
    ax.fill_between(x, table["cv_heldout_rmse"] - table["cv_heldout_rmse_std"], table["cv_heldout_rmse"] + table["cv_heldout_rmse_std"], color=ORANGE, alpha=0.18, linewidth=0)
    ax.plot(x, table["validation_partition_rmse"], color=AQUA, marker="s", linestyle="--", label="Validation partition")
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
        ax.set_xticks(x)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
axes[0].set_ylabel("RMSE (normalised target units)")
axes[2].set_ylabel("RMSE (log scale)")
axes[0].legend(loc="lower left")
fig.tight_layout()
save_fig(fig, "q3_complexity_curves")
plt.show()

# %% [markdown]
# ### Learning curves
#
# RMSE on the CV training folds and on the CV held-out folds as the number of training rows
# grows, for OLS, the tuned Ridge model and the tuned random forest.

# %%
LEARNING_MODELS = ["ols", "ridge", "rf"]
records = []
for name in LEARNING_MODELS:
    sizes, train_scores, heldout_scores = learning_curve(
        build_reg(name, missing=MISSING, **final_params[name]),
        X_train,
        y_train,
        train_sizes=np.linspace(0.1, 1.0, 8),
        cv=make_reg_cv(),
        scoring=SELECTION_SCORER,
        shuffle=True,
        random_state=SEED,
        n_jobs=1 if name == "rf" else N_SPLITS,
    )
    for i, size in enumerate(sizes):
        records.append(
            {
                "model": REG_DISPLAY_NAMES[name],
                "training_rows": int(size),
                "cv_train_rmse": -train_scores[i].mean(),
                "cv_train_rmse_std": train_scores[i].std(ddof=1),
                "cv_heldout_rmse": -heldout_scores[i].mean(),
                "cv_heldout_rmse_std": heldout_scores[i].std(ddof=1),
            }
        )
learning = pd.DataFrame(records).set_index(["model", "training_rows"])
learning["gap"] = learning["cv_heldout_rmse"] - learning["cv_train_rmse"]
save_table(learning, "q3_learning_curves")

Y_MAX = 0.26
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for ax, name in zip(axes, LEARNING_MODELS):
    table = learning.loc[REG_DISPLAY_NAMES[name]]
    x = table.index.to_numpy()
    ax.plot(x, table["cv_train_rmse"], color=BLUE, marker="o", label="CV training folds")
    ax.plot(x, table["cv_heldout_rmse"], color=ORANGE, marker="o", label="CV held-out folds (± 1 SD)")
    ax.fill_between(x, table["cv_heldout_rmse"] - table["cv_heldout_rmse_std"], table["cv_heldout_rmse"] + table["cv_heldout_rmse_std"], color=ORANGE, alpha=0.18, linewidth=0)
    for n_rows, value in table.loc[table["cv_heldout_rmse"] > Y_MAX, "cv_heldout_rmse"].items():
        ax.annotate(
            f"held-out RMSE {value:.2f}\nat {n_rows} rows (off scale)",
            xy=(n_rows + 8, Y_MAX - 0.004), xytext=(n_rows + 150, Y_MAX - 0.035),
            fontsize=8, color=TEXT_MUTED, va="center",
            arrowprops={"arrowstyle": "->", "color": TEXT_MUTED, "linewidth": 0.8},
        )
    ax.set_ylim(0, Y_MAX)
    ax.set_title(f"Learning curve: {REG_DISPLAY_NAMES[name]}")
    ax.set_xlabel("Training rows")
axes[0].set_ylabel("RMSE (normalised target units)")
axes[1].legend(loc="lower right")
fig.tight_layout()
save_fig(fig, "q3_learning_curves")
plt.show()
learning

# %% [markdown]
# ## 3d. Regularization strength, shrinkage and sparsity
#
# The curves below come from the grid searches of section 3b (5-fold CV on the training
# partition). The selected `alpha` is the one with the lowest mean CV RMSE. For reference the
# table also marks the largest `alpha` whose mean CV RMSE is within one standard error of the
# minimum (one-standard-error rule); it is not used for selection. Coefficients are those of
# the model refitted on the full training partition at each `alpha`; features are standardised,
# so coefficients are comparable across features.

# %%
def alpha_curve(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = grid_table(name).astype({"alpha": float}).sort_values("alpha").set_index("alpha")
    paths = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for alpha in table.index:
            paths[alpha] = linear_coefficients(build_reg(name, missing=MISSING, alpha=alpha).fit(X_train, y_train))
    paths = pd.DataFrame(paths).T
    paths.index.name = "alpha"
    table["n_nonzero"] = (paths.abs() > 1e-10).sum(axis=1)
    table["l1_norm"] = paths.abs().sum(axis=1)
    table["l2_norm"] = np.sqrt((paths**2).sum(axis=1))
    best = table["cv_rmse_mean"].idxmin()
    threshold = table.loc[best, "cv_rmse_mean"] + table.loc[best, "cv_rmse_std"] / np.sqrt(N_SPLITS)
    table["selected"] = table.index == best
    table["one_se_rule"] = table.index == table.index[table["cv_rmse_mean"] <= threshold].max()
    return table, paths


alpha_tables, coef_paths = {}, {}
for name in ("ridge", "lasso"):
    alpha_tables[name], coef_paths[name] = alpha_curve(name)
alpha_curves = pd.concat({REG_DISPLAY_NAMES[n]: t for n, t in alpha_tables.items()}, names=["model", "alpha"])
save_table(alpha_curves, "q3_alpha_curves", float_format="%.5g")

alpha_selection = pd.DataFrame(
    {
        REG_DISPLAY_NAMES[name]: {
            "selected alpha (minimum CV RMSE)": table.index[table["selected"]][0],
            "CV RMSE at selected alpha": table.loc[table["selected"], "cv_rmse_mean"].iloc[0],
            "CV RMSE std at selected alpha": table.loc[table["selected"], "cv_rmse_std"].iloc[0],
            "non-zero coefficients at selected alpha": table.loc[table["selected"], "n_nonzero"].iloc[0],
            "one-SE-rule alpha": table.index[table["one_se_rule"]][0],
            "CV RMSE at one-SE-rule alpha": table.loc[table["one_se_rule"], "cv_rmse_mean"].iloc[0],
            "non-zero coefficients at one-SE-rule alpha": table.loc[table["one_se_rule"], "n_nonzero"].iloc[0],
            "coefficients in the model": coef_paths[name].shape[1],
        }
        for name, table in alpha_tables.items()
    }
)
save_table(alpha_selection, "q3_alpha_selection", float_format="%.5g")
alpha_selection

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
for ax, name in zip(axes, ("ridge", "lasso")):
    table = alpha_tables[name]
    x = table.index.to_numpy()
    ax.plot(x, table["cv_train_rmse_mean"], color=BLUE, marker="o", markersize=4, label="CV training folds")
    ax.plot(x, table["cv_rmse_mean"], color=ORANGE, marker="o", markersize=4, label="CV held-out folds (± 1 SD)")
    ax.fill_between(x, table["cv_rmse_mean"] - table["cv_rmse_std"], table["cv_rmse_mean"] + table["cv_rmse_std"], color=ORANGE, alpha=0.18, linewidth=0)
    best = table.index[table["selected"]][0]
    ax.axvline(best, color=TEXT_MUTED, linewidth=1.2, linestyle="--", label="selected alpha")
    ax.set_xscale("log")
    ax.set_title(f"{REG_DISPLAY_NAMES[name]}: CV error against alpha (selected: {best:.3g})")
    ax.set_xlabel("alpha (log scale)")
axes[0].legend(loc="upper left")
axes[0].set_ylabel("RMSE (normalised target units)")
fig.tight_layout()
save_fig(fig, "q3_alpha_cv_curves")
plt.show()

# %%
HIGHLIGHT_COLOURS = [BLUE, ORANGE, AQUA]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex="col")
for col, name in enumerate(("ridge", "lasso")):
    table, paths = alpha_tables[name], coef_paths[name]
    best = table.index[table["selected"]][0]
    top = paths.loc[best].abs().nlargest(3).index
    ax = axes[0, col]
    ax.plot(paths.index, paths.drop(columns=top), color=GRID, linewidth=1)
    for feature, colour in zip(top, HIGHLIGHT_COLOURS):
        ax.plot(paths.index, paths[feature], color=colour, linewidth=2, label=feature)
    ax.axvline(best, color=TEXT_MUTED, linewidth=1.2, linestyle="--")
    ax.set_xscale("log")
    ax.set_title(f"{REG_DISPLAY_NAMES[name]}: coefficient paths")
    ax.legend(title="largest |coefficient| at selected alpha", title_fontsize=8, fontsize=8, loc="upper right")
    ax = axes[1, col]
    if name == "lasso":
        ax.plot(table.index, table["n_nonzero"], color=BLUE, marker="o", markersize=4)
        ax.set_ylabel("Non-zero coefficients")
        ax.set_title("Lasso: number of non-zero coefficients")
    else:
        ax.plot(table.index, table["l2_norm"], color=BLUE, marker="o", markersize=4)
        ax.set_ylabel("L2 norm of the coefficient vector")
        ax.set_title("Ridge: size of the coefficient vector")
    ax.axvline(best, color=TEXT_MUTED, linewidth=1.2, linestyle="--")
    ax.set_xlabel("alpha (log scale); dashed line = selected alpha")
axes[0, 0].set_ylabel("Standardised coefficient")
fig.tight_layout()
save_fig(fig, "q3_coefficient_paths")
plt.show()

# %% [markdown]
# ### Coefficients of OLS, Ridge and Lasso at the selected settings

# %%
LINEAR = ["ols", "ridge", "lasso"]
coefficients = pd.DataFrame({REG_DISPLAY_NAMES[name]: linear_coefficients(models[name]) for name in LINEAR})
coefficients.index.name = "feature"
save_table(coefficients, "q3_coefficients", float_format="%.5f")

coefficient_summary = pd.DataFrame(
    {
        "coefficients": coefficients.notna().sum(),
        "non_zero": (coefficients.abs() > 1e-10).sum(),
        "l1_norm": coefficients.abs().sum(),
        "l2_norm": np.sqrt((coefficients**2).sum()),
        "largest_abs_coefficient": coefficients.abs().max(),
        "median_abs_coefficient": coefficients.abs().median(),
    }
)
coefficient_summary.index.name = "model"
save_table(coefficient_summary, "q3_coefficient_summary")

lasso_selected = coefficients.loc[coefficients["Lasso"].abs() > 1e-10].sort_values("Lasso", key=abs, ascending=False)
save_table(lasso_selected, "q3_lasso_selected_features", float_format="%.5f")
display(coefficient_summary)
lasso_selected.head(15)

# %% [markdown]
# ### Effect of highly correlated predictors
#
# For the most strongly correlated feature pairs (section 3a), the table shows the two
# coefficients under each linear model.

# %%
pair_rows = []
for _, row in high_pairs.head(10).iterrows():
    record = {"feature_a": row["feature_a"], "feature_b": row["feature_b"], "r": row["r"]}
    for model_name in coefficients.columns:
        record[f"{model_name}_a"] = coefficients.loc[row["feature_a"], model_name]
        record[f"{model_name}_b"] = coefficients.loc[row["feature_b"], model_name]
    pair_rows.append(record)
correlated_pair_coefficients = pd.DataFrame(pair_rows)
save_table(correlated_pair_coefficients, "q3_correlated_pair_coefficients", index=False)
correlated_pair_coefficients

# %% [markdown]
# Coefficient stability: each linear model is refitted, with its selected `alpha`, on bootstrap
# resamples of the training partition. For every feature the table records the standard
# deviation of its coefficient over the resamples, how often its sign is opposite to the sign of
# the coefficient fitted on the full training partition (a zero coefficient is not counted as a
# flip), and (Lasso) how often it is selected.

# %%
N_BOOTSTRAP = 200
rng = np.random.default_rng(SEED)
boot = {name: [] for name in LINEAR}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(X_train), len(X_train))
        Xb, yb = X_train.iloc[idx], y_train.iloc[idx]
        for name in LINEAR:
            boot[name].append(linear_coefficients(build_reg(name, missing=MISSING, **final_params[name]).fit(Xb, yb)))
boot = {name: pd.DataFrame(rows).reset_index(drop=True).reindex(columns=coefficients.index) for name, rows in boot.items()}

stability = pd.DataFrame({"in_high_correlation_pair": coefficients.index.isin(in_high_pair)}, index=coefficients.index)
for name in LINEAR:
    label = REG_DISPLAY_NAMES[name]
    draws = boot[name]
    stability[f"{label}_std"] = draws.std()
    stability[f"{label}_sign_flip_rate"] = (np.sign(draws) * np.sign(coefficients[label]) < 0).mean()
stability["Lasso_selection_rate"] = (boot["lasso"].abs() > 1e-10).mean()
save_table(stability, "q3_coefficient_stability_by_feature")

group_label = stability["in_high_correlation_pair"].map({True: "in a pair with |r| > 0.9", False: "not in such a pair"})
stability_summary = stability.groupby(group_label).agg(
    features=("in_high_correlation_pair", "size"),
    **{f"{REG_DISPLAY_NAMES[n]}_median_std": (f"{REG_DISPLAY_NAMES[n]}_std", "median") for n in LINEAR},
    **{f"{REG_DISPLAY_NAMES[n]}_mean_sign_flip_rate": (f"{REG_DISPLAY_NAMES[n]}_sign_flip_rate", "mean") for n in LINEAR},
    Lasso_mean_selection_rate=("Lasso_selection_rate", "mean"),
)
stability_summary.loc["all features"] = pd.Series(
    {
        "features": len(stability),
        **{f"{REG_DISPLAY_NAMES[n]}_median_std": stability[f"{REG_DISPLAY_NAMES[n]}_std"].median() for n in LINEAR},
        **{f"{REG_DISPLAY_NAMES[n]}_mean_sign_flip_rate": stability[f"{REG_DISPLAY_NAMES[n]}_sign_flip_rate"].mean() for n in LINEAR},
        "Lasso_mean_selection_rate": stability["Lasso_selection_rate"].mean(),
    }
)
stability_summary.index.name = "feature group"
save_table(stability_summary, "q3_coefficient_stability")
print("bootstrap resamples:", N_BOOTSTRAP)
stability_summary.T

# %%
pair_a, pair_b, pair_r = high_pairs.loc[0, ["feature_a", "feature_b", "r"]]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharex=True, sharey=True)
for ax, name, colour in zip(axes, LINEAR, HIGHLIGHT_COLOURS):
    ax.scatter(boot[name][pair_a], boot[name][pair_b], s=14, color=colour, alpha=0.55, linewidth=0)
    ax.axhline(0, color=TEXT_MUTED, linewidth=0.8)
    ax.axvline(0, color=TEXT_MUTED, linewidth=0.8)
    ax.set_title(REG_DISPLAY_NAMES[name])
    ax.set_xlabel(f"coefficient of {pair_a}")
axes[0].set_ylabel(f"coefficient of {pair_b}")
fig.suptitle(
    f"Coefficients of the most correlated pair (r = {pair_r:.3f}) over {N_BOOTSTRAP} bootstrap resamples of the training partition",
    x=0.01, ha="left", fontsize=11, fontweight="bold",
)
fig.tight_layout()
save_fig(fig, "q3_correlated_pair_bootstrap")
plt.show()

# %% [markdown]
# ## 3e. Metrics, diagnostic plots and residual analysis
#
# MAE and RMSE are in normalised target units (the target ranges from 0 to 1); R² is unitless.
# `cv_*` columns are the mean and standard deviation over the five CV folds of the training
# partition, with the selected hyperparameters; `train_*` and `val_*` come from the model fitted
# on the full training partition. `val_rmse_vs_dummy` is the validation RMSE divided by the
# validation RMSE of the dummy regressor.
#
# **Selection rule (fixed here, before the test partition is read):** the selected model is the
# one with the lowest mean CV RMSE.

# %%
MODEL_ORDER = ["dummy", "ols", "ridge", "lasso", "tree", "rf"]
predictions_val = pd.DataFrame({name: models[name].predict(X_val) for name in MODEL_ORDER}, index=X_val.index)

rows, fold_rmse_by_model = {}, {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    for name in MODEL_ORDER:
        res = cross_validate(build_reg(name, missing=MISSING, **final_params[name]), X_train, y_train, cv=make_reg_cv(), scoring=REG_SCORING, n_jobs=1 if name == "rf" else N_SPLITS)
        fold_rmse_by_model[name] = -res["test_rmse"]
        record = {}
        for metric in REG_SCORING:
            sign = 1 if metric == "r2" else -1
            record[f"cv_{metric}_mean"] = sign * res[f"test_{metric}"].mean()
            record[f"cv_{metric}_std"] = res[f"test_{metric}"].std(ddof=1)
        record.update({f"train_{k}": v for k, v in regression_metrics(y_train, models[name].predict(X_train)).items()})
        record.update({f"val_{k}": v for k, v in regression_metrics(y_val, predictions_val[name]).items()})
        rows[REG_DISPLAY_NAMES[name]] = record
metrics = pd.DataFrame(rows).T
metrics["val_rmse_vs_dummy"] = metrics["val_rmse"] / metrics.loc[REG_DISPLAY_NAMES["dummy"], "val_rmse"]
metrics.index.name = "model"
save_table(metrics, "q3_metrics")

SELECTED = min((n for n in MODEL_ORDER if n != "dummy"), key=lambda n: metrics.loc[REG_DISPLAY_NAMES[n], "cv_rmse_mean"])
print("selected model (lowest CV RMSE):", REG_DISPLAY_NAMES[SELECTED])
metrics

# %% [markdown]
# Paired fold-by-fold comparison with the selected model: difference in CV RMSE (model minus
# selected model) on the same five folds, its standard error, and the number of folds in which
# the selected model has the lower RMSE.

# %%
paired = {}
for name in MODEL_ORDER:
    if name == SELECTED:
        continue
    diff = fold_rmse_by_model[name] - fold_rmse_by_model[SELECTED]
    paired[REG_DISPLAY_NAMES[name]] = {
        "cv_rmse_difference_mean": diff.mean(),
        "cv_rmse_difference_se": diff.std(ddof=1) / np.sqrt(len(diff)),
        "folds_where_selected_is_better": int((diff > 0).sum()),
        "folds": len(diff),
    }
cv_paired_differences = pd.DataFrame(paired).T.astype({"folds_where_selected_is_better": int, "folds": int})
cv_paired_differences.index.name = f"model (compared with {REG_DISPLAY_NAMES[SELECTED]})"
save_table(cv_paired_differences, "q3_cv_paired_differences")
cv_paired_differences

# %%
PLOT_MODELS = ["ols", "ridge", "lasso", "tree", "rf"]


def model_grid():
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), sharex=True, sharey=True)
    axes[1, 2].axis("off")
    return fig, axes.ravel()[: len(PLOT_MODELS)], axes


fig, flat, axes = model_grid()
for ax, name in zip(flat, PLOT_MODELS):
    ax.scatter(y_val, predictions_val[name], s=12, color=BLUE, alpha=0.5, linewidth=0, label="validation community")
    ax.plot([0, 1], [0, 1], color=ORANGE, linewidth=1.5, label="predicted = actual")
    ax.set_title(f"{REG_DISPLAY_NAMES[name]}  (RMSE {metrics.loc[REG_DISPLAY_NAMES[name], 'val_rmse']:.3f}, R² {metrics.loc[REG_DISPLAY_NAMES[name], 'val_r2']:.3f})", fontsize=10)
for ax in axes[:, 0]:
    ax.set_ylabel("Predicted (normalised rate)")
for ax in (axes[1, 0], axes[1, 1], axes[0, 2]):
    ax.set_xlabel("Actual (normalised rate)")
    ax.tick_params(labelbottom=True)
handles, labels = flat[0].get_legend_handles_labels()
axes[1, 2].legend(handles, labels, loc="center", title="Predicted against actual,\nvalidation partition")
fig.tight_layout()
save_fig(fig, "q3_predicted_vs_actual")
plt.show()

# %%
residuals_val = predictions_val.rsub(y_val, axis=0)  # residual = actual - predicted

fig, flat, axes = model_grid()
for ax, name in zip(flat, PLOT_MODELS):
    pred, resid = predictions_val[name], residuals_val[name]
    ax.scatter(pred, resid, s=12, color=BLUE, alpha=0.5, linewidth=0, label="validation community")
    bins = pd.qcut(pred, 8, duplicates="drop")
    binned = pd.DataFrame({"pred": pred, "resid": resid}).groupby(bins, observed=True).mean()
    ax.plot(binned["pred"], binned["resid"], color=ORANGE, marker="o", markersize=5, label="mean residual per prediction octile")
    ax.axhline(0, color=TEXT_MUTED, linewidth=1)
    ax.set_title(REG_DISPLAY_NAMES[name], fontsize=10)
for ax in axes[:, 0]:
    ax.set_ylabel("Residual (actual − predicted)")
for ax in (axes[1, 0], axes[1, 1], axes[0, 2]):
    ax.set_xlabel("Predicted (normalised rate)")
    ax.tick_params(labelbottom=True)
handles, labels = flat[0].get_legend_handles_labels()
axes[1, 2].legend(handles, labels, loc="center", title="Residuals against predictions,\nvalidation partition")
fig.tight_layout()
save_fig(fig, "q3_residuals_vs_predicted")
plt.show()

# %% [markdown]
# Main-text version of the two diagnostic plots: the selected model and Ridge (the best linear
# model), drawn at the printed width of the report (16 cm), so every label is at least 9 pt.
# The validation predictions of every model are saved as `q3_validation_predictions`, so the
# plots can be redrawn without refitting.

# %%
validation_predictions = predictions_val.rename(columns=lambda n: f"predicted_{n}")
validation_predictions.insert(0, "actual", y_val)
validation_predictions.index.name = "row_id"
save_table(validation_predictions, "q3_validation_predictions", float_format="%.6f")

MAIN_MODELS = [SELECTED] + [n for n in ("ridge", "rf") if n != SELECTED][:1]
with plt.rc_context({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9}):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 6.0))   # 6.3 in = 16 cm: fonts print at their nominal size
    for row, name in enumerate(MAIN_MODELS):
        label = REG_DISPLAY_NAMES[name] + (" (selected)" if name == SELECTED else "")
        pred, resid = predictions_val[name], residuals_val[name]
        ax = axes[row, 0]
        ax.scatter(y_val, pred, s=10, color=BLUE, alpha=0.5, linewidth=0, label="validation community")
        ax.plot([0, 1], [0, 1], color=ORANGE, linewidth=1.5, label="predicted = actual")
        ax.set_title(f"{label}\nRMSE {metrics.loc[REG_DISPLAY_NAMES[name], 'val_rmse']:.3f}, "
                     f"R² {metrics.loc[REG_DISPLAY_NAMES[name], 'val_r2']:.3f}")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax = axes[row, 1]
        ax.scatter(pred, resid, s=10, color=BLUE, alpha=0.5, linewidth=0, label="validation community")
        bins = pd.qcut(pred, 8, duplicates="drop")
        binned = pd.DataFrame({"pred": pred, "resid": resid}).groupby(bins, observed=True).mean()
        ax.plot(binned["pred"], binned["resid"], color=ORANGE, marker="o", markersize=4, label="mean residual per octile")
        ax.axhline(0, color=TEXT_MUTED, linewidth=1)
        ax.set_title(f"{label}\nresiduals")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual − predicted")
    lo = min(y_val.min(), predictions_val[MAIN_MODELS].min().min())
    hi = max(y_val.max(), predictions_val[MAIN_MODELS].max().max())
    pad = 0.04 * (hi - lo)
    for ax in axes[:, 0]:
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
    rmin, rmax = residuals_val[MAIN_MODELS].min().min(), residuals_val[MAIN_MODELS].max().max()
    for ax in axes[:, 1]:
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(rmin - 0.05, rmax + 0.05)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[0, 1].get_legend_handles_labels()
    fig.legend(h1 + h2[1:], l1 + l2[1:], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_fig(fig, "q3_validation_plots")
    plt.show()

# %% [markdown]
# ### Largest validation residuals of the selected model
#
# The ten validation communities with the largest absolute residual, with the predictions of
# the other models for the same communities and the values of the four features that have the
# largest absolute Lasso coefficients.

# %%
key_features = lasso_selected.index[:4].tolist()
selected_resid = residuals_val[SELECTED]
worst = selected_resid.abs().nlargest(10).index
largest_residuals = pd.DataFrame(
    {
        "community": val.loc[worst, "communityname"],
        "state": val.loc[worst, "state"],
        "actual": y_val.loc[worst],
        "predicted": predictions_val.loc[worst, SELECTED],
        "residual": selected_resid.loc[worst],
    }
)
for name in PLOT_MODELS:
    if name != SELECTED:
        largest_residuals[f"predicted_{name}"] = predictions_val.loc[worst, name]
largest_residuals["population"] = val.loc[worst, "population"]
for feature in key_features:
    largest_residuals[feature] = val.loc[worst, feature]
largest_residuals["sparse_columns_observed"] = val.loc[worst, sparse_cols].notna().all(axis=1)
save_table(largest_residuals, "q3_largest_residuals", float_format="%.3f")
print("selected model:", REG_DISPLAY_NAMES[SELECTED], "| key features:", key_features)
largest_residuals

# %% [markdown]
# ### Residual patterns (validation partition)
#
# Summary diagnostics per model, residual spread by prediction bin for the selected model,
# predictions outside the valid range [0, 1], and residuals by population bin and by state.

# %%
diagnostics = {}
for name in PLOT_MODELS:
    pred, resid = predictions_val[name], residuals_val[name]
    clipped = pred.clip(0, 1)
    at_ceiling = y_val == 1
    diagnostics[REG_DISPLAY_NAMES[name]] = {
        "mean_residual": resid.mean(),
        "residual_skewness": resid.skew(),
        "spearman_abs_residual_vs_predicted": spearmanr(resid.abs(), pred).statistic,
        "predictions_below_0": int((pred < 0).sum()),
        "predictions_above_1": int((pred > 1).sum()),
        "min_prediction": pred.min(),
        "max_prediction": pred.max(),
        "val_rmse": rmse(y_val, pred),
        "val_rmse_clipped_to_0_1": rmse(y_val, clipped),
        "rows_with_actual_1.00": int(at_ceiling.sum()),
        "mean_residual_when_actual_1.00": resid[at_ceiling].mean(),
        "mean_residual_actual_top_decile": resid[y_val >= y_val.quantile(0.9)].mean(),
        "mean_residual_actual_bottom_half": resid[y_val <= y_val.median()].mean(),
    }
residual_diagnostics = pd.DataFrame(diagnostics)
save_table(residual_diagnostics, "q3_residual_diagnostics")
residual_diagnostics

# %%
sel_pred = predictions_val[SELECTED]
frame = pd.DataFrame({"predicted": sel_pred, "actual": y_val, "residual": selected_resid, "abs_residual": selected_resid.abs()})


def residual_summary(groups) -> pd.DataFrame:
    return frame.groupby(groups, observed=True).agg(
        rows=("residual", "size"),
        mean_predicted=("predicted", "mean"),
        mean_actual=("actual", "mean"),
        mean_residual=("residual", "mean"),
        residual_std=("residual", "std"),
        mae=("abs_residual", "mean"),
    )


by_prediction = residual_summary(pd.qcut(sel_pred, 5).rename("prediction quintile"))
save_table(by_prediction.rename(index=str), "q3_residuals_by_prediction_bin")

population_edges = X_train["population"].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy().copy()
population_edges[0], population_edges[-1] = -np.inf, np.inf
by_population = residual_summary(pd.cut(val["population"], np.unique(population_edges)).rename("population bin (training quartiles)"))
save_table(by_population.rename(index=str), "q3_residuals_by_population_bin")

by_state = residual_summary(val["state"])
by_state = by_state[by_state["rows"] >= 8].sort_values("mean_residual")
save_table(by_state, "q3_residuals_by_state")

display(by_prediction, by_population)
by_state

# %% [markdown]
# ### Check: held-out folds from unseen states
#
# The same models are scored with ordinary 5-fold CV and with 5-fold CV grouped by state
# (all communities of a state fall in the same fold), on the training partition, with the
# hyperparameters selected above.

# %%
group_rows = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    for name in ("ols", "ridge", "lasso", "rf"):
        model = build_reg(name, missing=MISSING, **final_params[name])
        shuffled = -cross_validate(model, X_train, y_train, cv=make_reg_cv(), scoring=SELECTION_SCORER)["test_score"]
        grouped = -cross_validate(model, X_train, y_train, cv=GroupKFold(n_splits=N_SPLITS), groups=train["state"], scoring=SELECTION_SCORER)["test_score"]
        group_rows[REG_DISPLAY_NAMES[name]] = {
            "cv_rmse_shuffled_mean": shuffled.mean(),
            "cv_rmse_shuffled_std": shuffled.std(ddof=1),
            "cv_rmse_grouped_by_state_mean": grouped.mean(),
            "cv_rmse_grouped_by_state_std": grouped.std(ddof=1),
            "ratio_grouped_to_shuffled": grouped.mean() / shuffled.mean(),
        }
group_cv_check = pd.DataFrame(group_rows).T
group_cv_check.index.name = "model"
save_table(group_cv_check, "q3_group_cv_check")
group_cv_check

# %% [markdown]
# ## Frozen configurations
#
# The selected hyperparameters of every model, the selected model, and their CV and validation
# scores are written to `tables/q3_final_configs.json`. Nothing here uses the test partition.
# The separate notebook `notebooks/03b_regression_test_check.ipynb` reads this file and scores
# the frozen models on the test partition; it is not run by `tools/run_all.sh`.

# %%
frozen = {
    "seed": SEED,
    "missing_data_strategy": MISSING,
    "selection_metric": "RMSE (5-fold CV on the training partition)",
    "selected_model": SELECTED,
    "partition_rows": {name: int((part == name).sum()) for name in PARTITIONS},
    "features_after_preprocessing": int(models["ols"][:-1].get_feature_names_out().size),
    "model_order": MODEL_ORDER,
    "display_names": {name: REG_DISPLAY_NAMES[name] for name in MODEL_ORDER},
    "models": {
        name: {
            "params": final_params[name],
            "cv": {k: float(v) for k, v in metrics.loc[REG_DISPLAY_NAMES[name]].items() if k.startswith("cv_")},
            "val": {k.replace("val_", ""): float(metrics.loc[REG_DISPLAY_NAMES[name], k]) for k in ("val_mae", "val_rmse", "val_r2")},
        }
        for name in MODEL_ORDER
    },
}
save_json(frozen, "q3_final_configs")
pd.DataFrame({REG_DISPLAY_NAMES[n]: {"params": final_params[n], "cv_rmse_mean": frozen["models"][n]["cv"]["cv_rmse_mean"]} for n in MODEL_ORDER}).T

# %% [markdown]
# ## Files written by this notebook

# %%
from src.config import FIGURES, ROOT, TABLES

written = sorted(p.relative_to(ROOT).as_posix() for folder in (TABLES, FIGURES) for p in folder.glob("q3_*"))
print(f"{len(written)} files, total run time {time.perf_counter() - T0:.0f} s")
print("\n".join(written))

# %% [markdown]
# # Question 1 – Data Preparation, Leakage, and Experimental Design
#
# **Dataset:** Hotel Booking Demand (Antonio, Almeida & Nunes, 2019), Resort Hotel bookings.
# **Task:** binary classification, `is_canceled` (1 = the booking was cancelled).
#
# This notebook audits the data, creates the fixed train / validation / test split that
# Questions 2, 4 and 5 reuse, builds the preprocessing pipeline and runs the controlled
# leakage demonstration. The test partition is created here. Its rows are only hashed
# below, to exclude their copies from the duplicate experiment; no model is fitted,
# tuned or scored on them until the final evaluation in Question 5.
#
# Every table is saved to `tables/q1_*.csv|tex` and every figure to `figures/q1_*.pdf|png`.

# %%
import sys

sys.path.insert(0, "..")

import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.config import SEED, save_fig, save_json, save_table, set_seed
from src.data import (
    CATEGORICAL,
    CAUTIONED,
    FEATURES,
    METADATA,
    NUMERIC,
    POST_BOOKING,
    TARGET,
    TARGET_DERIVED,
    UPDATED_AT_CHECK_IN,
    clean_hotels,
    load_hotels_raw,
    make_partitions,
    save_partitions,
    split_xy,
)
from src.leakage import MeanTargetEncoder
from src.plotting import AQUA, BLUE, GRID, ORANGE, SURFACE, TEXT, TEXT_MUTED, apply_style
from src.preprocessing import MIN_CATEGORY_FREQUENCY, make_preprocessor

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
apply_style()
pd.set_option("display.max_columns", 50, "display.width", 200, "display.float_format", "{:.4f}".format)
print("seed:", SEED)

# %% [markdown]
# ## 1a. Dataset description and audit
#
# The audit in this section looks at feature values and at the overall class counts only.
# Feature–target relationships are examined later, on the training partition alone.

# %%
raw = load_hotels_raw()
resort = raw[raw["hotel"] == "Resort Hotel"].drop(columns="hotel")

arrival_month = resort["arrival_date_month"].str[:3] + " " + resort["arrival_date_year"].astype(str)
dataset_summary = pd.Series(
    {
        "Bookings in the published file (both hotels)": f"{len(raw):,}",
        "Bookings used (Resort Hotel)": f"{len(resort):,}",
        "Columns (including target)": resort.shape[1],
        "Numeric features used": len(NUMERIC),
        "Categorical features used": len(CATEGORICAL),
        "Columns excluded as target-derived": len(TARGET_DERIVED),
        "Columns excluded as post-booking": len(POST_BOOKING),
        "Columns excluded as updated at check-in": len(UPDATED_AT_CHECK_IN),
        "Arrival period": f"{arrival_month.iloc[0]} – {arrival_month.iloc[-1]}",
        "Class 0 (not cancelled)": f"{(resort[TARGET] == 0).sum():,} ({(resort[TARGET] == 0).mean():.1%})",
        "Class 1 (cancelled)": f"{(resort[TARGET] == 1).sum():,} ({(resort[TARGET] == 1).mean():.1%})",
    },
    name="value",
).to_frame()
save_table(dataset_summary, "q1_dataset_summary")
dataset_summary

# %%
ROLE = {TARGET: "target"}
ROLE |= {c: "numeric feature" for c in NUMERIC}
ROLE |= {c: "categorical feature" for c in CATEGORICAL}
ROLE |= {c: "excluded: target-derived" for c in TARGET_DERIVED}
ROLE |= {c: ROLE[c] + " (cautioned)" for c in CAUTIONED}
ROLE |= {c: "excluded: post-booking" for c in POST_BOOKING}
ROLE |= {c: "excluded: updated at check-in" for c in UPDATED_AT_CHECK_IN}
ROLE |= {c: "metadata (not a feature)" for c in METADATA}


def describe_column(col: pd.Series, role: str) -> dict:
    """One audit row: type, missingness, cardinality and a compact value summary."""
    as_category = role.startswith("categorical") or not pd.api.types.is_numeric_dtype(col)
    if as_category:
        top = col.value_counts(normalize=True)
        level = int(top.index[0]) if isinstance(top.index[0], float) else top.index[0]
        values = f"most frequent: {level} ({top.iloc[0]:.1%})"
    else:
        values = f"min {col.min():g} / median {col.median():g} / max {col.max():g}"
    return {
        "role": role,
        "dtype": str(col.dtype),
        "missing": int(col.isna().sum()),
        "missing_pct": 100 * col.isna().mean(),
        "unique": int(col.nunique()),
        "values": values,
    }


audit = pd.DataFrame({c: describe_column(resort[c], ROLE[c]) for c in resort.columns}).T
audit.index.name = "column"
audit = audit.astype({"missing": int, "missing_pct": float, "unique": int})
save_table(audit, "q1_audit_table", float_format="%.2f")
audit

# %% [markdown]
# ### Duplicates, anomalous values and placeholder categories
#
# Fixed rules, counted on the Resort Hotel rows. The last column records what the cleaning
# step in `src/data.py` does with the affected rows.

# %%
guests = resort["adults"] + resort["children"].fillna(0) + resort["babies"]
nights = resort["stays_in_weekend_nights"] + resort["stays_in_week_nights"]

checks = [
    ("Exact duplicate rows (all columns equal)", resort.duplicated(), "removed (first copy kept)"),
    ("Zero guests (adults + children + babies = 0)", guests == 0, "removed"),
    ("Negative average daily rate (adr < 0)", resort["adr"] < 0, "removed"),
    ("Average daily rate of exactly 0", resort["adr"] == 0, "kept"),
    ("Zero nights booked", nights == 0, "kept"),
    ("More than 28 nights booked", nights > 28, "kept"),
    ("Five or more adults in one booking", resort["adults"] >= 5, "kept"),
    ("Lead time longer than one year", resort["lead_time"] > 365, "kept"),
    ("meal = 'Undefined'", resort["meal"] == "Undefined", "kept as its own category"),
    ("distribution_channel = 'Undefined'", resort["distribution_channel"] == "Undefined", "kept (merged as infrequent)"),
]
anomalies = pd.DataFrame(
    [{"check": name, "rows": int(mask.sum()), "share_pct": 100 * mask.mean(), "handling": action} for name, mask, action in checks]
).set_index("check")
save_table(anomalies, "q1_anomaly_checks", float_format="%.2f")
anomalies

# %%
dup_mask = resort.duplicated(keep=False)
dup_groups = resort[dup_mask].groupby(list(resort.columns), dropna=False).size()
print(f"Rows that belong to a group of identical rows: {dup_mask.sum():,}")
print(f"Number of such groups: {len(dup_groups):,} (largest group: {dup_groups.max()} identical rows)")

# %% [markdown]
# ### Cleaning
#
# `clean_hotels` applies the rules above. They are fixed in advance and estimate nothing
# from the data, so applying them before the split does not transfer information between
# partitions. The duplicate rule compares complete records (all published columns, the
# outcome columns included): two bookings with equal features and different outcomes are
# both kept.

# %%
df, cleaning_log = clean_hotels(raw)
cleaning_log = cleaning_log.set_index("step")
save_table(cleaning_log, "q1_cleaning_log")
cleaning_log

# %% [markdown]
# ## 1b. Train / validation / test partitions
#
# 60 / 20 / 20 split with `random_state = 42`. Hyperparameters are tuned with 5-fold
# stratified cross-validation **inside the training partition**; the validation partition
# is used to compare tuned models (error analysis, robustness, bootstrap); the test
# partition is used once, in Question 5.

# %%
y_all = df[TARGET]
part = make_partitions(y_all, seed=SEED, stratify=True)
part_random = make_partitions(y_all, seed=SEED, stratify=False)
save_partitions(part)


def partition_table(y: pd.Series, partition: pd.Series) -> pd.DataFrame:
    out = y.groupby(partition).agg(rows="size", cancelled="sum", cancel_rate="mean")
    out["deviation_pp"] = 100 * (out["cancel_rate"] - y.mean())
    return out.loc[["train", "val", "test"]]


split_comparison = pd.concat(
    {"stratified": partition_table(y_all, part), "random": partition_table(y_all, part_random)},
    names=["sampling", "partition"],
)
save_table(split_comparison, "q1_split_comparison")
print(f"Overall cancellation rate after cleaning: {y_all.mean():.4f}  ({len(y_all):,} rows)")
split_comparison

# %% [markdown]
# ### Stratified versus random sampling over many seeds and sample sizes
#
# The comparison above is a single draw. Here the split is repeated 300 times for each
# sample size; each repetition records the largest absolute gap (in percentage points)
# between a partition's cancellation rate and the rate of the sample it was drawn from.

# %%
def max_deviation_pp(y: pd.Series, seed: int, stratify: bool) -> float:
    partition = make_partitions(y, seed=seed, stratify=stratify)
    return 100 * (y.groupby(partition).mean() - y.mean()).abs().max()


N_REPEATS = 300
records = []
for n in (200, 1_000, 5_000, len(y_all)):
    for rep in range(N_REPEATS):
        y_sample = y_all if n == len(y_all) else y_all.sample(n, random_state=rep)
        for name, stratify in (("random", False), ("stratified", True)):
            records.append({"n": n, "sampling": name, "max_dev_pp": max_deviation_pp(y_sample, rep, stratify)})

deviation = pd.DataFrame(records)
deviation_summary = (
    deviation.groupby(["n", "sampling"])["max_dev_pp"]
    .agg(mean="mean", median="median", p95=lambda s: s.quantile(0.95), max="max")
)
save_table(deviation_summary, "q1_split_deviation", float_format="%.3f")
deviation_summary

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for name, color in (("random", ORANGE), ("stratified", BLUE)):
    stats = deviation[deviation["sampling"] == name].groupby("n")["max_dev_pp"]
    ax.fill_between(stats.mean().index, stats.quantile(0.05), stats.quantile(0.95), color=color, alpha=0.12, lw=0)
    ax.plot(stats.mean().index, stats.mean(), marker="o", color=color, markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{name} sampling")
ax.set_xscale("log")
ax.set_xticks(sorted(deviation["n"].unique()), [f"{n:,}" for n in sorted(deviation["n"].unique())])
ax.minorticks_off()
ax.set_xlabel("Number of rows being split (log scale)")
ax.set_ylabel("Largest class-rate gap (percentage points)")
ax.set_title("Class-proportion deviation of a 60/20/20 split")
ax.legend(title="Mean over 300 splits, band = 5th–95th percentile", title_fontsize=8, alignment="left")
save_fig(fig, "q1_split_deviation")
plt.show()

# %% [markdown]
# From here on only the training and validation partitions are used.

# %%
train, val = df[part == "train"], df[part == "val"]
X_train, y_train = split_xy(train)
X_val, y_val = split_xy(val)
print(f"train: {X_train.shape}, validation: {X_val.shape}, test rows set aside: {(part == 'test').sum():,}")

# %% [markdown]
# ### A case where a stratified random split is not enough: change over time
#
# Stratification fixes the class ratio but treats bookings as exchangeable. The cells below
# look at the cancellation rate by arrival month (training rows only) and then compare the
# baseline model under two ways of holding out 25% of the development rows
# (train + validation): at random, and the most recent arrivals.

# %%
def make_lr_pipeline(numeric=NUMERIC, categorical=CATEGORICAL) -> Pipeline:
    """Baseline used for every check in this notebook (no tuning yet)."""
    return Pipeline(
        [
            ("prep", make_preprocessor(numeric=numeric, categorical=categorical)),
            ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
        ]
    )


def holdout_scores(model, X_fit, y_fit, X_eval, y_eval) -> dict:
    model.fit(X_fit, y_fit)
    proba = model.predict_proba(X_eval)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_eval, pred),
        "macro_f1": f1_score(y_eval, pred, average="macro"),
        "roc_auc": roc_auc_score(y_eval, proba),
    }


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def arrival_date(frame: pd.DataFrame) -> pd.Series:
    month = frame["arrival_date_month"].map({m: i for i, m in enumerate(MONTHS, start=1)})
    return pd.to_datetime({"year": frame["arrival_date_year"], "month": month, "day": frame["arrival_date_day_of_month"]})


monthly = train.groupby(arrival_date(train).dt.to_period("M"))[TARGET].agg(rows="size", cancel_rate="mean")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(monthly.index.to_timestamp(), 100 * monthly["cancel_rate"], marker="o", color=BLUE, markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.axhline(100 * y_train.mean(), color=TEXT_MUTED, lw=1)
ax.text(1.01, 100 * y_train.mean(), f"training\naverage\n{y_train.mean():.1%}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=TEXT_MUTED)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_ylim(0, None)
ax.set_ylabel("Cancelled bookings (%)")
ax.set_xlabel("Arrival month")
ax.set_title("Cancellation rate by arrival month (training partition)")
save_fig(fig, "q1_cancel_rate_by_month")
plt.show()

# %%
dev = pd.concat([train, val]).sort_index()  # same row order as src.data.temporal_partitions
order = arrival_date(dev).sort_values(kind="stable").index
cut = int(len(order) * 0.75)
past, future = dev.loc[order[:cut]], dev.loc[order[cut:]]

temporal_check = pd.DataFrame(
    {
        "random stratified hold-out (train → validation)": {
            "fit_rows": len(train),
            "eval_rows": len(val),
            "fit_cancel_rate": y_train.mean(),
            "eval_cancel_rate": y_val.mean(),
            **holdout_scores(make_lr_pipeline(), X_train, y_train, X_val, y_val),
        },
        f"time-ordered hold-out (arrivals from {arrival_date(future).min():%d %b %Y})": {
            "fit_rows": len(past),
            "eval_rows": len(future),
            "fit_cancel_rate": past[TARGET].mean(),
            "eval_cancel_rate": future[TARGET].mean(),
            **holdout_scores(make_lr_pipeline(), *split_xy(past), *split_xy(future)),
        },
    }
).T.astype({"fit_rows": int, "eval_rows": int})
save_table(temporal_check, "q1_temporal_check")
temporal_check

# %% [markdown]
# ### Potentially problematic predictors (training partition only)
#
# Cancellation rate among training rows where the condition holds, against all other
# training rows. The `decision` column is the rule encoded in `src/data.py`.

# %%
conditions = [
    ("reservation_status = 'Check-Out'", train["reservation_status"] == "Check-Out", "excluded: target-derived"),
    ("required_car_parking_spaces > 0", train["required_car_parking_spaces"] > 0, "excluded: post-booking"),
    ("assigned_room_type ≠ reserved_room_type", train["assigned_room_type"] != train["reserved_room_type"], "excluded: post-booking"),
    ("booking_changes > 0", train["booking_changes"] > 0, "excluded: post-booking"),
    ("deposit_type = 'Non Refund'", train["deposit_type"] == "Non Refund", "kept"),
    ("total_of_special_requests > 0", train["total_of_special_requests"] > 0, "kept"),
    ("previous_cancellations > 0", train["previous_cancellations"] > 0, "kept"),
    ("country = 'PRT' (the hotel's own country)", train["country"] == "PRT", "excluded: updated at check-in"),
    ("country is missing", train["country"].isna(), "excluded: updated at check-in"),
    ("agent is missing", train["agent"].isna(), "kept ('missing' level)"),
    ("company is present", train["company"].notna(), "kept"),
]
predictor_evidence = pd.DataFrame(
    [
        {
            "condition": name,
            "rows": int(mask.sum()),
            "cancel_rate_if_true": train.loc[mask, TARGET].mean(),
            "cancel_rate_otherwise": train.loc[~mask, TARGET].mean(),
            "decision": decision,
        }
        for name, mask, decision in conditions
    ]
).set_index("condition")
save_table(predictor_evidence, "q1_problematic_predictors", float_format="%.3f")
predictor_evidence

# %% [markdown]
# ## 1c. Leakage-safe preprocessing pipeline
#
# | Column group | Steps (all fitted inside the Pipeline) |
# |---|---|
# | Numeric (14) | median imputation → standardisation (`scale=True` only) |
# | Categorical (9) | constant imputation (`"missing"`) → one-hot encoding; levels seen fewer than 20 times in the fitting rows, and levels never seen, go to one `infrequent` level |
#
# `make_preprocessor(scale=True)` is used for scale-sensitive models (logistic regression,
# k-NN) and `make_preprocessor(scale=False)` for tree-based models. The Naive Bayes
# representation is chosen in Question 2.

# %%
from sklearn import set_config

set_config(display="diagram")
baseline = make_lr_pipeline().fit(X_train, y_train)
baseline

# %%
prep = baseline.named_steps["prep"]
onehot = prep.named_transformers_["cat"].named_steps["onehot"]
print(f"Columns after preprocessing: {prep.transform(X_train.head(1)).shape[1]} "
      f"({len(NUMERIC)} numeric + {len(onehot.get_feature_names_out())} one-hot)")
print(f"Tree variant (scale=False): {make_preprocessor(scale=False).fit(X_train).transform(X_train.head(1)).shape[1]} columns")

rows = []
for j, col in enumerate(CATEGORICAL):
    infrequent = onehot.infrequent_categories_[j]
    n_infrequent = 0 if infrequent is None else len(infrequent)
    seen = set(X_train[col].dropna())
    unseen_val = ~X_val[col].dropna().isin(seen)
    rows.append(
        {
            "column": col,
            "levels_in_train": len(seen),
            "levels_kept": len(onehot.categories_[j]) - n_infrequent,
            "levels_merged_infrequent": n_infrequent,
            "train_rows_missing": int(X_train[col].isna().sum()),
            "val_rows_with_unseen_level": int(unseen_val.sum()),
        }
    )
category_handling = pd.DataFrame(rows).set_index("column")
save_table(category_handling, "q1_category_handling")
print(f"Minimum frequency for a level to keep its own column: {MIN_CATEGORY_FREQUENCY}")
category_handling

# %% [markdown]
# ### Pipeline checks
#
# 1. The fitted statistics equal training-only statistics (and differ from statistics
#    computed on train + validation).
# 2. Missing numeric values and never-seen categories in new rows are handled without error.

# %%
imputer = prep.named_transformers_["num"].named_steps["impute"]
scaler = prep.named_transformers_["num"].named_steps["scale"]
pooled = pd.concat([X_train, X_val])[NUMERIC]

stat_check = pd.DataFrame(
    {
        "mean_used_by_pipeline": scaler.mean_,
        "mean_train_only": X_train[NUMERIC].mean().to_numpy(),
        "mean_train_plus_val": pooled.mean().to_numpy(),
    },
    index=NUMERIC,
)
assert np.allclose(stat_check["mean_used_by_pipeline"], stat_check["mean_train_only"])
assert np.allclose(imputer.statistics_, X_train[NUMERIC].median().to_numpy())
save_table(stat_check.loc[["lead_time", "adr", "stays_in_week_nights"]], "q1_train_only_statistics")
stat_check.loc[["lead_time", "adr", "stays_in_week_nights"]]

# %%
rng = np.random.default_rng(SEED)
X_stress = X_val.copy()
X_stress[NUMERIC] = X_stress[NUMERIC].astype(float).mask(rng.random((len(X_stress), len(NUMERIC))) < 0.10)
X_stress.loc[X_stress.index[:100], "market_segment"] = "NEVER_SEEN"
X_stress.loc[X_stress.index[:100], "agent"] = np.nan

Z_stress = prep.transform(X_stress)
assert Z_stress.shape == (len(X_val), prep.transform(X_val.head(1)).shape[1])
assert not np.isnan(Z_stress).any()
print(f"Numeric cells set to NaN: {int(X_stress[NUMERIC].isna().sum().sum()):,}; rows given a never-seen market segment: 100")
print("Transformed without error; no NaN in the output; predictions:", baseline.predict(X_stress)[:10])

# %% [markdown]
# ## 1d. Controlled leakage demonstration
#
# The same logistic-regression model is evaluated under one valid procedure and five
# **deliberately invalid** ones. The invalid procedures exist only in this section and are
# never used elsewhere in the study.
#
# | Label | Procedure | What reaches the model that should not |
# |---|---|---|
# | VALID | Preprocessing inside the Pipeline, features known at booking time | – |
# | INVALID-1 | Adds `reservation_status` | a column that records the outcome |
# | INVALID-2 | Adds the three post-booking columns | values written after the booking was made |
# | INVALID-3 | Imputation, scaling and encoding fitted on all training rows **before** cross-validation | statistics of the held-out fold (no labels) |
# | VALID-TE | Mean target encoding of `agent` and `company` fitted **inside** the Pipeline | – (reference for INVALID-4) |
# | INVALID-4 | The same target encoding fitted on all training rows **before** cross-validation | labels of the held-out fold |
# | INVALID-5 | Adds `country` | a field that is corrected at check-in, i.e. only for guests who arrive |
#
# Each row reports 5-fold stratified cross-validation on the training partition and the
# score on the validation partition.

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc"}


def cv_scores(model, X, y) -> dict:
    res = cross_validate(model, X, y, cv=cv, scoring=SCORING)
    return {
        "cv_macro_f1": res["test_macro_f1"].mean(),
        "cv_macro_f1_std": res["test_macro_f1"].std(ddof=1),
        "cv_roc_auc": res["test_roc_auc"].mean(),
        "cv_roc_auc_std": res["test_roc_auc"].std(ddof=1),
    }


def val_scores(model, X_fit, X_eval) -> dict:
    s = holdout_scores(model, X_fit, y_train, X_eval, y_val)
    return {"val_macro_f1": s["macro_f1"], "val_roc_auc": s["roc_auc"]}


results = {}

# VALID ------------------------------------------------------------------------------
results["VALID"] = cv_scores(make_lr_pipeline(), X_train, y_train) | val_scores(make_lr_pipeline(), X_train, X_val)

# INVALID-1: target-derived feature ---------------------------------------------------
cat_1 = CATEGORICAL + ["reservation_status"]
cols_1 = NUMERIC + cat_1
results["INVALID-1 target-derived feature"] = cv_scores(
    make_lr_pipeline(categorical=cat_1), train[cols_1], y_train
) | val_scores(make_lr_pipeline(categorical=cat_1), train[cols_1], val[cols_1])

# INVALID-2: post-booking features ----------------------------------------------------
num_2 = NUMERIC + ["booking_changes", "required_car_parking_spaces"]
cat_2 = CATEGORICAL + ["assigned_room_type"]
cols_2 = num_2 + cat_2
results["INVALID-2 post-booking features"] = cv_scores(
    make_lr_pipeline(numeric=num_2, categorical=cat_2), train[cols_2], y_train
) | val_scores(make_lr_pipeline(numeric=num_2, categorical=cat_2), train[cols_2], val[cols_2])

# INVALID-3: preprocessing fitted on all training rows before CV ----------------------
prep_all = make_preprocessor().fit(X_train)
Z_train, Z_val = prep_all.transform(X_train), prep_all.transform(X_val)
plain_lr = LogisticRegression(max_iter=2000, random_state=SEED)
results["INVALID-3 preprocessing before CV"] = cv_scores(plain_lr, Z_train, y_train) | val_scores(plain_lr, Z_train, Z_val)

# VALID-TE / INVALID-4: target encoding inside the pipeline vs before CV --------------
HIGH_CARD = ["agent", "company"]
LOW_CARD = [c for c in CATEGORICAL if c not in HIGH_CARD]
TE_COLS = [f"te_{c}" for c in HIGH_CARD]


def te_pipeline(te_step, te_columns) -> Pipeline:
    base = make_preprocessor(categorical=LOW_CARD)
    prep_te = ColumnTransformer(base.transformers + [("te", te_step, te_columns)], remainder="drop")
    return Pipeline([("prep", prep_te), ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])


results["VALID-TE target encoding in pipeline"] = cv_scores(
    te_pipeline(MeanTargetEncoder(), HIGH_CARD), X_train, y_train
) | val_scores(te_pipeline(MeanTargetEncoder(), HIGH_CARD), X_train, X_val)

encoder_all = MeanTargetEncoder().fit(X_train[HIGH_CARD], y_train)  # sees every training label
X_train_te = X_train.assign(**dict(zip(TE_COLS, encoder_all.transform(X_train[HIGH_CARD]).T)))
X_val_te = X_val.assign(**dict(zip(TE_COLS, encoder_all.transform(X_val[HIGH_CARD]).T)))
results["INVALID-4 target encoding before CV"] = cv_scores(
    te_pipeline("passthrough", TE_COLS), X_train_te, y_train
) | val_scores(te_pipeline("passthrough", TE_COLS), X_train_te, X_val_te)

# INVALID-5: a field that is updated at check-in ---------------------------------------
cat_5 = CATEGORICAL + UPDATED_AT_CHECK_IN
cols_5 = NUMERIC + cat_5
results["INVALID-5 field updated at check-in"] = cv_scores(
    make_lr_pipeline(categorical=cat_5), train[cols_5], y_train
) | val_scores(make_lr_pipeline(categorical=cat_5), train[cols_5], val[cols_5])

leakage = pd.DataFrame(results).T
leakage["cv_minus_val_macro_f1"] = leakage["cv_macro_f1"] - leakage["val_macro_f1"]
leakage.index.name = "procedure"
save_table(leakage, "q1_leakage_demo")
leakage

# %%
fig, ax = plt.subplots(figsize=(7.2, 4.1))
labels = list(leakage.index)[::-1]
for i, name in enumerate(labels):
    row = leakage.loc[name]
    color = BLUE if name.startswith("VALID") else ORANGE
    ax.errorbar(row["cv_macro_f1"], i, xerr=row["cv_macro_f1_std"], fmt="o", color=color, ecolor=color, elinewidth=2, capsize=0,
                markeredgecolor=SURFACE, markeredgewidth=1.5, markersize=9, zorder=3)
    ax.plot(row["val_macro_f1"], i - 0.22, marker="D", markersize=6, markerfacecolor=SURFACE, markeredgecolor=TEXT, markeredgewidth=1.3, linestyle="none", zorder=4)
    ax.annotate(f"{row['cv_macro_f1']:.3f}", (row["cv_macro_f1"], i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=TEXT_MUTED)
ax.set_yticks(range(len(labels)), labels)
ax.set_ylim(-0.7, len(labels) - 0.3)
# x-range from the data: every CV interval and validation marker sits inside the axes.
x_low = min((leakage["cv_macro_f1"] - leakage["cv_macro_f1_std"]).min(), leakage["val_macro_f1"].min())
x_high = max((leakage["cv_macro_f1"] + leakage["cv_macro_f1_std"]).max(), leakage["val_macro_f1"].max())
x_pad = 0.04 * (x_high - x_low)
ax.set_xlim(x_low - x_pad, x_high + x_pad)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Macro-F1")
ax.set_title("Leakage demonstration (logistic regression, seven procedures)")
ax.legend(
    handles=[
        Line2D([], [], marker="o", color=BLUE, linestyle="none", markersize=8, label="valid: 5-fold CV mean ± std"),
        Line2D([], [], marker="o", color=ORANGE, linestyle="none", markersize=8, label="deliberately invalid: 5-fold CV mean ± std"),
        Line2D([], [], marker="D", markerfacecolor=SURFACE, markeredgecolor=TEXT, linestyle="none", markersize=6, label="validation partition"),
    ],
    loc="lower right",
)
save_fig(fig, "q1_leakage_demo")
plt.show()

# %% [markdown]
# ## 1e. Audit table, protocol diagram and protocol checks
#
# The dataset audit table is `tables/q1_audit_table` (section 1a). The diagram below is
# drawn from the actual partition sizes.

# %%
sizes = part.value_counts()


def box(ax, xy, wh, text, face=SURFACE, edge=GRID, weight="normal", size=8.5):
    patch = FancyBboxPatch(xy, *wh, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor=face, edgecolor=edge, linewidth=1.2)
    ax.add_patch(patch)
    ax.text(xy[0] + wh[0] / 2, xy[1] + wh[1] / 2, text, ha="center", va="center", fontsize=size, color=TEXT, fontweight=weight, linespacing=1.35)


def arrow(ax, start, end, style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=11, color=TEXT_MUTED, linewidth=1.2, shrinkA=2, shrinkB=2))


def tint(color: str, alpha: float = 0.14):
    from matplotlib.colors import to_rgb

    surface, rgb = np.array(to_rgb(SURFACE)), np.array(to_rgb(color))
    return tuple(surface * (1 - alpha) + rgb * alpha)


fig, ax = plt.subplots(figsize=(10.5, 7.6))
ax.set_xlim(0, 12)
ax.set_ylim(0, 9.6)
ax.axis("off")

W = 3.4  # width of every column box
COLS = {"train": (0.3, BLUE), "val": (4.3, AQUA), "test": (8.3, ORANGE)}
TITLES = {"train": "Training", "val": "Validation", "test": "Test"}

# Row 1: data flow before the split
top = [
    (0.3, f"Published data\n{len(raw):,} bookings"),
    (4.3, f"Resort Hotel only\n{len(resort):,} bookings"),
    (8.3, f"Fixed cleaning rules\n(duplicates, invalid rows)\n{len(df):,} bookings"),
]
for x, text in top:
    box(ax, (x, 8.3), (W, 1.1), text)
arrow(ax, (0.3 + W, 8.85), (4.3, 8.85))
arrow(ax, (4.3 + W, 8.85), (8.3, 8.85))

# Row 2: the split
box(ax, (0.3, 7.0), (11.4, 0.7), f"Stratified split 60 / 20 / 20 with random_state = {SEED}, made before any transformation is fitted", weight="bold", size=9)
arrow(ax, (10.0, 8.3), (10.0, 7.7))

# Row 3: partitions
for name, (x, color) in COLS.items():
    box(ax, (x, 5.4), (W, 1.0), f"{TITLES[name]} partition\n{sizes[name]:,} bookings", face=tint(color), edge=color, weight="bold", size=9.5)
    arrow(ax, (x + W / 2, 7.0), (x + W / 2, 6.4))

# Row 4: what happens inside each partition
uses = {
    "train": "5-fold stratified cross-validation\nimpute → scale → encode → model,\nre-fitted on the training folds\n→ hyperparameter selection",
    "val": "Tuned models (re-fitted on all\ntraining rows) are compared:\nmetrics, error analysis,\nrobustness, paired bootstrap",
    "test": "Not read during development:\nno tuning, no model choice,\nno error inspection",
}
for name, (x, _) in COLS.items():
    box(ax, (x, 2.9), (W, 1.9), uses[name])
    arrow(ax, (x + W / 2, 5.4), (x + W / 2, 4.8))
arrow(ax, (0.3 + W, 3.85), (4.3, 3.85))

# Row 5: freeze, then the single test evaluation
box(ax, (4.3, 0.6), (W, 1.5), "Freeze hyperparameters and\nthe model-selection rule\n(Question 5d)", weight="bold")
box(ax, (8.3, 0.6), (W, 1.5), "One final evaluation of all\nfrozen candidates\n(Question 5e)", face=tint(ORANGE), edge=ORANGE, weight="bold")
arrow(ax, (4.3 + W / 2, 2.9), (4.3 + W / 2, 2.1))
arrow(ax, (8.3 + W / 2, 2.9), (8.3 + W / 2, 2.1))
arrow(ax, (4.3 + W, 1.35), (8.3, 1.35))

save_fig(fig, "q1_protocol_diagram")
plt.show()

# %% [markdown]
# ### Variables named in the data publishers' caution (training partition only)
#
# The article that publishes the data warns that some fields are updated at check-in or
# during the stay, so their recorded value can depend on whether the guest arrived:
# nationality (`country`, excluded) and the number of persons, the length of stay and the
# meal plan (`CAUTIONED`, kept). The table gives 5-fold CV scores on the training partition
# for two reference models (logistic regression; a 100-tree random forest with default
# settings) with the study's features, without the cautioned features, and with `country`
# added back. Saved as `q1_cautioned_ablation`.

# %%
def reference_models(numeric, categorical):
    return {
        "logistic regression": make_lr_pipeline(numeric=numeric, categorical=categorical),
        "random forest (100 trees)": Pipeline(
            [
                ("prep", make_preprocessor(scale=False, numeric=numeric, categorical=categorical)),
                ("clf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)),
            ]
        ),
    }


FEATURE_SETS = {
    "study features": (NUMERIC, CATEGORICAL),
    "without the cautioned features": (
        [c for c in NUMERIC if c not in CAUTIONED],
        [c for c in CATEGORICAL if c not in CAUTIONED],
    ),
    "with country added (INVALID)": (NUMERIC, CATEGORICAL + UPDATED_AT_CHECK_IN),
}
rows = []
for set_name, (numeric, categorical) in FEATURE_SETS.items():
    for model_name, model in reference_models(numeric, categorical).items():
        scores = cv_scores(model, train[numeric + categorical], y_train)
        rows.append({"feature_set": set_name, "model": model_name, "n_features": len(numeric) + len(categorical), **scores})
cautioned_ablation = pd.DataFrame(rows).set_index(["feature_set", "model"])
save_table(cautioned_ablation, "q1_cautioned_ablation")
cautioned_ablation

# %% [markdown]
# ### Protocol check: what happens if exact duplicates are not removed
#
# The rows below are the development rows **before** de-duplication (copies of test rows
# are left out; the test rows are only hashed for this comparison, and no model is fitted
# or scored on them). They are split 75 / 25 at random
# and each hold-out row is marked as a *twin* if an identical row is in the fitting part.

# %%
no_dedup, _ = clean_hotels(raw, drop_duplicates=False)
key_cols = list(df.columns)


def row_keys(frame: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(frame[key_cols], index=False).to_numpy()


test_keys = set(row_keys(df[part == "test"]))
dev_with_dups = no_dedup[~pd.Series(row_keys(no_dedup), index=no_dedup.index).isin(test_keys)]
fit_part, eval_part = train_test_split(dev_with_dups, test_size=0.25, stratify=dev_with_dups[TARGET], random_state=SEED)
is_twin = np.isin(row_keys(eval_part), row_keys(fit_part))
print(f"Development rows with duplicates kept: {len(dev_with_dups):,} (cancellation rate {dev_with_dups[TARGET].mean():.3f})")
print(f"Hold-out rows with an identical twin in the fitting part: {is_twin.sum():,} of {len(eval_part):,} ({is_twin.mean():.1%})")
dev_dup = dev_with_dups.duplicated(keep=False)
print(f"Development rows in a group of identical rows: {dev_dup.sum():,}; cancellation rate inside such groups "
      f"{dev_with_dups.loc[dev_dup, TARGET].mean():.3f}, in all other development rows {dev_with_dups.loc[~dev_dup, TARGET].mean():.3f}")

memorisers = {
    "Logistic regression": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
    "1-nearest neighbour": lambda: KNeighborsClassifier(n_neighbors=1),
}
rows = []
y_eval = eval_part[TARGET].to_numpy()
for name, make_clf in memorisers.items():
    with_dups = Pipeline([("prep", make_preprocessor()), ("clf", make_clf())]).fit(*split_xy(fit_part))
    pred = with_dups.predict(eval_part[FEATURES])
    clean = Pipeline([("prep", make_preprocessor()), ("clf", make_clf())]).fit(X_train, y_train)
    rows.append(
        {
            "model": name,
            "dups kept: macro-F1, all hold-out rows": f1_score(y_eval, pred, average="macro"),
            "dups kept: accuracy on twins": accuracy_score(y_eval[is_twin], pred[is_twin]),
            "dups kept: macro-F1, rows without a twin": f1_score(y_eval[~is_twin], pred[~is_twin], average="macro"),
            "de-duplicated: macro-F1 (train → validation)": f1_score(y_val, clean.predict(X_val), average="macro"),
        }
    )
duplicate_check = pd.DataFrame(rows).set_index("model")
save_table(duplicate_check, "q1_duplicate_check")
duplicate_check.T

# %% [markdown]
# ## Computing environment
#
# Hardware and software of the runtime that produced every result (`tables/environment.json`).

# %%
from src.env_info import collect

environment = collect()
save_json(environment, "environment")
environment

# %% [markdown]
# ## Files written by this notebook

# %%
from src.config import DATA_PROCESSED, FIGURES, ROOT, TABLES

for folder, pattern in ((DATA_PROCESSED, "hotel_split.csv"), (TABLES, "q1_*.csv"), (FIGURES, "q1_*.pdf")):
    for path in sorted(folder.glob(pattern)):
        print(path.relative_to(ROOT))

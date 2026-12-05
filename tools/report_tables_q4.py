"""LaTeX tables for the Question 4 parts of the report.

Reads tables/q4_*.csv and writes report/generated/q4_*.tex.

    python tools/report_tables_q4.py        (run from the project root)

Run it again after notebook 04 has been re-executed: the timing columns of
q4_summary change from run to run.
"""

from __future__ import annotations

import pandas as pd

from report_common import esc, fmt, pm, read_csv, write_tabular

MODEL_ORDER = ["Logistic Regression (Q2 reference)", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]
TREE_MODELS = MODEL_ORDER[1:]


def model_tex(name: str) -> str:
    return esc(name).replace("k-NN", "$k$-NN").replace("(Q2 reference)", "(reference)")


def tt(text) -> str:
    return r"\texttt{" + esc(text) + "}"


def f3(value) -> str:
    return fmt(float(value), 3)


def pct(share, digits: int = 1) -> str:
    return "--" if pd.isna(share) else f"{100 * float(share):.{digits}f}"


def sig2(value: float) -> str:
    """Two significant digits, for wall-clock times."""
    value = float(value)
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def add_group_spacing(path, first_cell_non_empty_starts_group: bool = True) -> None:
    """Insert \\addlinespace before each row whose first cell starts a new group."""
    out, in_body = [], False
    for line in path.read_text().split("\n"):
        if line.startswith("\\midrule"):
            in_body = True
            out.append(line)
            continue
        is_row = in_body and "&" in line
        if is_row and not line.startswith(" &") and out and "&" in out[-1]:
            out.append("\\addlinespace")
        out.append(line)
    path.write_text("\n".join(out))


# ---------------------------------------------------------------------- 4a
def comparison() -> None:
    """CV and validation scores, cancelled-class recall and single-core cost of every model."""
    cmp_ = read_csv("q4_model_comparison").set_index("model")
    per_class = read_csv("q4_per_class_metrics")
    canc = per_class[per_class["class"] == "canceled"].set_index("model")
    timing = read_csv("q4_timing").set_index("model")
    rows = []
    for name in MODEL_ORDER:
        c = cmp_.loc[name]
        rows.append(
            [
                model_tex(name),
                pm(c["cv_f1_macro_mean"], c["cv_f1_macro_std"]),
                pm(c["cv_accuracy_mean"], c["cv_accuracy_std"]),
                f3(c["val_f1_macro"]),
                f3(c["val_accuracy"]),
                f3(c["val_roc_auc"]),
                f3(c["val_pr_auc"]),
                f3(canc.loc[name, "recall"]),
                sig2(timing.loc[name, "train_time_s"]),
                sig2(timing.loc[name, "inference_ms_per_1000_rows"]),
            ]
        )
    path = write_tabular(
        "q4_comparison",
        ["Model", "Macro-F1", "Accuracy", "Macro-F1", "Accuracy", "ROC-AUC", "PR-AUC", "Recall", "Train (s)", "ms / 1{,}000"],
        rows,
        "l cc rrrrr rr",
    )
    top = (
        " & \\multicolumn{2}{c}{5-fold CV (training)} & \\multicolumn{5}{c}{Validation}"
        " & \\multicolumn{2}{c}{Single-core time} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}"
    )
    path.write_text(path.read_text().replace("\\toprule\n", "\\toprule\n" + top + "\n", 1))

def selected() -> None:
    """Selected value of every tuned hyperparameter and its position in the grid."""
    df = read_csv("q4_grid_positions", dtype=str)
    position = {
        "first": "first value",
        "last": "last numeric value",
        "interior": "interior",
        "categorical": "categorical",
        "lowest possible": "lowest possible",
        "unbounded": "no limit (\\texttt{None})",
    }
    rows, previous = [], None
    for _, r in df.iterrows():
        rows.append(
            [
                model_tex(r["model"]) if r["model"] != previous else "",
                tt(r["hyperparameter"]),
                tt("None" if r["selected"] == "none" else r["selected"]),
                esc(r["grid"]).replace("none", "None"),
                position[r["position_in_grid"]],
            ]
        )
        previous = r["model"]
    path = write_tabular(
        "q4_selected",
        ["Model", "Hyperparameter", "Selected", "Grid", "Position in grid"],
        rows,
        "l l l l l",
    )
    add_group_spacing(path)


# ---------------------------------------------------------------------- 4b
def decision_paths() -> None:
    df = read_csv("q4_tree_decision_paths")
    rows = []
    for _, r in df.iterrows():
        rule = esc(r["rule"]).replace(" AND ", " $\\wedge$ ").replace("!=", "$\\neq$")
        rule = rule.replace("\\textless{}=", "$\\leq$").replace("\\textgreater{}", "$>$")
        rows.append(
            [
                fmt(int(r["leaf"])),
                rule,
                pct(r["train_share"]),
                pct(r["train_cancel_rate"]),
                esc(r["predicted"]).replace("canceled", "cancelled"),
                fmt(int(r["val_rows"])),
                pct(r["val_cancel_rate"]),
            ]
        )
    write_tabular(
        "q4_paths",
        [
            "Leaf", "Rule from the root to the leaf", "Train share (\\%)", "Train cancelled (\\%)",
            "Prediction", "Val. rows", "Val. cancelled (\\%)",
        ],
        rows,
        "r l r r l r r",
    )


# ---------------------------------------------------------------------- 4c
def rf_max_features() -> None:
    df = read_csv("q4_rf_max_features_study")
    rows = [
        [
            fmt(int(r["max_features"])),
            f3(r["mean_single_tree_val_f1_macro"]),
            f3(r["mean_pairwise_tree_correlation"]),
            f3(r["oob_f1_macro"]),
            f3(r["val_f1_macro"]),
            fmt(int(round(r["mean_tree_leaves"]))),
        ]
        for _, r in df.iterrows()
    ]
    write_tabular(
        "q4_rf_max_features",
        [
            "\\texttt{max\\_features}", "Single tree (mean)", "Tree correlation",
            "Forest, out-of-bag", "Forest, validation", "Leaves per tree",
        ],
        rows,
        "r r r r r r",
    )




# ---------------------------------------------------------------------- 4d
def boosting_grid() -> None:
    df = read_csv("q4_boosting_cv_grid")
    steps = [c for c in df.columns if c not in ("model", "learning_rate")]
    rows, previous = [], None
    for _, r in df.iterrows():
        best = max(float(r[s]) for s in steps)
        cells = [f"\\textbf{{{f3(r[s])}}}" if float(r[s]) == best else f3(r[s]) for s in steps]
        rows.append(
            [model_tex(r["model"]) if r["model"] != previous else "", f"{float(r['learning_rate']):g}"] + cells
        )
        previous = r["model"]
    path = write_tabular(
        "q4_boosting_grid",
        ["Model", "Learning rate"] + [fmt(int(s)) for s in steps],
        rows,
        "l r " + "r" * len(steps),
    )
    top = f" & & \\multicolumn{{{len(steps)}}}{{c}}{{Number of estimators}} \\\\\n\\cmidrule(lr){{3-{2 + len(steps)}}}"
    path.write_text(path.read_text().replace("\\toprule\n", "\\toprule\n" + top + "\n", 1))
    add_group_spacing(path)




# ---------------------------------------------------------------------- 4e
def importance_cases() -> None:
    """Both misleading-importance experiments in one table: noise columns and a duplicated feature."""
    noise = read_csv("q4_importance_noise_features")
    dup = read_csv("q4_importance_duplicate_feature")
    labels = {"noise_numeric": "random numeric", "noise_category": "random category (100 levels)"}
    rows, previous = [], None
    for _, r in noise.iterrows():
        rows.append(
            [
                "Noise" if previous is None else "",
                esc(r["model"]) if r["model"] != previous else "",
                labels[r["feature"]],
                f"{f3(r['impurity_train'])} ({int(r['impurity_rank'])})",
                f3(r["permutation_train_mean"]),
                pm(r["permutation_val_mean"], r["permutation_val_std"]),
                "--",
            ]
        )
        previous = r["model"]
    first = True
    for _, r in dup.iterrows():
        column = "both shuffled together" if r["column"] == "both shuffled together" else tt(r["column"])
        if r["data"] == "original data":
            column += " (original data)"
        rows.append(
            [
                "Duplicate" if first else "",
                esc(r["model"]) if r["model"] != previous else "",
                column,
                f3(r["impurity_train"]),
                "--",
                pm(r["permutation_val_mean"], r["permutation_val_std"]),
                f3(r["val_f1_macro"]),
            ]
        )
        previous, first = r["model"], False
    path = write_tabular(
        "q4_importance_cases",
        ["Case", "Model", "Column", "Impurity (rank)", "Perm.\\ (train)", "Perm.\\ (validation)", "Val.\\ Macro-F1"],
        rows,
        "l l l r r r r",
    )
    out = []
    for line in path.read_text().split("\n"):
        if line.startswith("Duplicate"):
            out.append("\\midrule")
        out.append(line)
    path.write_text("\n".join(out))
    add_group_spacing(path)


def main() -> None:
    comparison()
    selected()
    decision_paths()
    rf_max_features()
    boosting_grid()
    importance_cases()
    print("Question 4 tables written to report/generated/")


if __name__ == "__main__":
    main()

"""LaTeX tables of the report for Question 5a-5c (candidates, robustness, bootstrap).

Reads ``tables/q5_*.csv`` and writes ``report/generated/q5_*.tex``.

    python tools/report_tables_q5.py        (run from the project root)

The multi-criteria selection (5d) and the final test evaluation (5e) have their
own script, ``tools/report_tables_final.py``.
"""

from __future__ import annotations

import pandas as pd

from report_common import GENERATED, esc, pm, read_csv, write_tabular
from src.models import DISPLAY_NAMES

# Candidates in the order of their mean CV Macro-F1; the dummy is the reference row.
ORDER = ["rf", "gb", "tree", "adaboost", "logreg", "knn", "nb"]
FAMILY = {
    "rf": "ensemble (bagging)",
    "gb": "ensemble (boosting)",
    "tree": "single tree",
    "adaboost": "ensemble (boosting)",
    "knn": "instance-based",
    "logreg": "linear, probabilistic",
    "nb": "probabilistic (generative)",
    "dummy": "reference",
}
METRIC_NAMES = {"f1_macro": "Macro-F1", "accuracy": "Accuracy", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def name(model: str) -> str:
    return esc(DISPLAY_NAMES[model]).replace("k-NN", "$k$-NN")


def num(value, digits: int = 3) -> str:
    """Fixed-digit number; a value that rounds to zero is written without a sign."""
    text = f"{float(value):.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def signed(value, digits: int = 3) -> str:
    """Number with an explicit sign, in math mode."""
    text = f"{float(value):+.{digits}f}"
    if float(text) == 0:
        text = text[1:]
    return f"${text}$"


def _signed_text(value, digits: int) -> str:
    """Signed number without a negative zero (e.g. -0.0000 is printed as 0.0000)."""
    text = f"{float(value):+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def _bound_text(value, digits: int) -> str:
    """Interval bound; a non-zero bound that would round to zero gets more decimals,
    so that a slightly negative bound is not printed as 0.0000."""
    value = float(value)
    for d in range(digits, digits + 4):
        text = f"{value:+.{d}f}"
        if value == 0 or float(text) != 0:
            return text[1:] if float(text) == 0 else text
    return _signed_text(value, digits)


def interval(low, high, digits: int = 3) -> str:
    return f"$[{_bound_text(low, digits)},\\ {_bound_text(high, digits)}]$"


def write_lines(table: str, lines: list[str]) -> None:
    (GENERATED / f"{table}.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ 5a
def cv_table() -> None:
    cv = read_csv("q5_cv_summary", index_col="model")
    val = read_csv("q5_validation_metrics", index_col="model")
    family = read_csv("q5_candidates", index_col="name")["family"]
    rows = []
    for model in ORDER + ["dummy"]:
        r = cv.loc[model]
        rows.append(
            [
                name(model),
                esc(FAMILY[model] if model == "dummy" else family[model]),
                pm(r["accuracy_mean"], r["accuracy_std"]),
                pm(r["f1_macro_mean"], r["f1_macro_std"]),
                pm(r["roc_auc_mean"], r["roc_auc_std"]),
                pm(r["pr_auc_mean"], r["pr_auc_std"]),
                num(val.loc[model, "f1_macro"]),
            ]
        )
    write_tabular(
        "q5_cv_summary",
        ["Model", "Family", "Accuracy", "Macro-F1", "ROC-AUC", "PR-AUC", "Val.\\ Macro-F1"],
        rows,
        "llccccc",
    )


def cv_paired_table() -> None:
    df = read_csv("q5_cv_paired_differences")
    best = df["best_model"].iloc[0]
    if best != "rf":
        raise RuntimeError(f"The text assumes Random Forest has the highest CV Macro-F1, found {best}.")
    wide = df.set_index(["other_model", "metric"])
    lines = [
        "\\begin{tabular}{lrrrrcrcrcrc}",
        "\\toprule",
        " & \\multicolumn{5}{c}{Macro-F1} & \\multicolumn{2}{c}{Accuracy} & \\multicolumn{2}{c}{ROC-AUC}"
        " & \\multicolumn{2}{c}{PR-AUC} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}",
        "Random Forest minus & mean & SD & min & max & folds & mean & folds & mean & folds & mean & folds \\\\",
        "\\midrule",
    ]
    for model in [m for m in ORDER if m != best]:
        f1 = wide.loc[(model, "f1_macro")]
        cells = [
            name(model),
            signed(f1["mean_difference"]),
            num(f1["std_difference"]),
            signed(f1["min_difference"]),
            signed(f1["max_difference"]),
            f"{int(f1['folds_best_ahead'])}/{int(f1['n_folds'])}",
        ]
        for metric in ("accuracy", "roc_auc", "pr_auc"):
            r = wide.loc[(model, metric)]
            cells += [signed(r["mean_difference"]), f"{int(r['folds_best_ahead'])}/{int(r['n_folds'])}"]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("q5_cv_paired", lines)


def checks_table() -> None:
    """Twin-free validation scores and the decision-threshold check side by side."""
    twin = read_csv("q5_twin_free_validation", index_col="model")
    thr = read_csv("q5_threshold_check", index_col="model")
    n_twin = int(twin["rows with a training twin: n_rows"].iloc[0])
    n_free = int(twin["twin-free rows: n_rows"].iloc[0])
    lines = [
        "\\begin{tabular}{l c cc r c c r}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Validation Macro-F1, default rule} & & \\multicolumn{3}{c}{Threshold chosen on out-of-fold training scores} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){6-8}",
        f"Model & all rows & twin rows ($n={n_twin}$) & twin-free ($n={n_free:,}$)".replace(",", "{,}")
        + " & & threshold & val.\\ Macro-F1 & gain \\\\",
        "\\midrule",
    ]
    for model in ORDER:
        t, h = twin.loc[model], thr.loc[model]
        lines.append(
            " & ".join(
                [
                    name(model),
                    num(t["all rows: macro_f1"]),
                    num(t["rows with a training twin: macro_f1"]),
                    num(t["twin-free rows: macro_f1"]),
                    "",
                    f"{float(h['threshold_max_oof_macro_f1']):.2f}",
                    num(h["val_macro_f1_at_threshold"]),
                    signed(h["val_gain_from_threshold"]),
                ]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("q5_checks", lines)


# ------------------------------------------------------------------ 5b
def _macro_f1_view(table: str) -> pd.DataFrame:
    df = read_csv(table, header=[0, 1], index_col=0)
    df.columns = pd.MultiIndex.from_tuples([(a, float(b)) for a, b in df.columns])
    return df


def robustness_table() -> None:
    missing = _macro_f1_view("q5_robustness_missing_macro_f1")
    noise = _macro_f1_view("q5_robustness_noise_macro_f1")
    scores = read_csv("q5_robustness_scores", header=[0, 1], index_col=0)
    miss_levels = [0.05, 0.1, 0.2, 0.4]
    noise_levels = [0.1, 0.25, 0.5, 1.0]
    lines = [
        "\\begin{tabular}{lr rrrr rr rrrr r}",
        "\\toprule",
        " & & \\multicolumn{6}{c}{Missing feature values (share of cells masked)}"
        " & \\multicolumn{5}{c}{Noise on numeric features (sd in training sd)} \\\\",
        "\\cmidrule(lr){3-8}\\cmidrule(lr){9-13}",
        "Model & Clean & 5\\% & 10\\% & 20\\% & 40\\% & drop at 40\\% & retained"
        " & 0.1 & 0.25 & 0.5 & 1.0 & retained \\\\",
        "\\midrule",
    ]
    for model in ORDER:
        cells = [name(model), num(missing.loc[model, ("macro_f1_mean", 0.0)])]
        cells += [num(missing.loc[model, ("macro_f1_mean", s)]) for s in miss_levels]
        cells += [
            f"{missing.loc[model, ('relative_drop_pct', 0.4)]:.1f}\\%",
            num(scores.loc[model, ("missing", "retained_skill")]),
        ]
        cells += [num(noise.loc[model, ("macro_f1_mean", s)]) for s in noise_levels]
        cells += [num(scores.loc[model, ("noise", "retained_skill")])]
        lines.append(" & ".join(cells) + " \\\\")
    dummy = missing.loc["dummy", ("macro_f1_mean", 0.0)]
    lines += [
        "\\midrule",
        f"{name('dummy')} & {num(dummy)} & \\multicolumn{{11}}{{l}}{{unchanged: its prediction does not use the features}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    write_lines("q5_robustness", lines)


def knockout_table(top: int = 8) -> None:
    df = read_csv("q5_robustness_feature_knockout", index_col="feature")
    df = df.sort_values("mean_drop", ascending=False).head(top)
    models = ["rf", "gb", "tree", "adaboost", "logreg", "knn", "nb"]
    rows = []
    for feature, r in df.iterrows():
        rows.append([f"\\texttt{{{esc(feature)}}}"] + [signed(r[m]) for m in models] + [signed(r["mean_drop"])])
    short = {"logreg": "LR", "nb": "NB", "knn": "$k$-NN", "tree": "Tree", "rf": "RF", "adaboost": "AdaBoost", "gb": "GB"}
    write_tabular(
        "q5_knockout",
        ["Feature set to missing"] + [short[m] for m in models] + ["Mean"],
        rows,
        "l" + "r" * (len(models) + 1),
    )


# ------------------------------------------------------------------ 5c
def bootstrap_main_table() -> None:
    df = read_csv("q5_bootstrap_main_pair")
    if set(df["model_a"]) != {"rf"} or set(df["model_b"]) != {"gb"}:
        raise RuntimeError("The text assumes the main pair is Random Forest vs Gradient Boosting.")
    source_names = {
        "validation predictions": "Validation",
        "out-of-fold predictions (training partition)": "Out-of-fold (training)",
    }
    rows = []
    for source, block in df.groupby("source", sort=False):
        n = f"{int(block['n_units'].iloc[0]):,}".replace(",", "{,}")
        for i, (_, r) in enumerate(block.iterrows()):
            share = 100 * float(r["share_a_ahead"])
            rows.append(
                [
                    f"{source_names[source]}, $n={n}$" if i == 0 else "",
                    METRIC_NAMES[r["metric"]],
                    num(r["observed_a"]),
                    num(r["observed_b"]),
                    signed(r["observed_difference"], 4),
                    interval(r["ci_low"], r["ci_high"], 4),
                    "yes" if bool(r["ci_excludes_zero"]) else "no",
                    "$<0.1$\\%" if 0 < share < 0.05 else f"{share:.1f}\\%",
                ]
            )
    n_resamples = int(df["n_resamples"].iloc[0])
    if n_resamples != 5000 or not df["sampling_unit"].str.startswith("one booking").all():
        raise RuntimeError("The caption states 5,000 resamples of single bookings; the table disagrees.")
    write_tabular(
        "q5_bootstrap_main",
        [
            "Predictions",
            "Metric",
            "RF",
            "GB",
            "RF $-$ GB",
            "95\\% interval",
            "Excludes 0",
            "RF ahead",
        ],
        rows,
        "llrrrccr",
    )


def bootstrap_pairwise_table() -> None:
    df = read_csv("q5_bootstrap_pairwise")
    df = df[df["metric"] == "f1_macro"].set_index(["model_a", "model_b"])
    short = {"rf": "RF", "gb": "GB", "adaboost": "AdaBoost", "tree": "Tree", "knn": "$k$-NN", "logreg": "LR", "nb": "NB"}
    rows = []
    for i, a in enumerate(ORDER[:-1]):
        cells = [name(a)]
        for j, b in enumerate(ORDER[1:], start=1):
            if j <= i:
                cells.append("")
                continue
            r = df.loc[(a, b)]
            star = "^{*}" if bool(r["ci_excludes_zero"]) else ""
            cells.append(f"${_signed_text(r['observed_difference'], 3)}{star}$")
        rows.append(cells)
    write_tabular(
        "q5_bootstrap_pairwise",
        ["Row minus column"] + [short[b] for b in ORDER[1:]],
        rows,
        "l" + "r" * (len(ORDER) - 1),
    )


def tree_rules_table(n_leaves: int = 5) -> None:
    """The largest leaves of the frozen tree that predict a cancellation, as readable rules."""
    rules = read_csv("q5_tree_rules")
    cancel = rules[rules["predicted_class"] == "canceled"].sort_values("train_rows", ascending=False)
    lines = [
        "\\begin{tabular}{p{11.2cm} r r}",
        "\\toprule",
        "Rule (path from the root) & Training rows & Cancelled \\\\",
        "\\midrule",
    ]
    for _, r in cancel.head(n_leaves).iterrows():
        rule = esc(r["rule"]).replace(" AND ", " $\\wedge$ ").replace("!=", "$\\neq$")
        lines.append(f"{rule} & {int(r['train_rows']):,} & {100 * float(r['train_cancel_rate']):.0f}\\% \\\\".replace(",", "{,}", 1) if int(r['train_rows']) >= 1000 else f"{rule} & {int(r['train_rows'])} & {100 * float(r['train_cancel_rate']):.0f}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("q5_tree_rules", lines)


def stability_bootstrap_table() -> None:
    df = read_csv("q5_stability_bootstrap", index_col="model")
    best = df["best_model"].iloc[0]
    lines = [
        "\\begin{tabular}{l c r c}",
        "\\toprule",
        f"Model & Later-period Macro-F1 & minus {name(best)} & 95\\% interval \\\\",
        "\\midrule",
    ]
    for model, r in df.iterrows():
        if model == best:
            lines.append(f"{name(model)} & {num(r['later_period_f1_macro'])} & -- & -- \\\\")
        else:
            lines.append(
                f"{name(model)} & {num(r['later_period_f1_macro'])} & {signed(r['difference_from_best'])} & {interval(r['ci_low'], r['ci_high'], 4)} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("q5_stability_bootstrap", lines)


def main() -> None:
    cv_table()
    cv_paired_table()
    checks_table()
    robustness_table()
    knockout_table()
    bootstrap_main_table()
    bootstrap_pairwise_table()
    tree_rules_table()
    stability_bootstrap_table()
    print("q5 tables written to report/generated/")


if __name__ == "__main__":
    main()

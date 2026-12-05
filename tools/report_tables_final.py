"""LaTeX tables for the time-ordered-split section, the multi-criteria selection (5d)
and the final test evaluation (5e).

Reads ``tables/alt_*.csv``, ``tables/q5_mcda_*.csv``, ``tables/q5_timing.csv``,
``tables/q5_frozen_candidates.json`` and writes ``report/generated/alt_*.tex`` and
``report/generated/final_*.tex``.

    python tools/report_tables_final.py        (run from the project root)

The tables of the final test evaluation (``report/generated/final_test_*.tex``) are
written only when the ``Q5e_final_test`` notebook (source ``notebooks/source/05b_final_test.py``) has been run, i.e. when
``tables/q5_final_test_metrics.csv`` and a completed ``tables/q5_final_test_run.json``
exist. That run took place once, on 4 December 2026; ``final_selection.tex`` now includes
these tables unconditionally.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from report_common import GENERATED, TABLES, esc, pm, read_csv, read_json
from src.models import DISPLAY_NAMES

ORDER = ["rf", "gb", "tree", "adaboost", "logreg", "knn", "nb"]  # by CV Macro-F1 (main study)
KEY = {v: k for k, v in DISPLAY_NAMES.items()}
CRITERIA = [
    "performance",
    "stability_over_time",
    "robustness_missing",
    "interpretability",
    "implementation_simplicity",
    "inference_cost",
    "training_cost",
]
CRITERION_NAMES = {
    "performance": "Predictive performance",
    "stability_over_time": "Stability over time",
    "robustness_missing": "Robustness to missing values",
    "interpretability": "Interpretability",
    "implementation_simplicity": "Implementation simplicity",
    "inference_cost": "Inference cost",
    "training_cost": "Training cost",
}
SHORT = {
    "performance": "Perf.",
    "stability_over_time": "Stab.",
    "robustness_missing": "Rob.",
    "interpretability": "Interp.",
    "implementation_simplicity": "Simpl.",
    "inference_cost": "Infer.",
    "training_cost": "Train.",
}
METRIC_NAMES = {"accuracy": "Accuracy", "f1_macro": "Macro-F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def name(model: str) -> str:
    """Display name of a model key (or of an already displayed name)."""
    text = DISPLAY_NAMES.get(model, model)
    return esc(text).replace("k-NN", "$k$-NN")


def num(value, digits: int = 3) -> str:
    text = f"{float(value):.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def signed(value, digits: int = 3) -> str:
    text = f"{float(value):+.{digits}f}"
    if float(text) == 0:
        text = text[1:]
    return f"${text}$"


def _bound_text(value, digits: int, sign: bool) -> str:
    """Interval bound; a non-zero bound that would round to zero gets more decimals, so
    that a slightly negative bound is not printed as 0.000 (same rule as in
    ``report_tables_q5.py``). A bound that is zero at the precision shown has no sign."""
    value = float(value)
    plus = "+" if sign else ""
    text = f"{value:{plus}.{digits}f}"
    for d in range(digits, digits + 4):
        candidate = f"{value:{plus}.{d}f}"
        if value == 0 or float(candidate) != 0:
            text = candidate
            break
    return text.lstrip("+-") if float(text) == 0 else text


def interval(low, high, digits: int = 3, sign: bool = False) -> str:
    return f"$[{_bound_text(low, digits, sign)},\\ {_bound_text(high, digits, sign)}]$"


def sig(value: float) -> str:
    """Measured time, rounded for display: no decimals from 10, one from 1, two below 1."""
    value = float(value)
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def write_lines(table: str, lines: list[str], out_dir: Path = GENERATED) -> None:
    (out_dir / f"{table}.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------- time-ordered split (notebook 06)
def alt_metrics_table() -> None:
    df = read_csv("alt_metrics_by_scheme")
    df["key"] = df["model"].map(KEY)
    wide = df.set_index(["key", "scheme"])
    lines = [
        "\\begin{tabular}{l ccc ccc rr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Stratified random split (main study)}"
        " & \\multicolumn{3}{c}{Time-ordered split} & \\multicolumn{2}{c}{Change on validation} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}",
        "Model & CV Macro-F1 & Val.\\ Macro-F1 & Val.\\ ROC-AUC & CV Macro-F1 & Val.\\ Macro-F1"
        " & Val.\\ ROC-AUC & Macro-F1 & ROC-AUC \\\\",
        "\\midrule",
    ]
    for model in ORDER + ["dummy"]:
        s, t = wide.loc[(model, "stratified")], wide.loc[(model, "temporal")]
        if model == "dummy":
            lines.append("\\midrule")
        lines.append(
            " & ".join(
                [
                    name(model),
                    pm(s["cv_f1_macro_mean"], s["cv_f1_macro_std"]),
                    num(s["val_f1_macro"]),
                    num(s["val_roc_auc"]),
                    pm(t["cv_f1_macro_mean"], t["cv_f1_macro_std"]),
                    num(t["val_f1_macro"]),
                    num(t["val_roc_auc"]),
                    signed(t["val_f1_macro"] - s["val_f1_macro"]),
                    signed(t["val_roc_auc"] - s["val_roc_auc"]),
                ]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("alt_metrics", lines)


def alt_ranks_table() -> None:
    df = read_csv("alt_rankings", header=[0, 1], index_col=0)
    ranks = df["rank"].astype(int)
    ranks.index = [KEY[m] for m in ranks.index]
    cols = ["stratified CV", "stratified validation", "temporal CV", "temporal validation"]
    corr = read_csv("alt_rank_correlations").set_index(["ranking_a", "ranking_b"])
    lines = [
        "\\begin{tabular}{l cc cc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Stratified random split} & \\multicolumn{2}{c}{Time-ordered split} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Model & CV & Validation & CV & Validation \\\\",
        "\\midrule",
    ]
    for model in ORDER:
        lines.append(" & ".join([name(model)] + [str(ranks.loc[model, c]) for c in cols]) + " \\\\")
    cv_val_main = corr.loc[("stratified CV", "stratified validation"), "spearman"]
    cv_val_time = corr.loc[("temporal CV", "temporal validation"), "spearman"]
    lines += [
        "\\midrule",
        "Spearman correlation, CV vs.\\ validation & \\multicolumn{2}{c}{"
        + signed(cv_val_main, 2)
        + "} & \\multicolumn{2}{c}{"
        + signed(cv_val_time, 2)
        + "} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    write_lines("alt_ranks", lines)


def alt_decomposition_table() -> None:
    dec = read_csv("alt_shift_decomposition")
    dec.index = dec["model"].map(KEY)
    thr = read_csv("alt_threshold_analysis")
    thr = thr[thr["scheme"] == "temporal"].copy()
    thr.index = thr["model"].map(KEY)
    frozen = read_csv("alt_frozen_vs_retuned")
    frozen.index = frozen["model"].map(KEY)
    lines = [
        "\\begin{tabular}{l c cccc c c}",
        "\\toprule",
        " & Main split & \\multicolumn{4}{c}{Time-ordered split: validation Macro-F1} & Predicted & ROC-AUC \\\\",
        "\\cmidrule(lr){3-6}",
        "Model & Macro-F1 & default & threshold from & best possible & main-study & positive rate & change \\\\",
        " & (default rule) & rule & training folds & threshold$^{\\dagger}$ & configuration & (actual: "
        + f"{100 * dec['temporal_val_cancel_rate'].iloc[0]:.1f}\\%)"
        + " & \\\\",
        "\\midrule",
    ]
    for model in ORDER:
        d, t, f = dec.loc[model], thr.loc[model], frozen.loc[model]
        lines.append(
            " & ".join(
                [
                    name(model),
                    num(d["val_f1_macro_stratified_default"]),
                    num(d["val_f1_macro_temporal_default"]),
                    num(d["val_f1_macro_temporal_oof_threshold"]),
                    num(t["val_f1_macro_at_best_threshold_diagnostic"]),
                    num(f["f1_macro_main_config"]),
                    f"{100 * d['temporal_val_predicted_positive_rate']:.1f}\\%",
                    signed(d["change_roc_auc"]),
                ]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("alt_decomposition", lines)


# --------------------------------------------------------- multi-criteria (5d)
def criteria_table() -> None:
    crit = read_csv("q5_mcda_criteria").set_index("criterion")
    how = {
        "performance": "mean Macro-F1 over the five CV folds (training partition)",
        "stability_over_time": "Macro-F1 on the later period, fitted on the earlier period",
        "robustness_missing": "mean validation Macro-F1 under 5--40\\% missing cells (ten seeds)",
        "interpretability": "rubric score 1--5 (Table~\\ref{tab:final-rubric})",
        "implementation_simplicity": "rubric score 1--5 (Table~\\ref{tab:final-rubric})",
        "inference_cost": "ms per 1{,}000 bookings, one core",
        "training_cost": "seconds on 20{,}373 bookings, one core",
    }
    norm = {
        "fixed scale, (score - 1) / 4": "fixed: $(s-1)/4$",
        "min-max of log10 across candidates, 1 = best": "min--max of $\\log_{10}$",
        "min-max across candidates, 1 = best": "min--max",
    }
    lines = [
        "\\begin{tabular}{l l p{6.2cm} l r}",
        "\\toprule",
        "Criterion & Basis & Quantity & Normalisation & Weight \\\\",
        "\\midrule",
    ]
    for c in CRITERIA:
        r = crit.loc[c]
        lines.append(
            " & ".join(
                [
                    CRITERION_NAMES[c],
                    esc(r["kind"]),
                    how[c] + ("" if bool(r["higher_is_better"]) else " (lower is better)"),
                    norm[r["normalisation"]],
                    f"{float(r['baseline_weight']):.2f}",
                ]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_criteria", lines)


def rubric_table() -> None:
    rub = read_csv("q5_mcda_rubric").set_index("model")
    lines = [
        "\\begin{tabular}{l c p{6.0cm} c p{5.6cm}}",
        "\\toprule",
        "Model & Interp. & Reason & Simpl. & Reason \\\\",
        "\\midrule",
    ]
    for model in ORDER:
        r = rub.loc[model]
        lines.append(
            " & ".join(
                [
                    name(model),
                    str(int(r["interpretability"])),
                    esc(r["interpretability_reason"]),
                    str(int(r["implementation_simplicity"])),
                    esc(r["implementation_simplicity_reason"]),
                ]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_rubric", lines)


def scores_table() -> None:
    raw = read_csv("q5_mcda_raw").set_index("model")
    scores = read_csv("q5_mcda_scores").set_index("model")
    lines = [
        "\\begin{tabular}{l ccc cc cc cc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Measured quality (Macro-F1 scale)} & \\multicolumn{2}{c}{Judged (1--5)}"
        " & \\multicolumn{2}{c}{Measured cost, one core} & & \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        "Model & CV & later period & missing values & Interp. & Simpl. & ms/1{,}000 & train (s)"
        " & Score & Rank \\\\",
        "\\midrule",
    ]
    for model in scores.sort_values("rank").index:
        r, s_ = raw.loc[model], scores.loc[model]
        cells = [
            name(model),
            num(r["performance"]),
            num(r["stability_over_time"]),
            num(r["robustness_missing"]),
            str(int(r["interpretability"])),
            str(int(r["implementation_simplicity"])),
            sig(r["inference_cost"]),
            sig(r["training_cost"]),
            num(s_["weighted_score"]),
            str(int(s_["rank"])),
        ]
        if int(s_["rank"]) == 1:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_scores", lines)

    # contribution of every criterion to the weighted score (weight x normalised value)
    lines = [
        "\\begin{tabular}{l " + "r" * len(CRITERIA) + " r}",
        "\\toprule",
        "Model & " + " & ".join(SHORT[c] for c in CRITERIA) + " & Score \\\\",
        "\\midrule",
        "Weight & " + " & ".join(f"{float(read_csv('q5_mcda_criteria').set_index('criterion').loc[c, 'baseline_weight']):.2f}" for c in CRITERIA) + " & 1.00 \\\\",
        "\\midrule",
    ]
    for model in scores.sort_values("rank").index:
        s_ = scores.loc[model]
        lines.append(
            " & ".join([name(model)] + [num(s_[f"contribution_{c}"]) for c in CRITERIA] + [num(s_["weighted_score"])])
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_contributions", lines)


def profiles_table() -> None:
    weights = read_csv("q5_mcda_weights").set_index("criterion")
    prof = read_csv("q5_mcda_profiles").set_index("profile")
    lines = [
        "\\begin{tabular}{l " + "c" * len(CRITERIA) + " l l r c c}",
        "\\toprule",
        " & \\multicolumn{" + str(len(CRITERIA)) + "}{c}{Weights} & & & & \\multicolumn{2}{c}{Rank of} \\\\",
        "\\cmidrule(lr){2-" + str(len(CRITERIA) + 1) + "}\\cmidrule(lr){" + str(len(CRITERIA) + 5) + "-" + str(len(CRITERIA) + 6) + "}",
        "Profile & " + " & ".join(SHORT[c] for c in CRITERIA) + " & Winner & Runner-up & Margin & Tree & RF \\\\",
        "\\midrule",
    ]
    for profile in prof.index:
        r = prof.loc[profile]
        scores = r[[f"score_{m}" for m in ORDER]].astype(float)
        rf_rank = int((scores > float(r["score_rf"])).sum()) + 1
        lines.append(
            " & ".join(
                [esc(profile[0].upper() + profile[1:])]
                + [f"{float(weights.loc[c, profile]):.2f}" for c in CRITERIA]
                + [name(r["winner"]), name(r["runner_up"]), num(r["margin"]), str(int(r["rank_of_baseline_winner"])), str(rf_rank)]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_profiles", lines)


def one_at_a_time_table() -> None:
    df = read_csv("q5_mcda_one_at_a_time_summary").set_index("criterion")

    def change(weight, winner) -> str:
        if pd.isna(weight):
            return "none"
        return f"{float(weight):.2f} ({name(winner)})"

    lines = [
        "\\begin{tabular}{l c c l l}",
        "\\toprule",
        " & Baseline & Weights at which & \\multicolumn{2}{c}{Nearest weight with another winner} \\\\",
        "\\cmidrule(lr){4-5}",
        "Criterion & weight & the tree stays first & below the baseline & above the baseline \\\\",
        "\\midrule",
    ]
    for c in CRITERIA:
        r = df.loc[c]
        lines.append(
            " & ".join(
                [
                    CRITERION_NAMES[c],
                    f"{float(r['baseline_weight']):.2f}",
                    f"{float(r['lowest_weight_baseline_winner_wins']):.2f}--"
                    f"{float(r['highest_weight_baseline_winner_wins']):.2f}",
                    change(r["nearest_change_below"], r["winner_below"]),
                    change(r["nearest_change_above"], r["winner_above"]),
                ]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_one_at_a_time", lines)


def definitions_table() -> None:
    df = read_csv("q5_mcda_definition_sensitivity")
    norms = list(dict.fromkeys(df["normalisation"]))
    wide = df.set_index(["criterion", "definition", "normalisation"])
    norm_names = {
        "measured min-max, rubric fixed 1-5": "baseline",
        "min-max for every criterion": "min--max, also rubric",
        "rank": "ranks",
        "ratio to best": "ratio to best",
    }
    lines = [
        "\\begin{tabular}{l l " + "l" * len(norms) + "}",
        "\\toprule",
        " & & \\multicolumn{" + str(len(norms)) + "}{c}{Normalisation of the criteria} \\\\",
        "\\cmidrule(lr){3-" + str(len(norms) + 2) + "}",
        "Criterion & Definition & " + " & ".join(norm_names.get(n, esc(n)) for n in norms) + " \\\\",
        "\\midrule",
    ]
    previous = None
    for (criterion, definition) in dict.fromkeys(zip(df["criterion"], df["definition"])):
        if previous is not None and criterion != previous:
            lines.append("\\midrule")
        label = "All (baseline)" if criterion == "(baseline)" else CRITERION_NAMES[criterion].replace(" to missing values", "")
        cells = ["" if criterion == previous else label, esc(definition)]
        previous = criterion
        for n in norms:
            r = wide.loc[(criterion, definition, n)]
            cell = f"{name(r['winner'])} ({num(r['margin'], 2)})"
            cells.append(f"\\textbf{{{cell}}}" if bool(r["winner_changed"]) else cell)
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_definitions", lines)


def candidate_sets_table() -> None:
    df = read_csv("q5_mcda_candidate_sets").set_index("model")
    lines = [
        "\\begin{tabular}{l rrr rr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{All admissible subsets} & \\multicolumn{2}{c}{Subsets of four} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
        "Model & containing it & won & share won & containing it & won \\\\",
        "\\midrule",
    ]
    for model in ORDER:
        r = df.loc[model]
        lines.append(
            " & ".join(
                [
                    name(model),
                    str(int(r["subsets_containing_model"])),
                    str(int(r["wins"])),
                    f"{100 * float(r['share_of_containing_subsets_won']):.0f}\\%",
                    str(int(r["size4_subsets_containing_model"])),
                    str(int(r["size4_wins"])),
                ]
            )
            + " \\\\"
        )
    total = df.loc["(all admissible subsets)"]
    lines += [
        "\\midrule",
        f"All subsets & {int(total['subsets_containing_model'])} & & & {int(total['size4_subsets_containing_model'])} & \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    write_lines("final_candidate_sets", lines)


# ------------------------------------------------------ final test evaluation (5e)
def final_test_tables(src: Path = TABLES, out_dir: Path = GENERATED, prefix: str = "q5_final_test_") -> bool:
    """Write report tables of the final evaluation; return False if it has not been run."""
    run_path, metrics_path = src / f"{prefix}run.json", src / f"{prefix}metrics.csv"
    if not (run_path.exists() and metrics_path.exists()):
        return False
    run = json.loads(run_path.read_text())
    if "completed_at" not in run:
        return False

    def load(table: str, **kwargs) -> pd.DataFrame:
        return pd.read_csv(src / f"{prefix}{table}.csv", **kwargs)

    metrics = load("metrics", index_col=[0, 1])
    intervals = load("intervals", index_col=[0, 1, 2])
    paired = load("paired_vs_selected", index_col=[0, 1, 2])
    general = load("generalisation", index_col=[0, 1])
    partitions = load("partitions", index_col=0)
    selected = run["selected_model"]
    models = [m for m in ORDER if m in metrics.loc["primary"].index] + ["dummy"]

    def mark(model: str) -> str:
        return name(model) + ("$^{\\ast}$" if model == selected else "")

    # headline metrics, primary fit, with bootstrap intervals
    lines = [
        "\\begin{tabular}{l cc cc cc cc}",
        "\\toprule",
        "Model & Accuracy & 95\\% interval & Macro-F1 & 95\\% interval & ROC-AUC & 95\\% interval"
        " & PR-AUC & 95\\% interval \\\\",
        "\\midrule",
    ]
    for model in models:
        if model == "dummy":
            lines.append("\\midrule")
        cells = [mark(model)]
        for metric in METRIC_NAMES:
            r = intervals.loc[("primary", model, metric)]
            cells += [num(r["observed"]), interval(r["ci_low"], r["ci_high"])]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_test_metrics", lines, out_dir)

    # per-class precision / recall / F1, primary fit
    lines = [
        "\\begin{tabular}{l ccc ccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Not cancelled} & \\multicolumn{3}{c}{Cancelled} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Model & Precision & Recall & F1 & Precision & Recall & F1 \\\\",
        "\\midrule",
    ]
    for model in models:
        if model == "dummy":
            lines.append("\\midrule")
        r = metrics.loc[("primary", model)]
        lines.append(
            " & ".join(
                [mark(model)]
                + [num(r[f"{m}_{k}"]) for k in (0, 1) for m in ("precision", "recall", "f1")]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_test_per_class", lines, out_dir)

    # CV, validation and test side by side (Macro-F1)
    g = general.loc["f1_macro"]
    lines = [
        "\\begin{tabular}{l c c cc rr}",
        "\\toprule",
        " & & & \\multicolumn{2}{c}{Test Macro-F1} & \\multicolumn{2}{c}{Test (train-only fit) minus} \\\\",
        "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "Model & CV Macro-F1 & Validation & train-only fit & train + validation fit & validation & CV mean \\\\",
        "\\midrule",
    ]
    for model in models:
        if model == "dummy":
            lines.append("\\midrule")
        r = g.loc[model]
        lines.append(
            " & ".join(
                [
                    mark(model),
                    pm(r["cv_mean"], r["cv_std"]),
                    num(r["validation"]),
                    num(r["eval_train_only_fit"]),
                    num(r["eval_primary_fit"]),
                    signed(r["gap_eval_minus_validation"]),
                    signed(r["gap_eval_minus_cv"]),
                ]
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_test_generalisation", lines, out_dir)

    # selected model minus every other model, primary fit
    lines = [
        "\\begin{tabular}{l cc cc cc cc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Macro-F1} & \\multicolumn{2}{c}{Accuracy} & \\multicolumn{2}{c}{ROC-AUC}"
        " & \\multicolumn{2}{c}{PR-AUC} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
        f"{name(selected)} minus & difference & 95\\% interval & difference & 95\\% interval"
        " & difference & 95\\% interval & difference & 95\\% interval \\\\",
        "\\midrule",
    ]
    for model in [m for m in models if m != selected]:
        if model == "dummy":
            lines.append("\\midrule")
        cells = [name(model)]
        for metric in ("f1_macro", "accuracy", "roc_auc", "pr_auc"):
            r = paired.loc[("primary", model, metric)]
            cells += [signed(r["observed_difference"]), interval(r["ci_low"], r["ci_high"], sign=True)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_lines("final_test_paired", lines, out_dir)

    # facts quoted in captions and prose
    test_row = partitions.loc[[i for i in partitions.index if i.startswith("evaluation")][0]]
    primary_row = partitions.loc[[i for i in partitions.index if i.startswith("primary")][0]]
    top = run.get("highest_macro_f1_on_evaluation_rows", selected)
    macros = {
        "FinalTestRows": f"{int(test_row['rows']):,}".replace(",", "{,}"),
        "FinalTestCancelShare": f"{100 * float(test_row['cancel_rate']):.1f}\\%",
        "FinalTestFitRows": f"{int(primary_row['rows']):,}".replace(",", "{,}"),
        "FinalTestRunDate": esc(str(run["completed_at"])[:10]),
        "FinalTestFrozenAt": esc(str(run["frozen_at"]).replace("T", " ")),
        "FinalTestSelected": name(selected),
        "FinalTestTopModel": name(top),
        "FinalTestResamples": f"{int(run['n_resamples']):,}".replace(",", "{,}"),
    }
    write_lines(
        "final_test_macros",
        [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()],
        out_dir,
    )
    return True


def frozen_macros() -> None:
    """Facts about the freeze quoted in the text (always available)."""
    frozen = read_json("q5_frozen_candidates")
    macros = {
        "FrozenAt": esc(frozen["frozen_at"].replace("T", " ")),
        "FrozenSelected": name(frozen["selected_model"]),
        "FrozenRunnerUp": name(frozen["runner_up"]),
        "FrozenHash": esc(frozen["decision_sha256"][:16]),
        "FrozenParamsHash": esc(frozen["params_sha256"][:16]),
    }
    write_lines(
        "final_frozen_macros",
        [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()],
    )


def main() -> None:
    alt_metrics_table()
    alt_ranks_table()
    alt_decomposition_table()
    criteria_table()
    rubric_table()
    scores_table()
    profiles_table()
    one_at_a_time_table()
    definitions_table()
    candidate_sets_table()
    frozen_macros()
    done = final_test_tables()
    print("alt_* and final_* tables written;", "final test tables written" if done else "final test not run yet")


if __name__ == "__main__":
    main()

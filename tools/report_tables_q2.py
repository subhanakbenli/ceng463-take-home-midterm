"""LaTeX tables for the Question 2 parts of the report.

Reads tables/q2_*.csv and writes report/generated/q2_*.tex.

    python tools/report_tables_q2.py        (run from the project root)
"""

from __future__ import annotations

import pandas as pd

from report_common import esc, fmt, pm, read_csv, write_tabular

MODEL_ORDER = ["Majority dummy", "Logistic Regression", "Naive Bayes", "k-NN"]


def model_tex(name: str) -> str:
    """Display name of a model as LaTeX (k-NN with an italic k, as in the text)."""
    return esc(name).replace("k-NN", "$k$-NN")


def tt(text) -> str:
    return r"\texttt{" + esc(text) + "}"


def f3(value) -> str:
    return fmt(float(value), 3)


def pct(share, digits: int = 1) -> str:
    return "--" if pd.isna(share) else f"{100 * float(share):.{digits}f}"


def params_tex(text: str) -> str:
    """'C=30, class_weight=balanced' -> typewriter key=value pairs."""
    if text.strip() in ("–", "-", ""):
        return "--"
    return ", ".join(tt(part.strip()) for part in text.split(","))


# ------------------------------------------------------------- 2a / 2b / 2c
def selected() -> None:
    """Selected configuration and CV mean ± std of the four metrics."""
    sel = read_csv("q2_selected_configs").set_index("model")
    cv = read_csv("q2_cv_metrics").set_index("model")
    rows = []
    for name in MODEL_ORDER:
        c = cv.loc[name]
        rows.append(
            [
                model_tex(name),
                params_tex(sel.loc[name, "selected hyperparameters"]),
                pm(c["accuracy_mean"], c["accuracy_std"]),
                pm(c["f1_macro_mean"], c["f1_macro_std"]),
                pm(c["roc_auc_mean"], c["roc_auc_std"]),
                pm(c["pr_auc_mean"], c["pr_auc_std"]),
            ]
        )
    write_tabular(
        "q2_selected",
        ["Model", "Selected hyperparameters", "Accuracy", "Macro-F1", "ROC-AUC", "PR-AUC"],
        rows,
        "l >{\\raggedright\\arraybackslash}p{4.6cm} c c c c",
    )


def validation() -> None:
    """Validation metrics, including per-class precision / recall / F1."""
    val = read_csv("q2_validation_metrics").set_index("model")
    cols = ["accuracy", "f1_macro", "roc_auc", "pr_auc", "precision_0", "recall_0", "f1_0", "precision_1", "recall_1", "f1_1"]
    rows = [[model_tex(name)] + [f3(val.loc[name, c]) for c in cols] for name in MODEL_ORDER]
    header = [
        "Model", "Acc.", "Macro-F1", "ROC-AUC", "PR-AUC",
        "P", "R", "F1", "P", "R", "F1",
    ]
    lines_before = (
        " & & & & & \\multicolumn{3}{c}{Not cancelled} & \\multicolumn{3}{c}{Cancelled} \\\\\n"
        "\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}"
    )
    path = write_tabular("q2_validation", header, rows, "l rrrr rrr rrr")
    text = path.read_text().replace("\\toprule\n", "\\toprule\n" + lines_before + "\n", 1)
    path.write_text(text)


def confusion() -> None:
    """Confusion-matrix counts and class-wise error rates (validation)."""
    cm = read_csv("q2_confusion_matrices")
    cw = read_csv("q2_classwise_errors").set_index("model")
    rows = []
    for name in MODEL_ORDER:
        sub = cm[cm["model"] == name].set_index(["true", "predicted"])["count"]
        rows.append(
            [
                model_tex(name),
                fmt(int(sub["not canceled", "not canceled"])),
                fmt(int(sub["not canceled", "canceled"])),
                fmt(int(sub["canceled", "not canceled"])),
                fmt(int(sub["canceled", "canceled"])),
                pct(cw.loc[name, "miss rate among canceled"]),
                pct(cw.loc[name, "false-alarm rate among not canceled"]),
                fmt(int(cw.loc[name, "all errors"])),
            ]
        )
    write_tabular(
        "q2_confusion",
        ["Model", "TN", "FP", "FN", "TP", "Miss rate (\\%)", "False-alarm rate (\\%)", "Errors"],
        rows,
        "l rrrr rr r",
    )


def scaling() -> None:
    """Controlled comparison with and without standardisation."""
    df = read_csv("q2_scaling_ablation")
    rows = []
    for _, r in df.iterrows():
        iters = r["lbfgs_iterations_full_fit"]
        rows.append(
            [
                model_tex(r["model"]),
                "yes" if bool(r["numeric columns standardised"]) else "no",
                pm(r["cv_f1_macro_mean"], r["cv_f1_macro_std"]),
                pm(r["cv_accuracy_mean"], r["cv_accuracy_std"]),
                pm(r["cv_roc_auc_mean"], r["cv_roc_auc_std"]),
                "--" if pd.isna(iters) else fmt(int(iters)),
            ]
        )
    write_tabular(
        "q2_scaling",
        ["Model", "Standardised", "Macro-F1", "Accuracy", "ROC-AUC", "L-BFGS iterations"],
        rows,
        "l c c c c r",
    )


# ---------------------------------------------------------------------- 2d
def interventions() -> None:
    df = read_csv("q2_imbalance_interventions")
    labels = {
        "none": "none (reference)",
        "class weights": "class weights",
        "random over-sampling": "random over-sampling",
        "random under-sampling": "random under-sampling",
        "decision threshold": "decision threshold",
    }
    rows, previous = [], None
    for _, r in df.iterrows():
        label = labels[r["intervention"]]
        if r["intervention"] == "decision threshold":
            label += " " + esc(r["detail"].replace("threshold = ", "")).join(["(", ")"])
        rows.append(
            [
                model_tex(r["model"]) if r["model"] != previous else "",
                label,
                f3(r["val_accuracy"]),
                f3(r["val_f1_macro"]),
                f3(r["val_recall_canceled"]),
                f3(r["val_precision_canceled"]),
                fmt(int(r["val_FN"])),
                fmt(int(r["val_FP"])),
                f3(r["val_roc_auc"]),
            ]
        )
        previous = r["model"]
    path = write_tabular(
        "q2_interventions",
        ["Model", "Intervention", "Accuracy", "Macro-F1", "Recall", "Precision", "FN", "FP", "ROC-AUC"],
        rows,
        "l l rr rr rr r",
    )
    # a thin rule between models
    lines = path.read_text().split("\n")
    out = []
    for line in lines:
        if line and not line.startswith(" &") and "&" in line and out and out[-1].startswith(" &"):
            out.append("\\addlinespace")
        out.append(line)
    path.write_text("\n".join(out))


# ---------------------------------------------------------------------- 2a control
def nb_vs_lr() -> None:
    """Naive Bayes and Logistic Regression on the same all-binary representation."""
    df = read_csv("q2_nb_vs_lr_same_representation")
    rep = {"all-binary": "all-binary (binned)", "dense (own)": "dense (standardised + one-hot)"}
    rows = []
    for _, r in df.iterrows():
        rows.append(
            [
                model_tex(r["model"].replace(" (Bernoulli)", "")),
                esc(rep[r["representation"]]),
                params_tex(r["hyperparameters"]),
                pm(r["cv_f1_macro_mean"], r["cv_f1_macro_std"]),
                pm(r["cv_accuracy_mean"], r["cv_accuracy_std"]),
                pm(r["cv_roc_auc_mean"], r["cv_roc_auc_std"]),
                pm(r["cv_pr_auc_mean"], r["cv_pr_auc_std"]),
            ]
        )
    write_tabular(
        "q2_nb_vs_lr",
        ["Model", "Representation", "Hyperparameters", "Macro-F1", "Accuracy", "ROC-AUC", "PR-AUC"],
        rows,
        "l l l c c c c",
    )


# ---------------------------------------------------------------------- 2e
SELECTION_SHORT = {
    "most confident false negative (no training twin)": "confident FN",
    "most confident false positive (no training twin)": "confident FP",
    "closest to the threshold (no training twin)": "near threshold",
    "false negative WITH an exact training twin": "twin FN",
    "false positive WITH an exact training twin": "twin FP",
}


def misclassified() -> None:
    df = read_csv("q2_misclassified_examples", dtype={"agent": str, "company": str})
    rows = []
    for _, r in df.iterrows():
        twins = int(r["identical_in_train"])
        twin_text = "--" if twins == 0 else f"{twins} ({pct(r['cancel_rate_of_identical_in_train'], 0)}\\%)"
        rows.append(
            [
                str(int(r["row_id"])),
                SELECTION_SHORT[r["selection"]],
                f"{float(r['p_canceled']):.3f}",
                twin_text,
                fmt(int(r["lead_time"])),
                f"{float(r['adr']):.0f}",
                esc(r["market_segment"]),
                esc(r["customer_type"]),
                "--" if pd.isna(r["agent"]) else esc(str(r["agent"]).split(".")[0]),
                "--" if pd.isna(r["company"]) else esc(str(r["company"]).split(".")[0]),
                "yes" if int(r["is_repeated_guest"]) else "no",
                fmt(int(r["previous_cancellations"])),
                fmt(int(r["total_of_special_requests"])),
            ]
        )
    path = write_tabular(
        "q2_misclassified",
        [
            "Row", "Selected as", "$\\hat{p}$", "Twins", "Lead", "ADR", "Market segment",
            "Customer type", "Agent", "Company", "Repeat", "Prev.\\ canc.", "Requests",
        ],
        rows,
        "r l r l r r l l l l l r r",
    )
    lines, out, previous = path.read_text().split("\n"), [], None
    for line in lines:
        cells = line.split(" & ")
        if len(cells) > 2 and cells[0].strip().isdigit():
            group = cells[1]
            if previous is not None and group != previous:
                out.append("\\addlinespace")
            previous = group
        out.append(line)
    path.write_text("\n".join(out))


PATTERN_GROUPS = [
    ("overall", "All validation bookings"),
    ("lead_time (days)", "Lead time (days)"),
    ("market_segment", "Market segment"),
    ("agent (5 most frequent in training)", "Travel agent"),
    ("customer_type", "Customer type"),
    ("adr (training quartiles)", "Average daily rate"),
    ("previous_cancellations", "Previous cancellations"),
]
SEGMENT_DROP = ["Complementary"]
CUSTOMER_DROP = ["Group"]


def error_patterns() -> None:
    df = read_csv("q2_error_patterns")
    rows = []
    for key, title in PATTERN_GROUPS:
        sub = df[df["characteristic"] == key]
        if key == "market_segment":
            sub = sub[~sub["group"].isin(SEGMENT_DROP)]
        if key == "customer_type":
            sub = sub[~sub["group"].isin(CUSTOMER_DROP)]
        first = True
        for _, r in sub.iterrows():
            group = "" if key == "overall" else esc(str(r["group"]).replace("–", "--"))
            rows.append(
                [
                    title if first else "",
                    group,
                    fmt(int(r["n"])),
                    pct(r["cancel_rate"]),
                    pct(r["error_rate"]),
                    fmt(int(r["FN"])),
                    pct(r["FN_rate"]),
                    fmt(int(r["FP"])),
                    pct(r["FP_rate"]),
                    pct(r["share_of_all_errors"]),
                ]
            )
            first = False
    path = write_tabular(
        "q2_error_patterns",
        [
            "Characteristic", "Group", "$n$", "Cancelled (\\%)", "Error rate (\\%)",
            "FN", "Miss rate (\\%)", "FP", "False-alarm rate (\\%)", "Share of errors (\\%)",
        ],
        rows,
        "l l r r r r r r r r",
    )
    lines = path.read_text().split("\n")
    out = []
    for line in lines:
        starts_group = bool(line) and "&" in line and not line.startswith(" &") and not line.startswith("Characteristic")
        if starts_group and out and "&" in out[-1] and not out[-1].startswith("Characteristic"):
            out.append("\\addlinespace")
        out.append(line)
    path.write_text("\n".join(out))


def main() -> None:
    selected()
    validation()
    confusion()
    scaling()
    nb_vs_lr()
    interventions()
    misclassified()
    error_patterns()
    print("Question 2 tables written to report/generated/")


if __name__ == "__main__":
    main()

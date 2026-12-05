"""LaTeX tables for the introduction, the hotel data audit, Question 1 and Section 4.

Reads tables/q1_*.csv, the search-space tables of Questions 2-4, the regression
split summary, tables/environment.json and results/*/manifest.json; writes report/generated/q1_*.tex and
report/generated/env_*.tex.

    python tools/report_tables_q1.py        (run from the project root)
"""

from __future__ import annotations

import json
import math
import re

import pandas as pd

from report_common import ROOT, esc, fmt, pm, read_csv, read_json, write_tabular


def tex(text) -> str:
    """Escape plain text and replace the few symbols the text font does not have."""
    out = esc(text)
    for src, dst in (("≠", r"$\neq$"), ("→", r"$\rightarrow$"), ("≥", r"$\geq$"), ("≤", r"$\leq$")):
        out = out.replace(src, dst)
    return _SCI.sub(_sci_to_tex, out)


_SCI = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)e([+-]\d+)(?![\w.])")


def _sci_to_tex(match: re.Match) -> str:
    """1e-09 -> 10^{-9}, 3.16e-05 -> 3.16 x 10^{-5} (as LaTeX math)."""
    mantissa, exponent = match.group(1), int(match.group(2))
    if float(mantissa) == 1:
        return f"$10^{{{exponent}}}$"
    return f"${mantissa} \\times 10^{{{exponent}}}$"


def tt(name) -> str:
    return r"\texttt{" + esc(name) + "}"


def pct(share, digits: int = 2) -> str:
    """A share in [0, 1] as a percentage."""
    return f"{100 * float(share):.{digits}f}"


PARTITION_NAMES = {"train": "Training", "val": "Validation", "test": "Test"}


# ---------------------------------------------------------------- data audit
def cleaning_log() -> None:
    df = read_csv("q1_cleaning_log")
    labels = {
        "raw (both hotels)": "Published file (both hotels)",
        "keep Resort Hotel only": "Keep Resort Hotel bookings",
        "drop exact duplicate rows": "Remove exact duplicate rows",
        "drop bookings with zero guests": "Remove bookings with zero guests",
        "drop negative average daily rate": "Remove negative average daily rate",
    }
    rows, previous = [], None
    for _, r in df.iterrows():
        removed = "--" if previous is None else fmt(int(previous - r["rows"]))
        rows.append([esc(labels[r["step"]]), fmt(int(r["rows"])), removed, pct(r["cancel_rate"])])
        previous = r["rows"]
    write_tabular(
        "q1_cleaning_log",
        ["Step", "Rows left", "Rows removed", r"Cancelled (\%)"],
        rows,
        "lrrr",
    )


def audit_table() -> None:
    df = read_csv("q1_audit_table")
    roles = {
        "target": "target",
        "numeric feature": "feature, numeric",
        "categorical feature": "feature, categorical",
        "numeric feature (cautioned)": "feature, numeric (cautioned)",
        "categorical feature (cautioned)": "feature, categorical (cautioned)",
        "metadata (not a feature)": "metadata, not a feature",
        "excluded: post-booking": "excluded, post-booking",
        "excluded: target-derived": "excluded, target-derived",
        "excluded: updated at check-in": "excluded, updated at check-in",
    }
    dtypes = {"int64": "integer", "float64": "float", "str": "string", "object": "string"}
    rows = []
    for _, r in df.iterrows():
        missing = "0" if r["missing"] == 0 else f"{int(r['missing']):,} ({r['missing_pct']:.1f}\\%)"
        rows.append(
            [tt(r["column"]), esc(roles[r["role"]]), dtypes[r["dtype"]], missing, fmt(int(r["unique"])), tex(r["values"])]
        )
    write_tabular(
        "q1_audit_table",
        ["Column", "Role", "Stored as", "Missing", "Distinct", "Values"],
        rows,
        "llllrl",
    )


def anomaly_checks() -> None:
    df = read_csv("q1_anomaly_checks")
    rows = [[tex(r["check"]), fmt(int(r["rows"])), f"{r['share_pct']:.2f}", tex(r["handling"])] for _, r in df.iterrows()]
    write_tabular("q1_anomaly_checks", ["Check", "Rows", r"Share (\%)", "Handling"], rows, "lrrl")


def problematic_predictors() -> None:
    df = read_csv("q1_problematic_predictors")
    rows = []
    for _, r in df.iterrows():
        rows.append(
            [
                tt(r["condition"]).replace("≠", r"\ensuremath{\neq}"),
                fmt(int(r["rows"])),
                pct(r["cancel_rate_if_true"], 1),
                pct(r["cancel_rate_otherwise"], 1),
                tex(r["decision"]),
            ]
        )
    write_tabular(
        "q1_problematic_predictors",
        ["Condition", "Training rows", r"Cancelled if true (\%)", r"Cancelled otherwise (\%)", "Decision"],
        rows,
        "lrrrl",
    )


def category_handling() -> None:
    df = read_csv("q1_category_handling")
    rows = [
        [
            tt(r["column"]),
            fmt(int(r["levels_in_train"])),
            fmt(int(r["levels_kept"])),
            fmt(int(r["levels_merged_infrequent"])),
            fmt(int(r["train_rows_missing"])),
            fmt(int(r["val_rows_with_unseen_level"])),
        ]
        for _, r in df.iterrows()
    ]
    write_tabular(
        "q1_category_handling",
        ["Column", "Levels in training", "Own column", "Merged as infrequent", "Training rows missing", "Validation rows, unseen level"],
        rows,
        "lrrrrr",
    )


# ------------------------------------------------------------------- results
def split_comparison() -> None:
    df = read_csv("q1_split_comparison")
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        first = esc(r["sampling"].capitalize()) if i % 3 == 0 else ""
        if i == 3:
            first = r"\addlinespace " + first
        rows.append(
            [
                first,
                PARTITION_NAMES[r["partition"]],
                fmt(int(r["rows"])),
                fmt(int(r["cancelled"])),
                pct(r["cancel_rate"]),
                f"${r['deviation_pp']:+.3f}$",
            ]
        )
    write_tabular(
        "q1_split_comparison",
        ["Sampling", "Partition", "Rows", "Cancelled", r"Cancelled (\%)", "Deviation (pp)"],
        rows,
        "llrrrr",
    )


def split_deviation() -> None:
    df = read_csv("q1_split_deviation").set_index(["n", "sampling"])
    rows = []
    for n in sorted({i[0] for i in df.index}):
        row = [fmt(int(n))]
        for sampling in ("random", "stratified"):
            r = df.loc[(n, sampling)]
            row += [f"{r['mean']:.3f}", f"{r['p95']:.3f}", f"{r['max']:.3f}"]
        rows.append(row)
    header = [
        r" & \multicolumn{3}{c}{Random sampling} & \multicolumn{3}{c}{Stratified sampling} \\"
        "\n" r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n" "Rows split",
        "Mean",
        "95th pct.",
        "Worst",
        "Mean",
        "95th pct.",
        "Worst",
    ]
    write_tabular("q1_split_deviation", header, rows, "rrrrrrr")


def temporal_check() -> None:
    df = read_csv("q1_temporal_check", index_col=0)
    rows = []
    for name, r in df.iterrows():
        label = name[0].upper() + name[1:]
        rows.append(
            [
                tex(label),
                fmt(int(r["fit_rows"])),
                fmt(int(r["eval_rows"])),
                pct(r["fit_cancel_rate"], 1),
                pct(r["eval_cancel_rate"], 1),
                f"{r['accuracy']:.3f}",
                f"{r['macro_f1']:.3f}",
                f"{r['roc_auc']:.3f}",
            ]
        )
    header = [
        r" & \multicolumn{2}{c}{Rows} & \multicolumn{2}{c}{Cancelled (\%)} & \multicolumn{3}{c}{Score on the held-out rows} \\"
        "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}" "\n" "Hold-out",
        "Fit",
        "Held out",
        "Fit",
        "Held out",
        "Accuracy",
        "Macro-F1",
        "ROC-AUC",
    ]
    write_tabular("q1_temporal_check", header, rows, "lrrrrrrr")


def duplicate_check() -> None:
    df = read_csv("q1_duplicate_check", index_col=0)
    labels = {
        "dups kept: macro-F1, all hold-out rows": "Duplicates kept: Macro-F1 on all hold-out rows",
        "dups kept: accuracy on twins": "Duplicates kept: accuracy on hold-out rows with a twin",
        "dups kept: macro-F1, rows without a twin": "Duplicates kept: Macro-F1 on hold-out rows without a twin",
        "de-duplicated: macro-F1 (train → validation)": "De-duplicated data: Macro-F1 (training to validation)",
    }
    rows = [[esc(labels[col])] + [f"{df.loc[m, col]:.3f}" for m in df.index] for col in df.columns]
    write_tabular("q1_duplicate_check", ["Measure"] + [esc(m) for m in df.index], rows, "l" + "r" * len(df.index))


def cautioned_ablation() -> None:
    df = read_csv("q1_cautioned_ablation")
    sets = {
        "study features": "Study features",
        "without the cautioned features": "Without the cautioned features",
        "with country added (INVALID)": "With \\texttt{country} added (INVALID)",
    }
    models = {"logistic regression": "Logistic Regression", "random forest (100 trees)": "Random Forest (100 trees)"}
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        first = sets[r["feature_set"]] if i % 2 == 0 else ""
        if i and i % 2 == 0:
            first = r"\addlinespace " + first
        rows.append(
            [
                first,
                esc(models[r["model"]]),
                fmt(int(r["n_features"])),
                pm(r["cv_macro_f1"], r["cv_macro_f1_std"]),
                pm(r["cv_roc_auc"], r["cv_roc_auc_std"]),
            ]
        )
    write_tabular(
        "q1_cautioned_ablation",
        ["Feature set", "Model", "Features", "CV Macro-F1", "CV ROC-AUC"],
        rows,
        "llrcc",
    )


def leakage_demo() -> None:
    df = read_csv("q1_leakage_demo")
    what = {
        "VALID": "fold-local preprocessing, selected snapshot features",
        "INVALID-1 target-derived feature": "adds \\texttt{reservation\\_status}",
        "INVALID-2 post-booking features": "adds the three post-booking columns",
        "INVALID-3 preprocessing before CV": "imputer, scaler, encoder fitted before CV",
        "VALID-TE target encoding in pipeline": "target encoding of \\texttt{agent}, \\texttt{company} inside the pipeline",
        "INVALID-4 target encoding before CV": "the same target encoding fitted before CV",
        "INVALID-5 field updated at check-in": "adds \\texttt{country} (suspected outcome-dependent)",
    }
    rows = []
    for _, r in df.iterrows():
        label = r["procedure"].split(" ")[0]
        rows.append(
            [
                esc(label),
                what[r["procedure"]],
                pm(r["cv_macro_f1"], r["cv_macro_f1_std"], 4),
                f"{r['val_macro_f1']:.4f}",
                f"${r['cv_minus_val_macro_f1']:+.4f}$",
                f"{r['cv_roc_auc']:.4f}",
                f"{r['val_roc_auc']:.4f}",
            ]
        )
    header = [
        r" & & \multicolumn{3}{c}{Macro-F1} & \multicolumn{2}{c}{ROC-AUC} \\"
        "\n" r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}" "\n" "Procedure",
        "What is done",
        "CV (mean $\\pm$ SD)",
        "Validation",
        "CV $-$ val.",
        "CV",
        "Validation",
    ]
    write_tabular("q1_leakage_demo", header, rows, "lp{4.3cm}rrrrr")


# ------------------------------------------------- Section 4: validation, env
def _n_values(values: str) -> int:
    return len([v for v in str(values).split(",") if v.strip()])


def grids_classification() -> None:
    """Tuning grids of Questions 2 and 4; Q4 'fixed settings' rows are shown, not counted."""
    q2 = read_csv("q2_search_space")
    q4 = read_csv("q4_search_spaces")
    rows = []

    def add(model: str, block: pd.DataFrame, n_configs: int, first_model: bool) -> None:
        for j, (_, r) in enumerate(block.iterrows()):
            name = esc(model) if j == 0 else ""
            if j == 0 and not first_model:
                name = r"\addlinespace " + name
            if r["hyperparameter"] == "fixed settings":
                rows.append([name, r"\emph{fixed}", tex(r["values"]), ""])
            else:
                rows.append([name, tt(r["hyperparameter"]), tex(r["values"]), fmt(int(n_configs)) if j == 0 else ""])

    first = True
    for model, block in q2.groupby("model", sort=False):
        add(model, block, int(block["configurations of the model"].iloc[0]), first)
        first = False
    for model, block in q4.groupby("model", sort=False):
        tuned = block[block["hyperparameter"] != "fixed settings"]
        add(model, block, math.prod(_n_values(v) for v in tuned["values"]), first)
    write_tabular(
        "env_grids_classification",
        ["Model", "Hyperparameter", "Values", "Configurations"],
        rows,
        "llp{8.6cm}r",
    )


# The search-space table records "defaults" for Lasso, but src/models_reg.py raises the
# iteration limit; the report states the setting actually used.
FIXED_OVERRIDES = {"Lasso": "max_iter=100,000 (otherwise defaults)"}


def grids_regression() -> None:
    df = read_csv("q3_search_spaces")
    rows = [
        [
            esc(r["model"]),
            "yes" if bool(r["scaled"]) else "no",
            tex(r["tuned hyperparameters"]),
            tex(FIXED_OVERRIDES.get(r["model"], r["fixed"])),
            fmt(int(r["configurations"])),
        ]
        for _, r in df.iterrows()
    ]
    write_tabular(
        "env_grids_regression",
        ["Model", "Scaled", "Tuned hyperparameters", "Fixed", "Configurations"],
        rows,
        "llp{7.4cm}lr",
    )


RUN_ORDER = [
    "Q1_data_preparation",
    "Q2_classification",
    "Q3_regression",
    "Q3b_regression_test_check",
    "Q4_trees_ensembles",
    "Q5_model_selection",
    "Extra_temporal_Q2",
    "Extra_temporal_Q4",
    "Extra_temporal_comparison",
    "Q5e_final_test",
]
RESULTS = ROOT / "results"


def _manifests() -> list[dict]:
    return [json.loads((RESULTS / name / "manifest.json").read_text()) for name in RUN_ORDER]


def _short_cpu(cpu: str) -> str:
    return cpu.replace("Intel(R) Xeon(R) CPU", "Intel Xeon").replace("(R)", "")


def environment() -> None:
    """Runtime summary: tables/environment.json plus the ten notebook manifests."""
    env = read_json("environment")
    manifests = _manifests()
    by_cpu: dict[str, list[str]] = {}
    for m in manifests:
        by_cpu.setdefault(_short_cpu(m["runtime"]["cpu"]), []).append(m["notebook"].removesuffix(".ipynb"))
    # most-used processor first; a processor used by a single notebook is named with it
    cpus = "; ".join(
        f"{esc(cpu)} ({tt(names[0])} only)" if len(names) == 1 else f"{esc(cpu)} ({len(names)} notebooks)"
        for cpu, names in sorted(by_cpu.items(), key=lambda kv: -len(kv[1]))
    )
    vcpus = sorted({m["runtime"]["vcpus"] for m in manifests})
    ram = sorted({m["runtime"]["ram_gb"] for m in manifests})
    pythons = sorted({m["runtime"]["python"] for m in manifests})
    versions: dict[str, set[str]] = {}
    for m in manifests:
        for k, v in m["runtime"]["packages"].items():
            versions.setdefault(k, set()).add(v)
    for k, v in env["packages"].items():  # ipykernel is only recorded in environment.json
        versions.setdefault(k, set()).add(v)
    packages = ", ".join(f"{k} {' / '.join(sorted(v))}" for k, v in versions.items())
    rows = [
        ["Platform", esc(f"{manifests[0]['runtime']['platform']}, CPU runtime with High-RAM (no GPU accelerator)")],
        ["Processor", cpus],
        ["Virtual CPUs", esc(", ".join(map(str, vcpus)))],
        ["Memory", esc(", ".join(f"{r:.0f} GB" for r in ram))],
        ["GPU", "used" if env["gpu_used"] else "none used"],
        ["Operating system", esc(f"{env['os']} ({env['machine']})")],
        ["Python", esc(", ".join(pythons))],
        ["Random seed", esc(env["seed"])],
        ["Packages", esc(packages)],
    ]
    write_tabular("env_environment", ["Item", "Value / version"], rows, "lp{10.8cm}")


def notebooks() -> None:
    """One row per Colab notebook run, ordered by start time: processor, start and wall time."""
    rows = []
    for m in sorted(_manifests(), key=lambda m: m["started_utc"]):
        start = pd.Timestamp(m["started_utc"]).strftime("%d %b %H:%M")
        rows.append(
            [
                tt(m["notebook"].removesuffix(".ipynb")),
                esc(m["split_scheme"]),
                esc(_short_cpu(m["runtime"]["cpu"])),
                esc(start),
                f"{m['wall_time_minutes']:.1f}",
            ]
        )
    write_tabular(
        "env_notebooks",
        ["Notebook", "Split scheme", "Processor", "Start (UTC)", "Wall time (min)"],
        rows,
        "lllrr",
    )


if __name__ == "__main__":
    for make in (
        cleaning_log,
        audit_table,
        anomaly_checks,
        problematic_predictors,
        category_handling,
        split_comparison,
        split_deviation,
        temporal_check,
        duplicate_check,
        cautioned_ablation,
        leakage_demo,
        grids_classification,
        grids_regression,
        environment,
        notebooks,
    ):
        make()
        print("wrote", make.__name__)

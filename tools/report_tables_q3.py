"""LaTeX tables of the report for Question 3 (regression, Communities and Crime).

Reads ``tables/q3_*.csv`` and writes ``report/generated/q3_*.tex``.

    python tools/report_tables_q3.py        (run from the project root)
"""

from __future__ import annotations

import pandas as pd

from report_common import esc, fmt, pm, read_csv, write_tabular

MODELS = ["Dummy (mean)", "OLS", "Ridge", "Lasso", "Decision tree", "Random forest"]
SELECTED = "Random forest"


def signed(value, digits: int = 3) -> str:
    """Number with an explicit sign, in math mode (for residuals and differences)."""
    text = f"{float(value):+.{digits}f}"
    if float(text) == 0:
        text = text[1:]  # no sign on a value that rounds to zero
    return f"${text}$"


def num(value, digits: int = 3) -> str:
    """Fixed-digit number; a value that rounds to zero is written without a sign."""
    text = f"{float(value):.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def name_cell(model: str) -> str:
    """Model name, in bold for the selected model."""
    return f"\\textbf{{{esc(model)}}}" if model == SELECTED else esc(model)


def missing_table() -> None:
    """Panel A: missing values by column group; panel B: drop versus impute (paired CV)."""
    miss = read_csv("q3_missing_summary")
    groups = []
    for decision, g in miss.groupby("decision", sort=False):
        label = esc(g["feature"].iloc[0]) if len(g) == 1 else f"{len(g)} LEMAS police columns"
        counts = g["missing_all_rows"].unique()
        assert len(counts) == 1, counts  # one missingness pattern per group
        groups.append(
            [
                label,
                fmt(int(counts[0])),
                fmt(float(g["missing_pct_all_rows"].iloc[0]), 1) + "\\%",
                fmt(float(g["missing_pct_train"].iloc[0]), 1) + "\\%",
                esc(decision),
            ]
        )
    write_tabular(
        "q3_missing",
        ["Columns", "Missing rows", "Share (all)", "Share (train)", "Decision"],
        groups,
        "lrrrl",
    )
    strat = read_csv("q3_missing_strategy")
    rows = []
    for _, r in strat.iterrows():
        rows.append(
            [
                esc(r["model"]),
                pm(r["cv_rmse_drop"], r["cv_rmse_drop_std"], 4),
                pm(r["cv_rmse_impute_indicator"], r["cv_rmse_impute_indicator_std"], 4),
                signed(r["paired_difference_mean"], 4),
                fmt(r["paired_difference_se"], 4),
            ]
        )
    write_tabular(
        "q3_missing_strategy",
        ["Model", "CV RMSE, drop", "CV RMSE, impute + indicators", "Paired diff.", "SE"],
        rows,
        "lcccr",
    )


def test_check_table() -> None:
    df = read_csv("q3_test_check").set_index("model")
    rows = []
    for m in MODELS:
        r = df.loc[m]
        rows.append(
            [
                name_cell(m),
                fmt(r["cv_rmse_mean"]),
                fmt(r["val_rmse"]),
                fmt(r["test_mae"]),
                fmt(r["test_rmse"]),
                num(r["test_r2"]),
                signed(r["test_rmse"] - r["val_rmse"]),
            ]
        )
    write_tabular(
        "q3_test_check",
        ["Model", "CV RMSE", "Val.\\ RMSE", "Test MAE", "Test RMSE", "Test $R^2$", "Test $-$ val.\\ RMSE"],
        rows,
        "lcccccc",
    )


def metrics_table() -> None:
    df = read_csv("q3_metrics").set_index("model")
    rows = []
    for m in MODELS:
        r = df.loc[m]
        rows.append(
            [
                name_cell(m),
                pm(r["cv_mae_mean"], r["cv_mae_std"]),
                pm(r["cv_rmse_mean"], r["cv_rmse_std"]),
                pm(r["cv_r2_mean"], r["cv_r2_std"]),
                fmt(r["train_rmse"]),
                fmt(r["val_mae"]),
                fmt(r["val_rmse"]),
                num(r["val_r2"]),
            ]
        )
    write_tabular(
        "q3_metrics",
        ["Model", "CV MAE", "CV RMSE", "CV $R^2$", "Train RMSE", "Val.\\ MAE", "Val.\\ RMSE", "Val.\\ $R^2$"],
        rows,
        "lccccccc",
    )


def shrinkage_table() -> None:
    alpha = read_csv("q3_alpha_selection", index_col=0)
    summary = read_csv("q3_coefficient_summary").set_index("model")
    stab = read_csv("q3_coefficient_stability").set_index("feature group")
    paired, unpaired = "in a pair with |r| > 0.9", "not in such a pair"
    rows = []
    for m in ["OLS", "Ridge", "Lasso"]:
        if m == "OLS":
            a = "--"
        else:
            value = float(alpha.loc["selected alpha (minimum CV RMSE)", m])
            a = f"{value:.1f}" if value >= 1 else f"{value:g}"
        s = summary.loc[m]
        rows.append(
            [
                m,
                a,
                f"{int(s['non_zero'])} of {int(s['coefficients'])}",
                fmt(s["l1_norm"]),
                fmt(s["l2_norm"]),
                fmt(s["largest_abs_coefficient"]),
                fmt(stab.loc[paired, f"{m}_median_std"], 4),
                fmt(stab.loc[unpaired, f"{m}_median_std"], 4),
                fmt(stab.loc[paired, f"{m}_mean_sign_flip_rate"]),
            ]
        )
    write_tabular(
        "q3_shrinkage",
        [
            "Model",
            "$\\alpha$",
            "Non-zero",
            "$\\lVert\\beta\\rVert_1$",
            "$\\lVert\\beta\\rVert_2$",
            "$\\max\\lvert\\beta_j\\rvert$",
            "SD, paired",
            "SD, other",
            "Sign flips, paired",
        ],
        rows,
        "lrcrrrrrr",
    )


def largest_residuals_table() -> None:
    df = read_csv("q3_largest_residuals")
    rows = []
    for _, r in df.iterrows():
        rows.append(
            [
                esc(r["community"]),
                fmt(int(r["state"])),
                fmt(r["actual"], 2),
                fmt(r["predicted"]),
                signed(r["residual"]),
                fmt(r["predicted_ols"]),
                fmt(r["predicted_ridge"]),
                fmt(r["predicted_tree"]),
                fmt(r["population"], 2),
                fmt(r["PctIlleg"], 2),
                fmt(r["racepctblack"], 2),
            ]
        )
    write_tabular(
        "q3_largest_residuals",
        [
            "Community",
            "State",
            "Actual",
            "Forest",
            "Residual",
            "OLS",
            "Ridge",
            "Tree",
            esc("population"),
            esc("PctIlleg"),
            esc("racepctblack"),
        ],
        rows,
        "lrrrrrrrrrr",
    )


def residual_diagnostics_table() -> None:
    df = read_csv("q3_residual_diagnostics", index_col=0)
    n_at_one = df.loc["rows_with_actual_1.00"].astype(int).unique()
    assert len(n_at_one) == 1, n_at_one
    spec = [
        ("mean_residual", "Mean residual", lambda v: signed(v)),
        ("residual_skewness", "Residual skewness", lambda v: fmt(float(v), 2)),
        ("spearman_abs_residual_vs_predicted", "Spearman $\\rho$ of $\\lvert$residual$\\rvert$ and prediction", lambda v: fmt(float(v), 2)),
        ("mean_residual_when_actual_1.00", f"Mean residual, actual $=1.00$ ({n_at_one[0]} rows)", lambda v: signed(v)),
        ("mean_residual_actual_top_decile", "Mean residual, top decile of actual", lambda v: signed(v)),
        ("mean_residual_actual_bottom_half", "Mean residual, bottom half of actual", lambda v: signed(v)),
        ("predictions_below_0", "Predictions below 0", lambda v: fmt(int(v))),
        ("predictions_above_1", "Predictions above 1", lambda v: fmt(int(v))),
        ("max_prediction", "Largest prediction", lambda v: fmt(float(v))),
    ]
    models = ["OLS", "Ridge", "Lasso", "Decision tree", "Random forest"]
    rows = [[label] + [f(df.loc[key, m]) for m in models] for key, label, f in spec]
    write_tabular("q3_residual_diagnostics", ["Diagnostic (validation)"] + models, rows, "lrrrrr")


def main() -> None:
    pd.set_option("display.width", 200)
    for build in (
        missing_table,
        test_check_table,
        metrics_table,
        shrinkage_table,
        largest_residuals_table,
        residual_diagnostics_table,
    ):
        build()
        print("wrote", build.__name__)


if __name__ == "__main__":
    main()

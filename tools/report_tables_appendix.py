"""Tables of the reproducibility appendix: frozen configurations and environment.

    python tools/report_tables_appendix.py        (run from the project root)
"""

from __future__ import annotations

from report_common import esc, read_json, write_tabular

CLASSIFIER_NAMES = {
    "dummy": "Majority dummy",
    "logreg": "Logistic Regression",
    "nb": "Naive Bayes",
    "knn": "k-NN",
    "tree": "Decision Tree",
    "rf": "Random Forest",
    "adaboost": "AdaBoost",
    "gb": "Gradient Boosting",
}
REGRESSOR_NAMES = {
    "dummy": "Dummy (mean)",
    "ols": "OLS",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "tree": "Decision tree",
    "rf": "Random forest",
}


def show_params(params: dict) -> str:
    if not params:
        return "--"
    parts = []
    for key, value in params.items():
        if isinstance(value, float):
            value = f"{value:.4g}"
        parts.append(f"\\texttt{{{esc(key)}={esc(value)}}}")
    return ", ".join(parts)


def main() -> None:
    frozen = read_json("q5_frozen_candidates")
    rows = [
        [CLASSIFIER_NAMES.get(name, esc(name)), show_params(c["params"])]
        for name, c in frozen["candidates"].items()
    ]
    write_tabular("appendix_classifier_configs", ["Model", "Frozen hyperparameters"], rows, "l p{12.4cm}")

    q3 = read_json("q3_final_configs")
    rows = [
        [REGRESSOR_NAMES.get(name, esc(name)), show_params(m["params"])]
        for name, m in q3["models"].items()
    ]
    write_tabular("appendix_regressor_configs", ["Model", "Selected hyperparameters"], rows, "l p{11.5cm}")

    weights = frozen["baseline_weights"]
    rows = [[esc(k.replace("_", " ")), f"{v:.2f}"] for k, v in weights.items()]
    write_tabular("appendix_mcda_weights", ["Criterion", "Baseline weight"], rows, "lr")

    env = read_json("environment")
    rows = [
        ["Machine", esc(f"{env['cpu']} ({env['machine']}), {env['cpu_cores']} cores, {env['ram_gb']:.0f} GB RAM")],
        ["GPU", "not used"],
        ["Operating system", esc(env["os"])],
        ["Python", esc(env["python"])],
    ] + [[esc(pkg), esc(ver)] for pkg, ver in env["packages"].items()]
    write_tabular("appendix_environment", ["Component", "Version"], rows, "ll")
    print("appendix tables written")


if __name__ == "__main__":
    main()

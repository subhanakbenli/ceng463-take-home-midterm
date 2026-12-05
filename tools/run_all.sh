#!/usr/bin/env bash
# Rebuild every notebook from its source in notebooks/source/ and execute it.
#
#   tools/run_all.sh              main study (stratified split), notebooks 01-05
#   tools/run_all.sh temporal     sensitivity analysis: notebooks 02 and 04 re-run on the
#                                 time-ordered split; outputs go to tables/alt_temporal/,
#                                 figures/alt_temporal/ and notebooks/alt_temporal/
#   tools/run_all.sh compare      notebook 06: main study vs time-ordered split
#
# The submitted results come from the Colab notebooks in colab/; this script is the
# optional local route. The final test evaluation (colab/Q5e_final_test, source
# notebooks/source/05b_final_test.py) is NOT part of it: it is run once, on Colab.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
JUPYTER=.venv/bin/jupyter
MODE="${1:-main}"

run() {  # run <name> [output-dir]
    local name="$1" outdir="${2:-}"
    if [ -z "$outdir" ]; then
        "$PY" tools/build_nb.py "notebooks/source/$name.py" "notebooks/$name.ipynb"
        "$JUPYTER" nbconvert --to notebook --execute --inplace \
            --ExecutePreprocessor.timeout=3600 "notebooks/$name.ipynb"
    else
        # Executed from notebooks/ (so relative imports work) without touching
        # the main executed notebook; only the result is written to <output-dir>.
        local tmp="notebooks/_tmp_$name.ipynb"
        mkdir -p "$outdir"
        "$PY" tools/build_nb.py "notebooks/source/$name.py" "$tmp"
        "$JUPYTER" nbconvert --to notebook --execute --output-dir "$outdir" \
            --output "$name.ipynb" --ExecutePreprocessor.timeout=3600 "$tmp"
        rm -f "$tmp"
    fi
}

if [ "$MODE" = "main" ]; then
    "$PY" -m src.env_info
    for name in 01_data_preparation 02_classification 03_regression \
                04_trees_ensembles 05_model_selection; do
        run "$name"
    done
elif [ "$MODE" = "temporal" ]; then
    export CENG463_SPLIT_SCHEME=temporal
    for name in 02_classification 04_trees_ensembles; do
        run "$name" notebooks/alt_temporal
    done
elif [ "$MODE" = "compare" ]; then
    # Needs the outputs of both "main" and "temporal".
    run 06_temporal_sensitivity
else
    echo "usage: tools/run_all.sh [main|temporal|compare]" >&2
    exit 1
fi

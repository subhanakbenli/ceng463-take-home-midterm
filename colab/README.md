# CENG 463 Take-Home Midterm – Google Colab run

This folder (`MyDrive/CENG463_takehome`) holds everything needed to reproduce the results
on Google Colab: the shared code, one notebook per question, the data, the fixed splits,
and every table and figure.

## Folder layout

| Path | Content |
|---|---|
| `colab/` | The notebooks, one per question (open them in Colab) |
| `src/` | Shared Python code imported by every notebook |
| `notebooks/source/` | The same notebooks as plain Python files (`# %%` cells) |
| `tools/` | `build_colab_notebooks.py` builds `colab/*.ipynb` from `notebooks/source/` |
| `data/raw/` | Downloaded datasets (fetched by the code, checked against a SHA-256 checksum) |
| `data/processed/` | Fixed train/validation/test split assignments |
| `tables/`, `figures/` | Working output folders shared by all notebooks |
| `tables/alt_temporal/`, `figures/alt_temporal/` | Outputs of the time-ordered re-runs |
| `results/<notebook>/` | **Final outputs of each notebook**, copied when it finishes, with `manifest.json` |

## Run order

Every notebook starts by mounting Google Drive and ends by copying its outputs to
`results/<notebook>/` and releasing the Colab runtime. Open a notebook, choose a CPU
runtime (High-RAM) and use **Runtime → Run all**.

| Order | Notebook | Needs | Writes |
|---|---|---|---|
| 1 | `Q1_data_preparation` | – | split `data/processed/hotel_split.csv`, `q1_*`, `environment.json` |
| 2 | `Q2_classification` | 1 | `q2_*`, `q2_final_configs.json` |
| 3 | `Q3_regression` | – | split `data/processed/crime_split.csv`, `q3_*`, `q3_final_configs.json` |
| 4 | `Q3b_regression_test_check` | 3 | `q3_test_check*` (regression test partition, run once) |
| 5 | `Q4_trees_ensembles` | 1, 2 | `q4_*`, `q4_final_configs.json` |
| 6 | `Q5_model_selection` | 1, 2, 5 | `q5_*`, `q5_frozen_candidates.json` |
| 7 | `Extra_temporal_Q2` | 1 | `alt_temporal/q2_*` |
| 8 | `Extra_temporal_Q4` | 7 | `alt_temporal/q4_*` |
| 9 | `Extra_temporal_comparison` | 2, 5, 7, 8 | `alt_*` |
| 10 | `Q5e_final_test` | 6 | `q5_final_test_*` (classification test partition, run once, last) |

Notebooks 1 and 3 do not depend on each other and may run at the same time; so may the
pairs 2/7 and 5/8.

## Final run: all notebooks in one runtime (`RUN_ALL_final`)

The development results come from `colab/RUN_ALL_final.ipynb` (built by
`tools/build_run_all_notebook.py`). Run it in a separate copy of the project because
it moves the supplied output folders, including the saved classification test outputs,
into an archive. The development run on one CPU High-RAM runtime:

1. moves the previous `tables/`, `figures/`, `results/` and `data/processed/` to
   `archive/<time>_previous_outputs/` (nothing is deleted) and restores only the outputs of
   `Q3b_regression_test_check`, which is not re-run;
2. executes notebooks 1, 2, 3, 5, 6, 7, 8, 9 of the table above in sequence with
   `jupyter nbconvert --execute`, each in a fresh kernel, saving every executed notebook to
   `results/<notebook>/<notebook>.ipynb`;
3. compares every new table and split file with the archived previous run
   (`results/RUN_ALL_final/reproducibility_check.csv`) and checks the regression
   configuration against the SHA-256 recorded by `Q3b_regression_test_check`;
4. writes `results/RUN_ALL_final/run_summary.json` (hardware, per-notebook minutes) and
   releases the runtime.

So every development result and timing comes from the same processor. No model is fitted
or scored on either test partition in this run; notebook 1 only hashes the classification
test rows to leave their copies out of its duplicate check.

## The two test partitions

- **Classification:** models are scored on it only by `Q5e_final_test`, after every other
  result is frozen; notebook 1 only hashes its rows for the duplicate check. The notebook
  refuses to run a second time.
- **Regression:** read only by `Q3b_regression_test_check`, once, after the Q3
  configurations were frozen. The notebook refuses to run a second time, and no
  modelling decision depends on its scores.

## Hardware and software

Each `results/<notebook>/manifest.json` records the runtime that produced the outputs
(CPU, number of vCPUs, RAM, Python and package versions), the start and end time and the
wall time; `results/RUN_ALL_final/run_log.json` records the runtime of the final run.
The development results come from one CPU High-RAM runtime (AMD EPYC 7B12, 8 vCPUs, 51 GB
RAM, Python 3.13.18) on 3 December 2026; `Q5e_final_test` ran on 4 December 2026 on the
same CPU type, and `Q3b_regression_test_check` ran on 2 December 2026 on its own runtime
(Intel Xeon @ 2.20 GHz).

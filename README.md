# CENG 463 Take-Home Midterm

The classification study uses the resort-hotel subset of Hotel Booking Demand.
The regression study uses Communities and Crime. This repository contains the
code, notebooks and saved experiment outputs. The course submission includes
the report in LaTeX and PDF. The loaders fetch missing raw datasets and verify
their SHA-256 checksums.

- [Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126)
- [Communities and Crime](https://doi.org/10.24432/C53W3X)

| Path | Contents |
|---|---|
| [colab/](colab/) | Runnable notebooks and Colab instructions |
| [notebooks/source/](notebooks/source/) | Python source of the notebooks |
| [src/](src/) | Splits, preprocessing, models and evaluation |
| [data/processed/](data/processed/) | Fixed split assignments (seed 42) |
| [tables/](tables/) and [figures/](figures/) | Saved results and figures |
| [results/](results/) | Executed notebooks, manifests and saved run artifacts |
| [requirements.txt](requirements.txt) | Colab package versions |

## Reproduce the development results

Copy the project to a separate Drive folder for reproduction as `MyDrive/CENG463_takehome`. In Colab, open
`colab/RUN_ALL_final.ipynb` on a CPU High-RAM runtime and select **Runtime → Run all**.
It runs Q1, Q2, Q3, Q4 and Q5 a–d, followed by the time-ordered sensitivity
notebooks. The driver moves the saved results, including the Q5e outputs, to its
archive before rerunning the development pipeline. The order and individual entry points are in the
[Colab instructions](colab/README.md). The main run used an AMD EPYC 7B12 CPU,
8 vCPUs, 51 GB RAM and Python 3.13.18. Manifests record the environment of each run.

For local reproduction, run from the project root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
bash tools/run_all.sh
bash tools/run_all.sh temporal
bash tools/run_all.sh compare
```

The local workflow writes into `tables/` and `figures/`. Use a separate copy of
the project to retain the supplied Colab artifacts.

## Frozen evaluations

`tables/q5_frozen_candidates.json` records the classification configurations and the
weighted selection rule. The saved Q5e run evaluates all frozen candidates in one
guarded notebook run and keeps the Decision Tree selected by that rule. The test
metrics are in `tables/q5_final_test_metrics.csv`. The regression test check uses
the fixed configurations stored with the executed `Q3b_regression_test_check`
notebook, with interpretation in the report limitations. The guarded notebooks keep
a run marker and will refuse to reopen the test data in the existing output folders.

## Build the report from the submission

The submission bundle contains the LaTeX sources and compiled PDF. From the
extracted bundle, use the installed Python environment and a TeX distribution
providing latexmk and pdflatex.

```bash
for f in tools/report_tables_*.py; do .venv/bin/python "$f"; done
(cd report && latexmk -pdf main.tex)
```

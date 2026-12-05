"""Build the Google Colab notebooks (one per question) from notebooks/source/*.py.

    python tools/build_colab_notebooks.py        (run from the project root)

Each Colab notebook = a short header + one setup cell + the cells of the source file.
The setup cell mounts Google Drive, where the whole project lives in
MyDrive/CENG463_takehome, so all notebooks share data, splits and results, and it
records the runtime (Python, packages, CPU) in the notebook output. Notebooks are
written to colab/ and are meant to be opened and run in Colab in the order of RUN_ORDER.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "colab"
OUT.mkdir(exist_ok=True)

DRIVE_FOLDER = "CENG463_takehome"

# (Colab notebook name, source file, split scheme, title)
RUN_ORDER = [
    ("Q1_data_preparation", "01_data_preparation", "stratified", "Question 1 – Data preparation, leakage, experimental design"),
    ("Q2_classification", "02_classification", "stratified", "Question 2 – Classification algorithms and error analysis"),
    ("Q3_regression", "03_regression", "stratified", "Question 3 – Regression, regularization, generalization"),
    ("Q3b_regression_test_check", "03b_regression_test_check", "stratified", "Question 3 – final check on the regression test partition (run once)"),
    ("Q4_trees_ensembles", "04_trees_ensembles", "stratified", "Question 4 – Decision trees, bagging, boosting"),
    ("Q5_model_selection", "05_model_selection", "stratified", "Question 5 (a–d) – Robustness, statistical comparison, model selection"),
    ("Extra_temporal_Q2", "02_classification", "temporal", "Sensitivity analysis – Question 2 on the time-ordered split"),
    ("Extra_temporal_Q4", "04_trees_ensembles", "temporal", "Sensitivity analysis – Question 4 on the time-ordered split"),
    ("Extra_temporal_comparison", "06_temporal_sensitivity", "stratified", "Sensitivity analysis – main study vs time-ordered split"),
    ("Q5e_final_test", "05b_final_test", "stratified", "Question 5e – Final evaluation on the untouched test partition (run once, last)"),
]

# Files each notebook produces (relative to the project folder); copied to results/<notebook>/.
OUTPUTS = {
    "Q1_data_preparation": ["tables/q1_*", "figures/q1_*", "tables/environment.json", "data/processed/hotel_split.csv"],
    "Q2_classification": ["tables/q2_*", "figures/q2_*"],
    "Q3_regression": ["tables/q3_*", "figures/q3_*", "data/processed/crime_split.csv"],
    "Q3b_regression_test_check": ["tables/q3_test_check*"],
    "Q4_trees_ensembles": ["tables/q4_*", "figures/q4_*"],
    "Q5_model_selection": ["tables/q5_*", "figures/q5_*"],
    "Extra_temporal_Q2": ["tables/alt_temporal/q2_*", "figures/alt_temporal/q2_*"],
    "Extra_temporal_Q4": ["tables/alt_temporal/q4_*", "figures/alt_temporal/q4_*"],
    "Extra_temporal_comparison": ["tables/alt_*", "figures/alt_*", "data/processed/hotel_split_temporal.csv"],
    "Q5e_final_test": ["tables/q5_final_test_*", "figures/q5_final_test_*"],
}
EXCLUDE = {"Q5_model_selection": ["q5_final_test_", "q5_dryrun_"]}

FINAL = '''# Save this notebook's outputs to Drive and release the Colab runtime (added by tools/build_colab_notebooks.py)
import glob, json, shutil
from pathlib import Path

NOTEBOOK = "{name}"
patterns = {patterns}
exclude = {exclude}
project = Path(PROJECT)
dest = project / "results" / NOTEBOOK
if dest.exists():
    shutil.rmtree(dest)
dest.mkdir(parents=True)
copied = []
for pattern in patterns:
    for path in sorted(project.glob(pattern)):
        if path.is_file() and not any(path.name.startswith(x) for x in exclude):
            target = dest / path.relative_to(project)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied.append(str(path.relative_to(project)))

# Save this notebook WITH its outputs (as executed so far) next to the results, so a
# browser disconnect cannot leave only an output-less copy. The outputs of this last
# cell are not in that copy. A failure here is reported but does not stop the copy.
executed = {{"saved": False, "path": None, "code_cells": None, "code_cells_with_outputs": None, "error": None}}
DRIVER = os.environ.get("CENG463_DRIVER") == "1"   # run by colab/RUN_ALL_final: nbconvert saves the notebook
try:
    if DRIVER:
        raise RuntimeError("run by the RUN_ALL_final driver: the executed notebook is written by nbconvert")
    from google.colab import _message
    reply = _message.blocking_request("get_ipynb", request="", timeout_sec=120)
    nb_json = reply["ipynb"] if isinstance(reply, dict) and "ipynb" in reply else None
    if not isinstance(nb_json, dict) or "cells" not in nb_json:
        raise RuntimeError(f"unexpected reply from the Colab frontend: {{type(reply).__name__}}")
    code_cells = [c for c in nb_json["cells"] if c.get("cell_type") == "code"]
    nb_path = dest / f"{{NOTEBOOK}}.ipynb"
    with open(nb_path, "w", encoding="utf-8") as fh:
        json.dump(nb_json, fh, indent=1, ensure_ascii=False)
    executed.update(saved=True, path=str(nb_path.relative_to(project)), code_cells=len(code_cells),
                    code_cells_with_outputs=sum(1 for c in code_cells if c.get("outputs")))
    print(f"executed notebook saved: {{nb_path}} "
          f"({{executed['code_cells_with_outputs']}}/{{len(code_cells)}} code cells with outputs)")
except Exception as exc:
    executed["error"] = f"{{type(exc).__name__}}: {{exc}}"
    print("WARNING: could not save the executed notebook with outputs:", executed["error"])
    print("         (the result files are still copied; save the notebook manually: File -> Save)")

mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
cpu = subprocess.run("grep -m1 'model name' /proc/cpuinfo", shell=True, capture_output=True, text=True).stdout.split(":")[-1].strip()
manifest = {{
    "notebook": NOTEBOOK + ".ipynb",
    "split_scheme": os.environ.get("CENG463_SPLIT_SCHEME", "stratified"),
    "started_utc": COLAB_STARTED,
    "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "wall_time_minutes": round((time.time() - COLAB_T0) / 60, 1),
    "runtime": {{"platform": "Google Colab", "cpu": cpu, "vcpus": os.cpu_count(), "ram_gb": mem_gb,
                 "python": platform.python_version(),
                 "packages": {{p: metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl")}}}},
    "executed_notebook": executed,
    "files": copied,
}}
(dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n")
print(f"{{len(copied)}} files copied to {{dest}}")
print(json.dumps({{k: v for k, v in manifest.items() if k != "files"}}, indent=2))

# Release the runtime so it stops using compute units. The notebook (with its outputs) is
# saved to Drive by the Colab page; wait a moment so the last outputs are recorded first.
if DRIVER:
    print("run by the RUN_ALL_final driver: the runtime stays assigned for the next notebook")
else:
    time.sleep(20)
    from google.colab import runtime
    runtime.unassign()
'''

SETUP = '''# Colab setup (added by tools/build_colab_notebooks.py)
import os, sys, platform, subprocess, time, datetime
from importlib import metadata

COLAB_T0 = time.time()
COLAB_STARTED = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

from google.colab import drive

if not os.path.isdir("/content/drive/MyDrive"):     # already mounted when run by RUN_ALL_final
    drive.mount("/content/drive")
PROJECT = "/content/drive/MyDrive/{folder}"
os.chdir(f"{{PROJECT}}/notebooks")          # the notebook code imports ../src
{scheme_line}
print("project:", PROJECT, "| split scheme:", os.environ.get("CENG463_SPLIT_SCHEME", "stratified"))
print("python", platform.python_version(), "|", os.cpu_count(), "vCPU |",
      subprocess.run("grep -m1 'model name' /proc/cpuinfo", shell=True, capture_output=True, text=True).stdout.split(":")[-1].strip())
for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl"):
    print(f"  {{pkg}} {{metadata.version(pkg)}}")
'''


def source_cells(path: Path) -> list:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if not text:
            return
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in text.split("\n")]
            cells.append(nbformat.v4.new_markdown_cell("\n".join(lines)))
        else:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in path.read_text().split("\n"):
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        else:
            buf.append(line)
    flush()
    return cells


def build(name: str, source: str, scheme: str, title: str) -> Path:
    scheme_line = (
        'os.environ["CENG463_SPLIT_SCHEME"] = "temporal"   # must be set before src is imported'
        if scheme == "temporal"
        else 'os.environ.pop("CENG463_SPLIT_SCHEME", None)       # main study: fixed stratified split'
    )
    header = nbformat.v4.new_markdown_cell(
        f"# {title}\n\n"
        f"Colab notebook `{name}`, built from `notebooks/source/{source}.py`. "
        f"Run it top to bottom (**Runtime → Run all**) on a CPU runtime. The project folder "
        f"`MyDrive/{DRIVE_FOLDER}` holds the shared code (`src/`), the data, the fixed splits "
        f"and every table and figure; notebooks must be run in the order given in the README."
    )
    setup = nbformat.v4.new_code_cell(SETUP.format(folder=DRIVE_FOLDER, scheme_line=scheme_line))
    final_md = nbformat.v4.new_markdown_cell(
        "## Save outputs to Drive and release the runtime\n\n"
        f"Copies this notebook's tables and figures to `MyDrive/{DRIVE_FOLDER}/results/{name}/` with a "
        "`manifest.json` (start and end time, wall time, CPU, RAM, Python and package versions, list of "
        "files) and a copy of this notebook with its outputs (`" + name + ".ipynb`), then releases "
        "the Colab runtime."
    )
    final = nbformat.v4.new_code_cell(
        FINAL.format(name=name, patterns=repr(OUTPUTS[name]), exclude=repr(EXCLUDE.get(name, [])))
    )
    nb = nbformat.v4.new_notebook(
        cells=[header, setup] + source_cells(ROOT / "notebooks" / "source" / f"{source}.py") + [final_md, final]
    )
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "name": f"{name}.ipynb", "machine_shape": "hm"}
    out = OUT / f"{name}.ipynb"
    nbformat.write(nb, out)
    return out


if __name__ == "__main__":
    for i, row in enumerate(RUN_ORDER, start=1):
        path = build(*row)
        print(f"{i:2d}. {path.relative_to(ROOT)}")

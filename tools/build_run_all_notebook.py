"""Build colab/RUN_ALL_final.ipynb: the final run of the whole study in ONE Colab runtime.

    python tools/build_run_all_notebook.py        (run from the project root)

Why one runtime: Colab assigns the processor per session, so running the notebooks
one by one can mix processors. The driver executes every study notebook in sequence on
the same machine (with nbconvert, in a fresh kernel each), so all results, and in
particular all timing measurements, come from one processor without contention.

What it does, in order:
 1. mounts Drive, records the hardware;
 2. moves the previous outputs (tables/, figures/, results/, data/processed/) on Drive
    to archive/<timestamp>_previous_outputs/ and restores only the outputs of the two
    notebooks that are NOT re-run (Q3b_regression_test_check: the regression test
    check, run once; Q5e_final_test has not been run);
 3. executes, in dependency order, Q1, Q2, Q3, Q4, Q5, Extra_temporal_Q2,
    Extra_temporal_Q4, Extra_temporal_comparison; each executed notebook (with all
    outputs) is written to results/<notebook>/<notebook>.ipynb;
 4. reproducibility check: compares every new table (.csv/.json) with the archived
    previous run and writes results/RUN_ALL_final/reproducibility_check.csv;
 5. writes results/RUN_ALL_final/run_summary.json and releases the runtime.
It never runs Q3b_regression_test_check or Q5e_final_test (the test partitions).
"""

from __future__ import annotations

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab" / "RUN_ALL_final.ipynb"

ORDER = [
    "Q1_data_preparation",
    "Q2_classification",
    "Q3_regression",
    "Q4_trees_ensembles",
    "Q5_model_selection",
    "Extra_temporal_Q2",
    "Extra_temporal_Q4",
    "Extra_temporal_comparison",
]

CELLS = [
    ("md", """# Final run of the whole study in one Colab runtime

Runs every study notebook in sequence on **one** machine (same processor for all results and
timings), after moving the previous outputs to `archive/` on Drive, and then checks that the
new tables reproduce the previous run. It does **not** run `Q3b_regression_test_check` or
`Q5e_final_test`. Use a CPU runtime with High-RAM and **Runtime → Run all**; keep the tab open."""),
    ("code", """import os, sys, json, time, shutil, datetime, subprocess, platform
from pathlib import Path
from importlib import metadata
from google.colab import drive

drive.mount("/content/drive")
PROJECT = Path("/content/drive/MyDrive/CENG463_takehome")
RUN_DIR = PROJECT / "results" / "RUN_ALL_final"
STAMP = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H%MZ")
ORDER = {order!r}
cpu = subprocess.run("grep -m1 'model name' /proc/cpuinfo", shell=True, capture_output=True, text=True).stdout.split(":")[-1].strip()
HARDWARE = {{"cpu": cpu, "vcpus": os.cpu_count(),
            "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1),
            "python": platform.python_version(),
            "packages": {{p: metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl", "nbconvert")}}}}
print(json.dumps(HARDWARE, indent=2))"""),
    ("md", "## 1. Archive the previous outputs (nothing is deleted)"),
    ("code", """ARCHIVE = PROJECT / "archive" / f"{{STAMP}}_previous_outputs"
ARCHIVE.mkdir(parents=True, exist_ok=False)
for rel in ("tables", "figures", "results", "data/processed"):
    src = PROJECT / rel
    if src.exists():
        dst = ARCHIVE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    (PROJECT / rel).mkdir(parents=True, exist_ok=True)

# Outputs of the notebook that is NOT re-run: the regression test check (run once, 2 Dec).
for f in (ARCHIVE / "tables").glob("q3_test_check*"):
    shutil.copy2(f, PROJECT / "tables" / f.name)
if (ARCHIVE / "results" / "Q3b_regression_test_check").exists():
    shutil.copytree(ARCHIVE / "results" / "Q3b_regression_test_check", PROJECT / "results" / "Q3b_regression_test_check")
# The raw data (data/raw) stays in place; the splits are recreated by Q1 and Q3.
print("previous outputs moved to", ARCHIVE)
print("restored:", sorted(p.name for p in (PROJECT / "tables").iterdir()))"""),
    ("md", "## 2. Run every study notebook in sequence on this machine"),
    ("code", """RUN_DIR.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, CENG463_DRIVER="1")
env.pop("CENG463_SPLIT_SCHEME", None)
log = []
for name in ORDER:
    dest = PROJECT / "results" / name
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"== {{name}}  started {{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}} UTC", flush=True)
    proc = subprocess.run(
        ["jupyter", "nbconvert", "--to", "notebook", "--execute",
         "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
         "--output-dir", str(dest), "--output", f"{{name}}.ipynb",
         str(PROJECT / "colab" / f"{{name}}.ipynb")],
        env=env, capture_output=True, text=True)
    minutes = round((time.time() - t0) / 60, 1)
    ok = proc.returncode == 0
    entry = {{"notebook": name, "ok": ok, "minutes": minutes}}
    if not ok:
        entry["error_tail"] = (proc.stderr or proc.stdout)[-3000:]
    log.append(entry)
    print(f"   {{'OK' if ok else 'FAILED'}} in {{minutes}} min", flush=True)
    # record in the notebook's manifest that the driver saved the executed notebook
    mpath = dest / "manifest.json"
    if ok and mpath.exists():
        m = json.loads(mpath.read_text())
        m["executed_notebook"] = {{"saved": True, "path": f"results/{{name}}/{{name}}.ipynb", "by": "RUN_ALL_final (nbconvert)"}}
        m["driver_run"] = STAMP
        mpath.write_text(json.dumps(m, indent=2) + "\\n")
    (RUN_DIR / "run_log.json").write_text(json.dumps({{"stamp": STAMP, "hardware": HARDWARE, "runs": log}}, indent=2) + "\\n")
    if not ok:
        print(entry["error_tail"])
        raise RuntimeError(f"{{name}} failed; later notebooks depend on it, so the run stops here")"""),
    ("md", "## 3. Reproducibility check against the previous run"),
    ("code", """import numpy as np, pandas as pd

def compare_csv(new, old):
    a, b = pd.read_csv(new), pd.read_csv(old)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return "structure changed", np.nan
    num = a.select_dtypes("number").columns
    other = [c for c in a.columns if c not in num]
    same_text = a[other].astype(str).equals(b[other].astype(str))
    diff = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
    if not same_text:
        return "text differs", diff
    return ("identical" if diff == 0 else "numeric difference"), diff

CLOCK_KEYS = {{"frozen_at", "created_at", "timestamp", "started", "finished", "seconds", "wall_seconds", "fit_seconds", "predict_seconds"}}

def strip_clock(x):
    if isinstance(x, dict):
        return {{k: strip_clock(v) for k, v in x.items() if k not in CLOCK_KEYS and "time" not in k.lower()}}
    if isinstance(x, list):
        return [strip_clock(v) for v in x]
    return x

def compare_json(new, old):
    a, b = json.loads(new.read_text()), json.loads(old.read_text())
    if a == b:
        return "identical", 0.0
    return ("identical apart from clock fields" if strip_clock(a) == strip_clock(b) else "content differs"), np.nan

rows = []
for folder in ("tables", "data/processed"):
    for new in sorted(p for p in (PROJECT / folder).rglob("*") if p.suffix in (".csv", ".json")):
        rel = f"{{folder}}/{{new.relative_to(PROJECT / folder)}}"
        old = ARCHIVE / rel
        if not old.exists():
            rows.append({{"table": rel, "status": "new (no previous file)", "max_abs_diff": np.nan}}); continue
        try:
            status, diff = compare_csv(new, old) if new.suffix == ".csv" else compare_json(new, old)
        except Exception as exc:
            status, diff = f"not comparable: {{exc}}", np.nan
        rows.append({{"table": rel, "status": status, "max_abs_diff": diff}})
    for old in sorted(p for p in (ARCHIVE / folder).rglob("*") if p.suffix in (".csv", ".json")):
        rel = f"{{folder}}/{{old.relative_to(ARCHIVE / folder)}}"
        if not (PROJECT / rel).exists():
            rows.append({{"table": rel, "status": "missing in the new run", "max_abs_diff": np.nan}})
# the regression test-check record names the frozen Q3 configuration: it must match the re-run
rec = ARCHIVE / "tables" / "q3_test_check_run.json"
if rec.exists() and (PROJECT / "tables" / "q3_final_configs.json").exists():
    import hashlib
    same = json.loads(rec.read_text())["q3_final_configs_sha256"] == hashlib.sha256((PROJECT / "tables" / "q3_final_configs.json").read_bytes()).hexdigest()
    rows.append({{"table": "q3_final_configs.json sha256 vs the Q3b record", "status": "identical" if same else "differs", "max_abs_diff": np.nan}})
check = pd.DataFrame(rows)
TIMING = check["table"].str.contains("timing|time|run_|cv_seconds|manifest", regex=True)
check["timing_or_clock"] = TIMING
check.to_csv(RUN_DIR / "reproducibility_check.csv", index=False)
print(check.groupby(["timing_or_clock", "status"]).size())
print("largest non-timing differences:")
print(check[~TIMING].sort_values("max_abs_diff", ascending=False).head(15).to_string())"""),
    ("md", "## 4. Summary and release the runtime"),
    ("code", """summary = {{"stamp": STAMP, "hardware": HARDWARE, "runs": log,
           "archived_previous_outputs": str(ARCHIVE.relative_to(PROJECT)),
           "not_run": ["Q3b_regression_test_check (regression test check, run once on 2 Dec)", "Q5e_final_test (final classification test, not yet run)"],
           "reproducibility": check["status"].value_counts().to_dict()}}
(RUN_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\\n")
print(json.dumps(summary, indent=2))
time.sleep(20)
from google.colab import runtime
runtime.unassign()"""),
]


def main() -> None:
    cells = []
    for kind, text in CELLS:
        text = text.replace("{order!r}", repr(ORDER)).replace("{{", "{").replace("}}", "}")
        cells.append(nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["colab"] = {"provenance": [], "name": "RUN_ALL_final.ipynb", "machine_shape": "hm"}
    nbformat.write(nb, OUT)
    for c in cells:
        if c.cell_type == "code":
            compile(c.source, "cell", "exec")
    print("written", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()

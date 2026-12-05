"""Shared configuration: one seed and one set of paths for every experiment."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

SEED = 42

# Which train/validation split the classification notebooks use.
#   "stratified" (default): the fixed stratified random split of notebook 01.
#   "temporal":             sensitivity analysis. The same development rows are
#                           re-split by arrival date (earliest 75% -> train,
#                           latest 25% -> validation). The test partition is
#                           not available under this scheme.
# Set with the environment variable CENG463_SPLIT_SCHEME before starting Python.
SCHEME = os.environ.get("CENG463_SPLIT_SCHEME", "stratified")
if SCHEME not in ("stratified", "temporal"):
    raise ValueError(f"Unknown CENG463_SPLIT_SCHEME: {SCHEME!r}")

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

# Outputs of the alternative scheme never overwrite the main results.
_SUBDIR = "" if SCHEME == "stratified" else f"alt_{SCHEME}"
FIGURES = ROOT / "figures" / _SUBDIR
TABLES = ROOT / "tables" / _SUBDIR

for _dir in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES):
    _dir.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Seed Python and NumPy global generators.

    scikit-learn estimators and splitters do not read the global state
    reliably, so always pass ``random_state=SEED`` to them as well.
    """
    random.seed(seed)
    np.random.seed(seed)


def save_fig(fig, name: str) -> Path:
    """Save a matplotlib figure as PDF (for LaTeX) and PNG (for quick viewing)."""
    pdf_path = FIGURES / f"{name}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=200)
    return pdf_path


def save_table(df, name: str, float_format: str = "%.4f", index: bool = True) -> Path:
    """Save a DataFrame as CSV (raw values) and as a LaTeX tabular for the report."""
    csv_path = TABLES / f"{name}.csv"
    df.to_csv(csv_path, index=index)
    # escape=True so that "_" and "%" in column names and values compile in LaTeX.
    df.to_latex(TABLES / f"{name}.tex", float_format=float_format, index=index, escape=True)
    return csv_path


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(obj, name: str) -> Path:
    """Save a machine-readable result (e.g. selected hyperparameters)."""
    path = TABLES / f"{name}.json"
    path.write_text(json.dumps(_jsonable(obj), indent=2) + "\n")
    return path


def load_json(name: str):
    path = TABLES / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the notebook that writes it first.")
    return json.loads(path.read_text())

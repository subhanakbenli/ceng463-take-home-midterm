"""Helpers for the scripts that turn saved result files into LaTeX tables.

The report never contains hand-typed tables: each ``tools/report_tables_*.py``
script reads ``tables/*.csv|json`` and writes ``report/generated/<name>.tex``,
which the report includes with ``\\gen{<name>}``.

    python tools/report_tables_q2.py        (run from the project root)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLES = ROOT / "tables"
ALT_TABLES = TABLES / "alt_temporal"
GENERATED = ROOT / "report" / "generated"
GENERATED.mkdir(parents=True, exist_ok=True)

_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
}


def esc(text) -> str:
    """Escape a plain string for LaTeX text mode."""
    return "".join(_ESCAPES.get(ch, ch) for ch in str(text))


def read_csv(name: str, alt: bool = False, **kwargs) -> pd.DataFrame:
    """Read tables/<name>.csv (or tables/alt_temporal/<name>.csv with alt=True)."""
    return pd.read_csv((ALT_TABLES if alt else TABLES) / f"{name}.csv", **kwargs)


def read_json(name: str, alt: bool = False):
    return json.loads(((ALT_TABLES if alt else TABLES) / f"{name}.json").read_text())


def fmt(value, digits: int = 3) -> str:
    """Format one cell: floats with fixed digits, ints with thousands separators."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "--"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) or (hasattr(value, "dtype") and "int" in str(value.dtype)):
        return f"{int(value):,}"
    if isinstance(value, float) or (hasattr(value, "dtype") and "float" in str(value.dtype)):
        return f"{float(value):.{digits}f}"
    return esc(value)


def pm(mean, std, digits: int = 3) -> str:
    """'mean ± std' in math mode."""
    return f"${float(mean):.{digits}f} \\pm {float(std):.{digits}f}$"


def write_tabular(
    name: str,
    header: list[str],
    rows: list[list[str]],
    column_format: str,
    bold_rows: tuple[int, ...] = (),
) -> Path:
    """Write a booktabs tabular to report/generated/<name>.tex.

    ``header`` and ``rows`` hold LaTeX-ready strings (use ``esc`` / ``fmt`` / ``pm``).
    The file contains only the tabular; the caption, label and table float stay
    in the section file so the text and its table are edited together.
    """
    lines = [f"\\begin{{tabular}}{{{column_format}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, row in enumerate(rows):
        cells = [f"\\textbf{{{c}}}" if i in bold_rows and not c.startswith("$") else c for c in row]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    path = GENERATED / f"{name}.tex"
    path.write_text("\n".join(lines))
    return path


def frame_to_tabular(
    name: str,
    df: pd.DataFrame,
    column_format: str | None = None,
    digits: int | dict[str, int] = 3,
    header: list[str] | None = None,
    index: bool = False,
) -> Path:
    """Convenience wrapper: format every cell of a DataFrame and write it."""
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    rows = []
    for _, r in df.iterrows():
        row = []
        for c in cols:
            d = digits.get(c, 3) if isinstance(digits, dict) else digits
            row.append(fmt(r[c], d))
        rows.append(row)
    head = header if header is not None else [esc(c) for c in cols]
    if column_format is None:
        column_format = "".join("l" if df[c].dtype == object else "r" for c in cols)
    return write_tabular(name, head, rows, column_format)

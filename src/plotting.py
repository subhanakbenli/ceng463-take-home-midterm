"""One plotting style for every figure in the report."""

from __future__ import annotations

import matplotlib as mpl

# Categorical colours, always assigned in this order (colour-blind checked).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
RED = "#e34948"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]

# One fixed colour per model in every figure of Questions 2, 4 and 5, so a
# model keeps its colour from plot to plot. The dummy baseline is drawn grey.
MODEL_COLORS = {
    "logreg": BLUE,
    "nb": ORANGE,
    "knn": AQUA,
    "tree": YELLOW,
    "rf": MAGENTA,
    "adaboost": GREEN,
    "gb": VIOLET,
    "dummy": "#8a8985",
}

# One fixed marker per model, so models stay distinguishable in greyscale print
# and for colour-blind readers when several lines share a plot.
MODEL_MARKERS = {
    "logreg": "o",
    "nb": "s",
    "knn": "^",
    "tree": "D",
    "rf": "v",
    "adaboost": "P",
    "gb": "X",
    "dummy": "",
}

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": TEXT,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.markersize": 7,
            "font.size": 10,
            "figure.dpi": 110,
        }
    )

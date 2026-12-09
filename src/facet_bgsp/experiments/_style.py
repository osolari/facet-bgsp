"""Shared figure style for the P1 (BGSP) drivers.

Full black box on every axis, black ticks and labels, and the programme
palette (steelblue, forestgreen, black, crimson, goldenrod).
"""

from __future__ import annotations

from typing import Any

PALETTE: tuple[str, ...] = ("steelblue", "crimson", "forestgreen", "goldenrod", "black")

METHOD_COLORS: dict[str, str] = {
    "asum": "steelblue",
    "asq": "crimson",
    "published": "goldenrod",
    "refit": "forestgreen",
    "afull": "steelblue",
    "asafe": "crimson",
    "theory": "black",
    "observed": "forestgreen",
}

METHOD_LABELS: dict[str, str] = {
    "asum": "A-SUM",
    "asq": "A-SQ",
    "published": "published (normalise, then mask)",
    "refit": "mask-first refit",
    "afull": "polar ascent",
    "asafe": "safeguarded polar ascent",
    "theory": "theory",
    "observed": "observed",
}


# Type sizes in points. ``print`` is for figures drawn at their printed width
# (``PRINT_WIDTH`` inches, the manuscript's text width), so that the smallest
# text is 7.5 pt on the page; ``screen`` is the older, larger ladder.
PRINT_WIDTH = 6.1
_SIZES = {
    "print": {"base": 8.0, "title": 8.5, "tick": 7.5, "legend": 7.5, "line": 1.2, "marker": 4},
    "screen": {"base": 11.0, "title": 12.0, "tick": 11.0, "legend": 9.0, "line": 1.6, "marker": 5},
}


def apply_style(size: str = "screen") -> None:
    """Select the Agg backend and set rcParams. Call once per driver.

    Text is set in Computer Modern (sans for words, roman for mathematics) to
    match the manuscript.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = _SIZES[size]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["cmss10", "DejaVu Sans"],
            "mathtext.fontset": "cm",
            "axes.unicode_minus": True,
            "axes.formatter.use_mathtext": True,
            "font.size": z["base"],
            "axes.titlesize": z["title"],
            "axes.labelsize": z["base"],
            "xtick.labelsize": z["tick"],
            "ytick.labelsize": z["tick"],
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "axes.linewidth": 1.0,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.prop_cycle": matplotlib.cycler(color=list(PALETTE)),
            "xtick.color": "black",
            "ytick.color": "black",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": True,
            "legend.edgecolor": "black",
            "legend.fontsize": z["legend"],
            "lines.linewidth": z["line"],
            "lines.markersize": z["marker"],
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "figure.dpi": 100,
        }
    )


def full_spines(ax: Any) -> None:
    """Draw all four spines in black (idempotent)."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(1.0)


def decade_ticks(ax: Any, axis: str = "y") -> None:
    """Label a log axis ``10^{k}`` in mathematics type (the default label uses the
    text font, which has no minus sign in Computer Modern Sans)."""
    import math

    from matplotlib.ticker import FuncFormatter

    def label(v: float, _pos: int) -> str:
        if v <= 0:
            return ""
        e = math.log10(v)
        return f"$10^{{{round(e)}}}$" if abs(e - round(e)) < 1e-9 else ""

    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(FuncFormatter(label))

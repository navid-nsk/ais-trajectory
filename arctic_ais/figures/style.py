"""Uniform style helpers for the Arctic ships report figures.

All six figure scripts import COLORS / setup_style / panel_label from here.
Keep the palette small (5-6 swatches) and consistent across every figure.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Palette (sampled from example_figure.pdf)
# ---------------------------------------------------------------------------
COLORS = {
    "teal_dark": "#1c5f5a",
    "teal_light": "#a8d8cf",
    "cream": "#f5e8c8",
    "red_warm": "#8a3b2a",
    "gray": "#666666",
    "navy": "#1a3a5c",
    "purple": "#3d2e6b",
}

# Categorical order for grouped/stacked charts (gentle on the eye)
CATEGORICAL_ORDER = [
    COLORS["teal_dark"],
    COLORS["teal_light"],
    COLORS["cream"],
    COLORS["red_warm"],
    COLORS["navy"],
    COLORS["purple"],
    COLORS["gray"],
]


def setup_style() -> None:
    """Apply uniform mpl rcParams. Call at top of every figure script."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "black",
            "axes.grid": False,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "black",
            "legend.fontsize": 8,
        }
    )


def panel_label(ax, letter: str, x: float = -0.10, y: float = 1.06) -> None:
    """Bold a/b/c/d label above the upper-left of a chart panel."""
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def black_box(ax) -> None:
    """Force all four spines on, black, thin. (Already default after setup_style.)"""
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(True)
        ax.spines[s].set_color("black")
        ax.spines[s].set_linewidth(0.8)
    ax.grid(False)


def save_fig(fig, name: str, out_dir: str = "reports/figures") -> tuple[str, str]:
    """Save both PNG (300 dpi) and PDF, return (png_path, pdf_path)."""
    import os

    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, f"{name}.png")
    pdf = os.path.join(out_dir, f"{name}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    return png, pdf

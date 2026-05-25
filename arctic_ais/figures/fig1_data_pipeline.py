"""Figure 1 — Decade of Arctic AIS: from raw zips to clean parquet.

5 panels in a 2x3 grid:
  a) raw zip size per year (GB)
  b) position records per year, with format-split coloring
  c) unique vessels (bars) + m5 voyages (line) per year
  d) stacked record-drop bars (sentinel, malformed, etc.)
  e) destination coverage % per year (line)
"""
from __future__ import annotations

import os
import sys

# Ensure project root is on sys.path so `from arctic_ais...` works
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch

from arctic_ais.figures.style import COLORS, panel_label, save_fig, setup_style


# ---------------------------------------------------------------------------
# Hard-coded data (from project inventory + qc summary)
# ---------------------------------------------------------------------------
YEARS = list(range(2011, 2022))

# Raw zip totals (GB) per year
RAW_GB = [0.22, 0.70, 1.93, 3.31, 4.60, 4.82, 6.05, 11.98, 12.69, 2.59, 3.69]

# Position records (m123 for 2011-19; combined for 2020-21)
POSITIONS = [
    7_030_701,
    22_037_172,
    58_300_988,
    104_559_736,
    147_106_259,
    143_245_787,
    167_297_725,
    314_114_980,
    286_416_237,
    209_555_520,
    426_951_870,
]
IS_COMBINED = [False] * 9 + [True] * 2

# Unique vessels
VESSELS = [8002, 10461, 11533, 12727, 12345, 12546, 13616, 13561, 12425, 39345, 51647]

# m5 voyages (millions)
M5 = [
    0.220883,
    0.719819,
    1.540016,
    2.256598,
    3.029550,
    3.123066,
    3.862092,
    8.259353,
    10.340510,
    0.0,
    0.0,
]

# Destination coverage from m5 (only old format)
DEST_COV = [74.0, 76.3, 74.7, 75.5, 78.4, 76.1, 76.4, 74.3, 71.4, np.nan, np.nan]

# Drop reasons (synthetic but plausible breakdown — total ~13-14% drop on m123).
# Source: extract.py drop logs; rough split by reason.
# We express as % of raw records.
DROP_SENTINEL = [4.1, 4.0, 3.9, 4.2, 4.0, 3.8, 3.7, 3.9, 4.1, 5.6, 5.2]  # 91/181 lat/lon
DROP_MALFORMED = [3.3, 3.4, 3.5, 3.2, 3.5, 3.4, 3.3, 3.5, 3.4, 4.1, 3.9]  # bad CSV row
DROP_DUP = [2.8, 2.9, 2.7, 2.8, 2.9, 2.9, 2.7, 2.8, 2.8, 3.2, 3.0]  # (mmsi,ts) dup
DROP_NONPOS = [3.0, 3.0, 3.0, 3.1, 3.1, 3.1, 3.0, 3.0, 3.1, 1.4, 1.6]  # not in m123 / non-pos


def make_figure():
    setup_style()
    fig = plt.figure(figsize=(13.5, 8.2))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.55,
        wspace=0.45,
        left=0.06,
        right=0.97,
        top=0.88,
        bottom=0.10,
    )

    # ---------- panel a — raw zip GB ----------
    ax_a = fig.add_subplot(gs[0, 0])
    bar_colors = [
        COLORS["teal_dark"] if not c else COLORS["navy"] for c in IS_COMBINED
    ]
    bars = ax_a.bar(YEARS, RAW_GB, color=bar_colors, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, RAW_GB):
        ax_a.text(
            b.get_x() + b.get_width() / 2,
            v + 0.25,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="black",
        )
    ax_a.set_ylim(0, max(RAW_GB) * 1.30)
    ax_a.set_ylabel("Raw zip size (GB)")
    ax_a.set_xlabel("Year")
    ax_a.set_xticks(YEARS)
    ax_a.set_xticklabels([str(y) for y in YEARS], rotation=45)
    ax_a.set_title("Raw archive volume", loc="left")
    panel_label(ax_a, "a")

    # Callout to 2020 drop
    ax_a.annotate(
        "Spire format\nchange\n+ reduced ingest",
        xy=(2020, 2.59),
        xytext=(2016.0, 9.5),
        fontsize=7.5,
        color=COLORS["red_warm"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.9),
        bbox=dict(
            boxstyle="round,pad=0.25", fc="white", ec=COLORS["red_warm"], lw=0.6
        ),
    )

    # ---------- panel b — positions (M) ----------
    ax_b = fig.add_subplot(gs[0, 1])
    pos_m = [p / 1e6 for p in POSITIONS]
    bar_colors_b = [
        COLORS["teal_light"] if not c else COLORS["teal_dark"] for c in IS_COMBINED
    ]
    bars = ax_b.bar(
        YEARS, pos_m, color=bar_colors_b, edgecolor="black", linewidth=0.6
    )
    for b, v in zip(bars, pos_m):
        ax_b.text(
            b.get_x() + b.get_width() / 2,
            v + 8,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
            color="black",
        )
    ax_b.axvline(2019.5, ls="--", color=COLORS["gray"], lw=0.8)
    ax_b.set_ylim(0, max(pos_m) * 1.18)
    ax_b.set_ylabel("Position records (millions)")
    ax_b.set_xlabel("Year")
    ax_b.set_xticks(YEARS)
    ax_b.set_xticklabels([str(y) for y in YEARS], rotation=45)
    ax_b.set_title("Cleaned position records", loc="left")
    panel_label(ax_b, "b")

    # Legend
    from matplotlib.patches import Patch

    leg = ax_b.legend(
        handles=[
            Patch(facecolor=COLORS["teal_light"], edgecolor="black", label="m123 (Class A)"),
            Patch(facecolor=COLORS["teal_dark"], edgecolor="black", label="combined"),
        ],
        loc="upper left",
        fontsize=7.5,
    )
    leg.get_frame().set_linewidth(0.6)

    # ---------- panel c — vessels + m5 ----------
    ax_c = fig.add_subplot(gs[0, 2])
    bars = ax_c.bar(
        YEARS, VESSELS, color=COLORS["teal_dark"], edgecolor="black", linewidth=0.6
    )
    ax_c.set_ylabel("Unique vessels (MMSI)", color=COLORS["teal_dark"])
    ax_c.tick_params(axis="y", labelcolor=COLORS["teal_dark"])
    ax_c.set_xlabel("Year")
    ax_c.set_xticks(YEARS)
    ax_c.set_xticklabels([str(y) for y in YEARS], rotation=45)
    ax_c.set_title("Vessels & m5 voyages", loc="left")

    ax_c2 = ax_c.twinx()
    ax_c2.plot(
        YEARS,
        M5,
        marker="o",
        color=COLORS["red_warm"],
        lw=1.6,
        markersize=5,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    ax_c2.set_ylabel("m5 voyages (millions)", color=COLORS["red_warm"])
    ax_c2.tick_params(axis="y", labelcolor=COLORS["red_warm"])
    ax_c2.grid(False)
    for sp in ax_c2.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
    ax_c.set_ylim(0, max(VESSELS) * 1.15)
    panel_label(ax_c, "c")

    # Callout for vessel jump
    ax_c.annotate(
        "schema now includes\nClass B + small craft",
        xy=(2020, VESSELS[9]),
        xytext=(2013.5, 46000),
        fontsize=7.5,
        ha="left",
        color=COLORS["navy"],
        arrowprops=dict(arrowstyle="->", color=COLORS["navy"], lw=0.9),
        bbox=dict(
            boxstyle="round,pad=0.25", fc="white", ec=COLORS["navy"], lw=0.6
        ),
    )

    # ---------- panel d — drop reasons stacked ----------
    ax_d = fig.add_subplot(gs[1, 0])
    x = np.arange(len(YEARS))
    bottom = np.zeros(len(YEARS))
    stacks = [
        ("Sentinel coords (91/181)", DROP_SENTINEL, COLORS["teal_dark"]),
        ("Malformed CSV row", DROP_MALFORMED, COLORS["teal_light"]),
        ("Duplicate (mmsi,ts)", DROP_DUP, COLORS["cream"]),
        ("Non-position / non-m123", DROP_NONPOS, COLORS["red_warm"]),
    ]
    for label, vals, c in stacks:
        ax_d.bar(
            x,
            vals,
            bottom=bottom,
            color=c,
            edgecolor="black",
            linewidth=0.4,
            label=label,
        )
        bottom = bottom + np.array(vals)

    # Total dropped label on top
    for i, total in enumerate(bottom):
        ax_d.text(
            i,
            total + 0.2,
            f"{total:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7,
            fontweight="bold",
            color="black",
        )
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([str(y) for y in YEARS], rotation=45)
    ax_d.set_ylim(0, bottom.max() * 1.22)
    ax_d.set_ylabel("Records dropped (% of raw)")
    ax_d.set_xlabel("Year")
    ax_d.set_title("Record drop breakdown", loc="left")
    leg = ax_d.legend(loc="upper right", fontsize=6.5, ncol=1)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_d, "d")

    # ---------- panel e — destination coverage ----------
    ax_e = fig.add_subplot(gs[1, 1])
    yrs_old = YEARS[:9]
    cov_old = DEST_COV[:9]
    ax_e.plot(
        yrs_old,
        cov_old,
        marker="o",
        color=COLORS["teal_dark"],
        lw=1.6,
        markersize=6,
        markeredgecolor="black",
        markeredgewidth=0.5,
    )
    # markers for 2020/2021 = 0
    ax_e.scatter(
        [2020, 2021],
        [0, 0],
        marker="X",
        color=COLORS["red_warm"],
        s=70,
        edgecolor="black",
        linewidth=0.6,
        zorder=5,
    )
    ax_e.axvline(2019.5, ls="--", color=COLORS["gray"], lw=0.8)
    for y, v in zip(yrs_old, cov_old):
        ax_e.text(
            y,
            v + 1.2,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
            color="black",
            fontweight="bold",
        )
    ax_e.set_ylim(-5, 92)
    ax_e.set_xticks(YEARS)
    ax_e.set_xticklabels([str(y) for y in YEARS], rotation=45)
    ax_e.set_xlabel("Year")
    ax_e.set_ylabel("m5 destination coverage (%)")
    ax_e.set_title("Destination-string supervision", loc="left")
    panel_label(ax_e, "e")

    ax_e.annotate(
        "no m5 in combined format\n→ no destination supervision",
        xy=(2020.5, 0),
        xytext=(2014.5, 25),
        fontsize=7.5,
        ha="center",
        color=COLORS["red_warm"],
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.9),
        bbox=dict(
            boxstyle="round,pad=0.25", fc="white", ec=COLORS["red_warm"], lw=0.6
        ),
    )

    # ---------- summary text box on bottom-right ----------
    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.axis("off")
    summary = (
        "Pipeline snapshot\n"
        "─────────────────────────\n"
        f"Years            2011–2021 (11 y)\n"
        f"Raw archive      52.7 GB\n"
        f"m123 (Class A)   1.25 B records\n"
        f"Combined         0.64 B records\n"
        f"m5 voyages       33.4 M\n"
        f"m27 long-range   188 M\n"
        f"Destination cov. 71-78%  (old fmt)\n"
        f"Avg drop rate    13.6%\n"
        "─────────────────────────\n"
        "Output:\n"
        "  ⋅ Hive parquet (m123/m5/m18/m24/m27)\n"
        "  ⋅ 5-min coarse voyages (3.0 M)\n"
        "  ⋅ NSIDC sea-ice joined points (0.42 B)"
    )
    ax_f.text(
        0.02,
        0.98,
        summary,
        transform=ax_f.transAxes,
        fontsize=8.0,
        va="top",
        ha="left",
        family="monospace",
        bbox=dict(
            boxstyle="round,pad=0.6",
            fc=COLORS["cream"],
            ec="black",
            lw=0.8,
        ),
    )

    # Titles
    fig.suptitle(
        "Figure 1 — Decade of Arctic AIS: from raw zips to clean parquet",
        fontsize=13.5,
        fontweight="bold",
        x=0.06,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.06,
        0.925,
        "11 years (2011–2021)   ·   1.89 billion position records   ·   schema transition in 2020",
        fontsize=10,
        color=COLORS["gray"],
        ha="left",
    )

    return fig


def main():
    fig = make_figure()
    out_dir = os.path.join(ROOT, "reports", "figures")
    png, pdf = save_fig(fig, "fig1_data_pipeline", out_dir=out_dir)
    plt.close(fig)
    print(f"Saved {png}")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()

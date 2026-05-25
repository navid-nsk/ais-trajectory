"""Figure 3 — Baseline destination-guided seq2seq: GRU beats Transformer.

6 panels:
  a) train loss vs epoch (GRU vs Transformer)
  b) val ADE@6h vs epoch
  c) test ADE per horizon (grouped bar)
  d) destination accuracy top-1 / top-5 (grouped bar)
  e) wall time per epoch (4 bars)
  f) GPU utilization at batch 256 vs 1024
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.gridspec import GridSpec

from arctic_ais.figures.style import COLORS, panel_label, save_fig, setup_style

RUNS = os.path.join(ROOT, "runs")


def load_epoch(run):
    return pl.read_csv(os.path.join(RUNS, run, "metrics_epoch.csv"))


def load_test(run):
    return pl.read_csv(os.path.join(RUNS, run, "test_metrics.csv"))


def make_figure():
    setup_style()
    fig = plt.figure(figsize=(14.0, 8.5))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.60,
        wspace=0.40,
        left=0.06,
        right=0.97,
        top=0.88,
        bottom=0.10,
    )

    gru = load_epoch("gru_headline")
    trf = load_epoch("transformer_headline")
    gru_test = load_test("gru_headline")
    trf_test = load_test("transformer_headline")

    gru_epoch = gru["epoch"].to_numpy()
    trf_epoch = trf["epoch"].to_numpy()

    # ---------- a: training loss curves ----------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(
        gru_epoch,
        gru["train_loss"].to_numpy(),
        ls=":",
        color=COLORS["teal_dark"],
        lw=1.6,
        label="GRU (fp32)",
        marker="o",
        markersize=3,
    )
    ax_a.plot(
        trf_epoch,
        trf["train_loss"].to_numpy(),
        ls="-",
        color=COLORS["navy"],
        lw=1.6,
        label="Transformer (bf16)",
        marker="s",
        markersize=3,
    )
    ax_a.set_xlabel("Epoch")
    ax_a.set_ylabel("Training loss")
    ax_a.set_title("Training loss vs epoch", loc="left")
    leg = ax_a.legend(loc="upper right", fontsize=7.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_a, "a")

    # ---------- b: val ADE @ 6h ----------
    ax_b = fig.add_subplot(gs[0, 1])
    gru_v6 = gru["val_ade_360m"].to_numpy()
    trf_v6 = trf["val_ade_360min"].to_numpy()
    ax_b.plot(
        gru_epoch,
        gru_v6,
        ls=":",
        color=COLORS["teal_dark"],
        lw=1.6,
        label="GRU (fp32)",
        marker="o",
        markersize=3,
    )
    ax_b.plot(
        trf_epoch,
        trf_v6,
        ls="-",
        color=COLORS["navy"],
        lw=1.6,
        label="Transformer (bf16)",
        marker="s",
        markersize=3,
    )
    # Mark best epoch
    g_best = int(np.argmin(gru_v6))
    t_best = int(np.argmin(trf_v6))
    ax_b.scatter([g_best], [gru_v6[g_best]], color=COLORS["red_warm"], s=60, zorder=5, edgecolor="black", linewidth=0.5)
    ax_b.scatter([t_best], [trf_v6[t_best]], color=COLORS["red_warm"], s=60, zorder=5, edgecolor="black", linewidth=0.5, marker="D")
    ax_b.annotate(
        f"GRU best\nep {g_best}: {gru_v6[g_best]:.1f} NM",
        xy=(g_best, gru_v6[g_best]),
        xytext=(g_best + 2, gru_v6[g_best] + 80),
        fontsize=7,
        ha="left",
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["red_warm"], lw=0.5),
    )
    ax_b.annotate(
        f"Trf best\nep {t_best}: {trf_v6[t_best]:.0f} NM",
        xy=(t_best, trf_v6[t_best]),
        xytext=(t_best - 1, trf_v6[t_best] + 250),
        fontsize=7,
        ha="left",
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS["red_warm"], lw=0.5),
    )
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Epoch")
    ax_b.set_ylabel("Val ADE @ 6 h (NM, log)")
    ax_b.set_title("Validation ADE @ 6 h", loc="left")
    leg = ax_b.legend(loc="upper right", fontsize=7.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_b, "b")

    # ---------- c: test ADE per horizon ----------
    ax_c = fig.add_subplot(gs[0, 2])
    horizons = ["15 min", "1 h", "3 h", "6 h"]
    gru_ade = [
        float(gru_test["test_ade_15m"][0]),
        float(gru_test["test_ade_60m"][0]),
        float(gru_test["test_ade_180m"][0]),
        float(gru_test["test_ade_360m"][0]),
    ]
    trf_ade = [
        float(trf_test["test_ade_15min"][0]),
        float(trf_test["test_ade_60min"][0]),
        float(trf_test["test_ade_180min"][0]),
        float(trf_test["test_ade_360min"][0]),
    ]
    x = np.arange(len(horizons))
    w = 0.36
    b1 = ax_c.bar(
        x - w / 2,
        gru_ade,
        w,
        color=COLORS["teal_dark"],
        edgecolor="black",
        linewidth=0.5,
        label="GRU (fp32)",
    )
    b2 = ax_c.bar(
        x + w / 2,
        trf_ade,
        w,
        color=COLORS["navy"],
        edgecolor="black",
        linewidth=0.5,
        label="Transformer (bf16)",
    )
    for bars, vals in [(b1, gru_ade), (b2, trf_ade)]:
        for b, v in zip(bars, vals):
            ax_c.text(
                b.get_x() + b.get_width() / 2,
                v + max(trf_ade) * 0.02,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold",
                color="black",
            )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(horizons, rotation=0)
    ax_c.set_ylabel("Test ADE (NM)")
    ax_c.set_title("Test ADE by horizon", loc="left")
    ax_c.set_ylim(0, max(trf_ade) * 1.18)
    leg = ax_c.legend(loc="upper left", fontsize=7.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_c, "c")

    # ---------- d: destination accuracy ----------
    ax_d = fig.add_subplot(gs[1, 0])
    metrics = ["Top-1", "Top-5"]
    gru_d = [float(gru_test["test_dest_top1"][0]) * 100, float(gru_test["test_dest_top5"][0]) * 100]
    trf_d = [float(trf_test["test_dest_top1"][0]) * 100, float(trf_test["test_dest_top5"][0]) * 100]
    x = np.arange(len(metrics))
    b1 = ax_d.bar(
        x - w / 2,
        gru_d,
        w,
        color=COLORS["teal_dark"],
        edgecolor="black",
        linewidth=0.5,
        label="GRU",
    )
    b2 = ax_d.bar(
        x + w / 2,
        trf_d,
        w,
        color=COLORS["navy"],
        edgecolor="black",
        linewidth=0.5,
        label="Transformer",
    )
    for bars, vals in [(b1, gru_d), (b2, trf_d)]:
        for b, v in zip(bars, vals):
            ax_d.text(
                b.get_x() + b.get_width() / 2,
                v + 0.4,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="black",
            )
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(metrics)
    ax_d.set_ylabel("Test accuracy (%)")
    ax_d.set_title("Destination classification (594 clusters)", loc="left")
    ax_d.set_ylim(0, max(max(gru_d), max(trf_d)) * 1.25)
    leg = ax_d.legend(loc="upper left", fontsize=7.5)
    leg.get_frame().set_linewidth(0.6)
    panel_label(ax_d, "d")

    # ---------- e: wall time per epoch ----------
    ax_e = fig.add_subplot(gs[1, 1])
    # GRU-fp32: median of gru_headline epoch_time; Trf-bf16: median of trf
    gru_fp32_t = float(np.median(gru["epoch_time"].to_numpy()))
    trf_bf16_t = float(np.median(trf["epoch_time_s"].to_numpy()))
    labels = ["GRU\nbf16", "GRU\nfp32", "Trf\nbf16", "Trf\nfp32"]
    # Use provided values from spec for bf16/fp32 contrasts
    times = [35.0, gru_fp32_t, trf_bf16_t, 70.0]
    cols = [COLORS["teal_light"], COLORS["teal_dark"], COLORS["navy"], COLORS["purple"]]
    bars = ax_e.bar(labels, times, color=cols, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, times):
        ax_e.text(
            b.get_x() + b.get_width() / 2,
            v + max(times) * 0.02,
            f"{v:.0f}s",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="black",
        )
    ax_e.set_ylim(0, max(times) * 1.20)
    ax_e.set_ylabel("Time per epoch (s)")
    ax_e.set_title("Training wall-time per epoch", loc="left")
    panel_label(ax_e, "e")
    # Annotate winners
    ax_e.annotate(
        "winner ✓",
        xy=(1, gru_fp32_t),
        xytext=(1, gru_fp32_t + max(times) * 0.20),
        fontsize=7,
        color=COLORS["red_warm"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.8),
    )
    ax_e.annotate(
        "winner ✓",
        xy=(2, trf_bf16_t),
        xytext=(2, trf_bf16_t + max(times) * 0.10),
        fontsize=7,
        color=COLORS["red_warm"],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.8),
    )

    # ---------- f: GPU utilization ----------
    ax_f = fig.add_subplot(gs[1, 2])
    util = {"BS 256": 16, "BS 512": 24, "BS 1024": 33}
    labels = list(util.keys())
    vals = list(util.values())
    bars = ax_f.bar(
        labels,
        vals,
        color=[COLORS["teal_light"], COLORS["teal_dark"], COLORS["navy"]],
        edgecolor="black",
        linewidth=0.5,
    )
    for b, v in zip(bars, vals):
        ax_f.text(
            b.get_x() + b.get_width() / 2,
            v + 1.5,
            f"{v}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="black",
        )
    ax_f.set_ylim(0, 100)
    ax_f.set_ylabel("GPU utilization (%)")
    ax_f.set_title("RTX 5090 utilization (GRU)", loc="left")
    ax_f.axhline(100, color=COLORS["gray"], lw=0.5, ls=":")
    panel_label(ax_f, "f")
    ax_f.annotate(
        "data-loader\nis the bottleneck",
        xy=(2, 33),
        xytext=(0.6, 75),
        fontsize=7.5,
        color=COLORS["red_warm"],
        arrowprops=dict(arrowstyle="->", color=COLORS["red_warm"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["red_warm"], lw=0.6),
    )

    fig.suptitle(
        "Figure 3 — Baseline destination-guided seq2seq: GRU beats Transformer on this dataset",
        fontsize=13.5,
        fontweight="bold",
        x=0.06,
        ha="left",
        y=0.96,
    )
    fig.text(
        0.06,
        0.925,
        "180 K training voyages   ·   15 epochs   ·   RTX 5090 Laptop 24 GB   ·   594 destination classes",
        fontsize=10,
        color=COLORS["gray"],
        ha="left",
    )

    return fig


def main():
    fig = make_figure()
    out_dir = os.path.join(ROOT, "reports", "figures")
    png, pdf = save_fig(fig, "fig3_baseline_models", out_dir=out_dir)
    plt.close(fig)
    print(f"Saved {png}")
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()

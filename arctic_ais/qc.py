"""Quality-control and sanity checks on extracted parquet stores.

Produces, per year:
  reports/qc_<year>/summary.md         human-readable headline numbers
  reports/qc_<year>/coverage_map.png   density heatmap on a North Polar Stereo projection
  reports/qc_<year>/monthly_records.png stacked monthly bar chart
  reports/qc_<year>/sog_cog_hist.png   SOG / heading histograms

And for the multi-year sweep (`qc_all`):
  reports/qc_all/summary.md            cross-year headline numbers
  reports/qc_all/yearly_volume.png     bar chart of position records / year
  reports/qc_all/yearly_vessels.png    bar chart of unique vessels / year
  reports/qc_all/destination_coverage.png  m5 destination supervision availability
  reports/qc_all/coverage_montage.png  3x4 grid of coverage maps across years

Years 2011-2019 use the m123 store (rich schema with heading, nav_status, m5
destinations). Years 2020-2021 use the combined store (no destination, no
heading) — qc adapts automatically.

Usage:
  python -m arctic_ais.qc 2011                  # one year
  python -m arctic_ais.qc 2011 2012 2013        # several years
  python -m arctic_ais.qc all                   # all years 2011-2021 + cross-year report
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # we're writing PNGs, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

from arctic_ais.paths import PARQUET_DIR, REPORTS_DIR


# ---------- helpers ---------------------------------------------------------

def _open_store(name: str):
    path = PARQUET_DIR / name
    if not path.exists():
        return None
    return ds.dataset(path, partitioning="hive")


def _load_year(store, year: int, columns: list[str] | None = None):
    return store.to_table(filter=ds.field("year") == year, columns=columns)


# Years where m123 (old per-msg-type format) is the position source.
OLD_FORMAT_YEARS = set(range(2011, 2020))
# Years where combined (2020+ unified format) is the position source.
COMBINED_FORMAT_YEARS = {2020, 2021}
ALL_YEARS = sorted(OLD_FORMAT_YEARS | COMBINED_FORMAT_YEARS)


def _format_for(year: int) -> str:
    if year in COMBINED_FORMAT_YEARS:
        return "combined"
    return "old"


# ---------- per-year QC -----------------------------------------------------

def qc_year(year: int) -> dict:
    out_dir = REPORTS_DIR / f"qc_{year}"
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt = _format_for(year)
    summary: dict = {"year": year, "format": fmt}

    # ---- positions ------------------------------------------------------
    # Old years: m123 (with heading, nav_status). New years: combined (no heading).
    has_heading = (fmt == "old")
    has_navstatus = (fmt == "old")
    has_m5 = (fmt == "old")

    if fmt == "old":
        m123 = _open_store("m123")
        pos = _load_year(
            m123, year,
            columns=["mmsi", "ts", "longitude", "latitude", "sog", "cog",
                     "heading", "navigational_status", "month"],
        )
    else:
        combined = _open_store("combined")
        pos = _load_year(
            combined, year,
            columns=["mmsi", "ts", "longitude", "latitude", "sog", "cog", "month"],
        )
        # Filter to N60 for cross-year geographic consistency.
        pos = pos.filter(pc.greater_equal(pos["latitude"], 60.0))

    m5 = _open_store("m5") if has_m5 else None
    m18 = _open_store("m18") if fmt == "old" else None
    m24 = _open_store("m24") if fmt == "old" else None
    m27 = _open_store("m27") if fmt == "old" else None

    n_rows = pos.num_rows
    summary["m123_rows"] = n_rows
    summary["m123_unique_mmsi"] = pc.count_distinct(pos["mmsi"]).as_py()

    # Per-month counts
    months_arr = pos["month"].to_numpy(zero_copy_only=False)
    month_counts = np.bincount(months_arr.astype(np.int64), minlength=13)[1:13]
    summary["m123_monthly"] = {int(m + 1): int(c) for m, c in enumerate(month_counts)}

    # ---- voyage data (m5) — only available 2011-2019 ---------------------
    if has_m5 and m5 is not None:
        voy = _load_year(m5, year, columns=["mmsi", "destination", "draught", "ship_type"])
        summary["m5_rows"] = voy.num_rows
        if voy.num_rows:
            nn_dest = voy.filter(
                pc.and_(pc.is_valid(voy["destination"]),
                        pc.greater(pc.utf8_length(voy["destination"]), 1))
            )
            summary["m5_with_destination"] = nn_dest.num_rows
            summary["m5_destination_coverage"] = nn_dest.num_rows / voy.num_rows
            summary["m5_unique_mmsi"] = pc.count_distinct(voy["mmsi"]).as_py()
            # Top destinations
            counts = nn_dest.group_by("destination").aggregate([("destination", "count")])
            counts = counts.sort_by([("destination_count", "descending")]).slice(0, 20)
            summary["m5_top_destinations"] = list(zip(
                counts["destination"].to_pylist(),
                counts["destination_count"].to_pylist(),
            ))
    else:
        summary["m5_rows"] = None  # no m5 in combined-format years

    # Other stores (old format only)
    for nm, store in [("m18", m18), ("m24", m24), ("m27", m27)]:
        if store is None:
            summary[f"{nm}_rows"] = None
            continue
        t = _load_year(store, year, columns=["mmsi"])
        summary[f"{nm}_rows"] = t.num_rows
        if t.num_rows:
            summary[f"{nm}_unique_mmsi"] = pc.count_distinct(t["mmsi"]).as_py()

    # ---- PLOT 1: coverage heatmap (Arctic stereographic) ----------------
    lons = pos["longitude"].to_numpy(zero_copy_only=False).astype(np.float32)
    lats = pos["latitude"].to_numpy(zero_copy_only=False).astype(np.float32)

    # Restrict to N60 (Arctic) for the heatmap — the dataset is already N60-clipped
    # in Adrian's processed gdb, but the raw zips include a bit further south.
    mask = (lats >= 50) & (lats <= 90) & (lons >= -180) & (lons <= 180)
    lons, lats = lons[mask], lats[mask]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"projection": _polar_proj()})
    _draw_basemap(ax)
    if len(lons) > 0:
        # 2D histogram in lon/lat space then plot with pcolormesh; cheap & no scatter overdraw
        hb = ax.hexbin(
            lons, lats, gridsize=200, cmap="magma", bins="log",
            transform=_plate_carree(), mincnt=1, linewidths=0,
        )
        cb = fig.colorbar(hb, ax=ax, orientation="horizontal", pad=0.05, shrink=0.7)
        cb.set_label("Class A position reports (log scale)")
    ax.set_title(f"Arctic Class A vessel positions — {year}\n"
                 f"{n_rows:,} reports from {summary['m123_unique_mmsi']:,} unique vessels",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "coverage_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- PLOT 2: monthly record counts -----------------------------------
    fig, ax = plt.subplots(figsize=(10, 4))
    months_x = list(range(1, 13))
    ax.bar(months_x, [summary["m123_monthly"][m] for m in months_x],
           color="steelblue", edgecolor="black")
    ax.set_xticks(months_x)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Class A position reports")
    ax.set_title(f"Monthly volume — Arctic AIS m123 {year}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "monthly_records.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- PLOT 3: SOG / COG (or heading) histograms ----------------------
    # Combined format lacks `heading`; use COG instead for that panel.
    sog = pos["sog"].to_numpy(zero_copy_only=False).astype(np.float32)
    course_col = "heading" if has_heading else "cog"
    course = pos[course_col].to_numpy(zero_copy_only=False).astype(np.float32)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sog_valid = sog[(sog >= 0) & (sog < 102.2) & ~np.isnan(sog)]
    axes[0].hist(sog_valid, bins=np.arange(0, 30.5, 0.5), color="steelblue", edgecolor="black")
    axes[0].set_xlabel("Speed over ground (knots)")
    axes[0].set_ylabel("# reports")
    axes[0].set_title(f"SOG distribution ({len(sog_valid):,} of {len(sog):,} reports)")
    axes[0].grid(axis="y", alpha=0.3)

    course_valid = course[(course >= 0) & (course < 360) & ~np.isnan(course)]
    axes[1].hist(course_valid, bins=np.arange(0, 361, 5), color="coral", edgecolor="black")
    axes[1].set_xlabel(f"{course_col.capitalize()} (degrees)")
    axes[1].set_ylabel("# reports")
    axes[1].set_title(f"{course_col.capitalize()} distribution ({len(course_valid):,} of {len(course):,} reports)")
    axes[1].set_xticks(np.arange(0, 361, 45))
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "sog_heading_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- markdown summary -------------------------------------------------
    def _fmt(k):
        v = summary.get(k)
        if v is None:
            return "— (not in this format)"
        return f"{v:,}" if isinstance(v, int) else "—"

    pos_label = "Class A position reports (m123)" if fmt == "old" else "Combined position reports (Spire 2020+)"

    md = [
        f"# Arctic AIS QC — {year}",
        "",
        f"**Format:** `{fmt}` "
        + ("(2011-2019 rich schema: heading, nav_status, m5 voyages)"
           if fmt == "old"
           else "(2020+ stripped schema: no heading / nav_status / destination)"),
        "",
        f"- **{pos_label}:** {summary['m123_rows']:,} "
        f"from {summary['m123_unique_mmsi']:,} unique vessels",
        f"- **Class B position reports (m18):** {_fmt('m18_rows')}",
        f"- **Long-range positions (m27):** {_fmt('m27_rows')}",
        f"- **Class A voyage records (m5):** {_fmt('m5_rows')}"
        + (f" — {summary.get('m5_with_destination', 0):,} ({summary.get('m5_destination_coverage', 0)*100:.1f}%) with destination set"
           if summary.get("m5_rows") else ""),
        f"- **Class B static (m24):** {_fmt('m24_rows')}",
        "",
        "## Monthly position volume",
        "",
        "| Month | Reports |",
        "|------:|---------:|",
    ]
    for m, c in summary["m123_monthly"].items():
        md.append(f"| {m:>2}    | {c:>10,d} |")

    if summary.get("m5_top_destinations"):
        md += ["", "## Top 20 destinations (m5)", ""]
        md += ["| Destination | Count |", "|---|---:|"]
        for d, c in summary["m5_top_destinations"]:
            md.append(f"| {d} | {c:,} |")

    md += ["", "## Plots", "",
           "- ![coverage_map](coverage_map.png)",
           "- ![monthly_records](monthly_records.png)",
           "- ![sog_heading_hist](sog_heading_hist.png)",
           ""]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")

    m5_count = summary.get("m5_rows") or 0   # may be None for combined-format years
    print(f"[qc {year}] m123={summary['m123_rows']:,} "
          f"vessels={summary['m123_unique_mmsi']:,} "
          f"m5={m5_count:,} "
          f"-> {out_dir}")
    return summary


# ---------- map helpers -----------------------------------------------------

def _polar_proj():
    import cartopy.crs as ccrs
    return ccrs.NorthPolarStereo(central_longitude=0)


def _plate_carree():
    import cartopy.crs as ccrs
    return ccrs.PlateCarree()


def _draw_basemap(ax):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    ax.set_extent([-180, 180, 50, 90], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#e8e3d6", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#cbd9e3", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="#444")
    gl = ax.gridlines(draw_labels=False, color="#666", alpha=0.4, linewidth=0.5)
    gl.ylocator = matplotlib.ticker.FixedLocator([60, 70, 80])


# ---------- multi-year sweep -----------------------------------------------

def qc_all() -> None:
    """Run qc_year for all 11 years and produce a cross-year summary report."""
    out_dir = REPORTS_DIR / "qc_all"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: dict[int, dict] = {}
    for y in ALL_YEARS:
        print(f"\n>> qc_year({y})")
        summaries[y] = qc_year(y)

    # ----- yearly volume bar chart -----
    years = list(summaries.keys())
    pos_rows = [summaries[y]["m123_rows"] for y in years]
    m27_rows = [summaries[y].get("m27_rows") or 0 for y in years]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(years))
    ax.bar(x - 0.18, pos_rows, width=0.36, color="steelblue",
           edgecolor="black", label="Class A / combined positions")
    ax.bar(x + 0.18, m27_rows, width=0.36, color="darkorange",
           edgecolor="black", label="m27 long-range (old format only)")
    ax.set_xticks(x); ax.set_xticklabels(years)
    ax.set_ylabel("Position records")
    ax.set_title("Yearly Arctic AIS position volume")
    ax.legend(loc="upper left", fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v/1e6:.0f}M" if v >= 1e6 else f"{int(v)}"))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "yearly_volume.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ----- yearly unique vessels -----
    vessels = [summaries[y]["m123_unique_mmsi"] for y in years]
    fig, ax = plt.subplots(figsize=(11, 4))
    bars = ax.bar(x, vessels, color="seagreen", edgecolor="black")
    ax.set_xticks(x); ax.set_xticklabels(years)
    ax.set_ylabel("Unique vessels (MMSI)")
    ax.set_title("Yearly unique vessel count in Arctic")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vessels):
        ax.text(b.get_x() + b.get_width()/2, b.get_height(),
                f"{v:,}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "yearly_vessels.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ----- destination supervision availability -----
    dest_cov = []
    dest_n = []
    for y in years:
        cov = summaries[y].get("m5_destination_coverage")
        n = summaries[y].get("m5_with_destination") or 0
        dest_cov.append(cov if cov is not None else 0)
        dest_n.append(n)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax1.bar(x, [100 * c for c in dest_cov], color="purple", edgecolor="black")
    ax1.set_ylabel("Destination coverage (%)")
    ax1.set_title("m5 voyage destination supervision availability")
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_ylim(0, 100)
    for xi, v, n in zip(x, dest_cov, dest_n):
        if n == 0:
            ax1.text(xi, 5, "no m5", ha="center", color="red", fontsize=9, rotation=90)
    ax2.bar(x, dest_n, color="indigo", edgecolor="black")
    ax2.set_xticks(x); ax2.set_xticklabels(years)
    ax2.set_ylabel("Voyages with destination")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v/1e6:.1f}M" if v >= 1e6 else f"{int(v):,}"))
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "destination_coverage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ----- coverage montage (3x4 grid of per-year heatmaps) -----
    from matplotlib.image import imread
    fig, axes = plt.subplots(3, 4, figsize=(16, 13))
    for ax_, y in zip(axes.flatten(), years):
        img_path = REPORTS_DIR / f"qc_{y}" / "coverage_map.png"
        if img_path.exists():
            ax_.imshow(imread(img_path))
            ax_.set_title(f"{y}", fontsize=11)
        ax_.axis("off")
    # Hide unused axes
    for ax_ in axes.flatten()[len(years):]:
        ax_.axis("off")
    fig.suptitle("Arctic vessel coverage by year (2011–2021)", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "coverage_montage.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ----- cross-year markdown summary -----
    total_pos = sum(pos_rows) + sum(m27_rows)
    total_vessels_unique = "see per-year table (cross-year dedup not computed)"

    md = [
        "# Arctic AIS — multi-year QC summary",
        "",
        f"**Years covered:** {years[0]} – {years[-1]} ({len(years)} years)",
        f"**Total position records:** {total_pos:,} "
        f"(Class A/combined: {sum(pos_rows):,}; m27 long-range: {sum(m27_rows):,})",
        "",
        "## Per-year summary",
        "",
        "| Year | Format | Positions | Vessels | m5 voyages | Dest. coverage | m27 |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for y in years:
        s = summaries[y]
        fmt = s["format"]
        m5 = s.get("m5_rows") or 0
        dc = s.get("m5_destination_coverage")
        dc_str = f"{dc*100:.1f}%" if dc is not None else "—"
        m27 = s.get("m27_rows") or 0
        md.append(
            f"| {y} | {fmt} | {s['m123_rows']:,} | {s['m123_unique_mmsi']:,} | "
            f"{m5:,} | {dc_str} | {m27:,} |"
        )

    md += [
        "",
        "## Notes",
        "",
        "- **2011-2019 (old format):** rich AIS schema with `heading`, `navigational_status`, and m5 voyage records carrying `destination`. Use these years for destination-guided supervision.",
        "- **2020-2021 (combined format):** Spire switched to a unified Arctic export. No `destination`, no `heading`, no `navigational_status`. Filter to ≥60°N at load time for geographic consistency with earlier years.",
        "- **Sept-Oct 2020 supplement:** 19.8M extra rows overlapping the 2020 annual file. Dedup on (mmsi, ts) at load time.",
        "",
        "## Plots",
        "",
        "- ![Yearly position volume](yearly_volume.png)",
        "- ![Yearly unique vessels](yearly_vessels.png)",
        "- ![Destination supervision](destination_coverage.png)",
        "- ![Coverage montage](coverage_montage.png)",
        "",
        "Each year also has its own report in `reports/qc_<year>/summary.md`.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n[qc all] cross-year summary -> {out_dir}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("usage: python -m arctic_ais.qc YEAR [YEAR ...]  |  python -m arctic_ais.qc all")
        sys.exit(1)
    if len(args) == 1 and args[0] == "all":
        qc_all()
    else:
        for y in args:
            qc_year(int(y))

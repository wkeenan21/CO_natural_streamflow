"""
Compare estimated natural flow (Q_NAT2) with USBR natural flow at the gages USBR covers, monthly.

Standalone port of the "Comparison to USBR Accounting" block in scripts/v2/workflow.py
(~lines 1885-1990), reading the current pipeline output instead of the old CSVs.

    python scripts/v3/compare_usbr.py
    python scripts/v3/compare_usbr.py --out some/other.png

For each gage with USBR data: days where both Q_NAT2_cfs and Q_NATUSBR_cfs exist are averaged to
monthly (USBR is monthly spread to daily, so its monthly mean is the USBR value). Metrics drop
months where either value is <= 0, as in workflow.py.

The right panel replaces workflow.py's NSE bars with KGE (Gupta et al., 2009) and its components:
    KGE = 1 - sqrt((r - 1)^2 + (beta - 1)^2 + (alpha - 1)^2)
    r     Pearson correlation
    beta  bias ratio        mean(sim) / mean(obs)
    alpha variability ratio std(sim) / std(obs)
Every term is 1 for a perfect match. obs = USBR, sim = Q_NAT2. The figure shows r and KGE as bars
from 0, and beta and alpha as % departures from 1 (0 = perfect); rivers are ordered by mean flow,
smallest at the top.

Panel a (scatter, coloured by gage) and its summary stats use only unnested basins: USBR gages
whose basin contains no other USBR gage (e.g. Lees Ferry, Cisco and Bluff are left out), so no
water is counted more than once. PANEL_A_SWAP then replaces a headwater gage with the gage
downstream of it (Taylor -> Gunnison near Grand Junction); the swap is checked to keep panel a
unnested. Panel b shows every USBR gage.

Reads  shiny-app/ucol_natural/timeseries/<gage>.parquet, basin_info.csv (names),
       spatial_data/all_UCOL_basins.parquet (nesting)
Writes plots/usbr_comparison.png            (a) log-log scatter, unnested basins; (b) KGE by river
       plots/usbr_comparison_by_gage.csv     R2, NSE, PBIAS, KGE, r, beta, alpha, months per gage
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from usbr_flows import add_usbr, usbr_gages

REPO = Path(__file__).resolve().parents[2]
TS_DIR = REPO / "shiny-app" / "ucol_natural" / "timeseries"
BASINS_PATH = REPO / "shiny-app" / "ucol_natural" / "spatial_data" / "all_UCOL_basins.parquet"
# panel a: replace a headwater gage with the gage below it (the new one must still contain no
# other panel-a gage). Taylor -> Gunnison River near Grand Junction.
PANEL_A_SWAP = {"09109000": "09152500"}
OUT_DIR = REPO / "plots"

# right-panel columns: (metric column, axis title, perfect value). Bias and variability are shown
# as % departures from 1, so 0 is a perfect match and the bar points over (+) or under (-).
KGE_PARTS = [
    ("r", "Correlation\n$r$", 1),
    ("bias_pct", "Bias (%)\n$100\\,(\\mu_{sim}/\\mu_{obs} - 1)$", 0),
    ("var_pct", "Variability (%)\n$100\\,(\\sigma_{sim}/\\sigma_{obs} - 1)$", 0),
    ("KGE", "KGE", 1),
]


def _valid(obs, sim):
    mask = ~np.isnan(obs) & ~np.isnan(sim) & (obs > 0) & (sim > 0)
    return obs[mask], sim[mask]


def calc_metrics(obs, sim):
    """R^2, Nash-Sutcliffe efficiency (NSE) and percent bias (PBIAS), months with both > 0."""
    obs, sim = _valid(obs, sim)
    r2 = pearsonr(obs, sim)[0] ** 2 if len(obs) > 1 else np.nan
    nse = 1 - (np.sum((sim - obs) ** 2) / np.sum((obs - np.mean(obs)) ** 2))
    pbias = 100 * np.sum(sim - obs) / np.sum(obs)
    return r2, nse, pbias


def calc_kge(obs, sim):
    """KGE, r, beta (bias ratio), alpha (variability ratio); same months as calc_metrics."""
    obs, sim = _valid(obs, sim)
    r = pearsonr(obs, sim)[0] if len(obs) > 1 else np.nan
    beta = sim.mean() / obs.mean()
    alpha = sim.std() / obs.std()
    kge = 1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (alpha - 1) ** 2)
    return kge, r, beta, alpha


def load_monthly():
    """Monthly Q_NAT2 and USBR for every gage with USBR data, stacked with a 'gage' column."""
    dfs = []
    for path in sorted(TS_DIR.glob("*.parquet")):
        if path.stem not in usbr_gages():
            continue
        df = pd.read_parquet(path, columns=["date", "Q_NAT2_cfs"])
        df = add_usbr(df.set_index(pd.to_datetime(df["date"])), path.stem)
        mdf = df[["Q_NAT2_cfs", "Q_NATUSBR_cfs"]].dropna().resample("MS").mean()
        mdf["gage"] = path.stem
        dfs.append(mdf)
    return pd.concat(dfs)


def unnested_gages(gages, overlap=0.5):
    """Gages whose basin contains no other gage in `gages` (headwater-most USBR gages), so no
    flow is counted twice. Basin A contains B when > `overlap` of B's area lies inside A."""
    geom = gpd.read_parquet(BASINS_PATH).loc[list(gages)].geometry
    return [a for a in gages
            if not any(b != a and geom[a].intersection(geom[b]).area > overlap * geom[b].area
                       for b in gages)]


def gage_colors(df):
    """tab10 colour per gage, assigned in order of mean USBR flow (smallest first)."""
    order = df.groupby("gage")["Q_NATUSBR_cfs"].mean().sort_values().index
    colors = plt.get_cmap("tab10").colors
    return {gage: colors[i % len(colors)] for i, gage in enumerate(order)}


def plot_scatter(ax, df, stats, colors):
    """Scatter coloured by gage; the colour key is the dots by the river names in panel b."""
    for gage, color in colors.items():
        g = df[df["gage"] == gage]
        ax.scatter(g["Q_NATUSBR_cfs"], g["Q_NAT2_cfs"], color=color, alpha=0.6,
                   edgecolors="none", s=25)
    x_obs, y_sim = df["Q_NATUSBR_cfs"].values, df["Q_NAT2_cfs"].values
    ax.set_xscale("log")
    ax.set_yscale("log")
    min_val = min(x_obs[x_obs > 0].min(), y_sim[y_sim > 0].min())
    max_val = max(x_obs.max(), y_sim.max())
    ax.plot([min_val, max_val], [min_val, max_val], "k--", lw=1.5, label="1:1 Line")
    ax.set_xlim(10, max_val)
    ax.set_ylim(10, max_val)
    ax.text(0.05, 0.95, stats, transform=ax.transAxes, fontsize=11, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="gray"))
    ax.set_xlabel("USBR Natural Streamflow (cfs)", fontsize=11)
    ax.set_ylabel("Natural Streamflow (cfs)", fontsize=11)
    ax.set_title("Comparison to USBR Accounting", fontsize=12, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)


def plot_kge_parts(fig, spec, df_metrics):
    """One narrow bar column per KGE component plus KGE, rivers on a shared y axis (row order of
    df_metrics, first row at the bottom). r and KGE run from 0 to 1; bias and variability are %
    departures from a perfect match, with a dotted line at 0."""
    inner = gridspec.GridSpecFromSubplotSpec(1, len(KGE_PARTS), subplot_spec=spec, wspace=0.22)
    y_pos = np.arange(len(df_metrics))
    axes = []
    for j, (col, title, perfect) in enumerate(KGE_PARTS):
        ax = fig.add_subplot(inner[j])
        axes.append(ax)
        vals = df_metrics[col].values
        is_kge = col == "KGE"
        ax.barh(y_pos, vals, height=0.65, color="#1d4e89" if is_kge else "#5b8cc0")
        if perfect == 0:
            ax.axvline(0, color="black", lw=0.8, ls=":")
            lim = 1.15 * np.abs(vals).max()
            ax.set_xlim(-lim, lim)
        else:
            ax.set_xlim(0, 1)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(df_metrics) - 0.4)
        ax.set_yticks(y_pos)
        if j == 0:
            ax.set_yticklabels(df_metrics["river_name"], fontsize=10)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=11, fontweight="bold" if is_kge else "normal")
        ax.grid(True, axis="x", linestyle=":", alpha=0.6)
        ax.tick_params(axis="x", labelsize=9)
    return axes


def add_name_dots(fig, ax, gages, colors, pad_px=6):
    """Coloured dot just left of each river name in panel b for gages in `colors` (the panel a
    key); other rows get none. Call after the layout is final, since it reads label positions."""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for label, gage in zip(ax.get_yticklabels(), gages):
        if gage not in colors:
            continue
        bb = label.get_window_extent()
        x, y = inv.transform((bb.x0 - pad_px, (bb.y0 + bb.y1) / 2))
        fig.add_artist(Line2D([x], [y], marker="o", markersize=7, color=colors[gage],
                              alpha=0.8, markeredgewidth=0, transform=fig.transFigure))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT_DIR / "usbr_comparison.png")
    args = p.parse_args()

    names = (pd.read_csv(TS_DIR / "basin_info.csv", dtype={"gage": str})
             .set_index("gage")["name"].to_dict())
    bigdf = load_monthly()

    df_clean = bigdf[["Q_NATUSBR_cfs", "Q_NAT2_cfs", "gage"]].dropna()
    # panel a: only basins that contain no other USBR basin, so no flow is counted twice
    unnested = unnested_gages(sorted(df_clean["gage"].unique()))
    unnested = sorted(PANEL_A_SWAP.get(g, g) for g in unnested)
    assert unnested_gages(unnested) == unnested, "PANEL_A_SWAP made panel a nested"
    df_scatter = df_clean[df_clean["gage"].isin(unnested)]
    x_obs = df_scatter["Q_NATUSBR_cfs"].values
    y_sim = df_scatter["Q_NAT2_cfs"].values
    r2_all, nse_all, pbias_all = calc_metrics(x_obs, y_sim)
    kge_all = calc_kge(x_obs, y_sim)[0]

    rows = []
    for gage, group in df_clean.groupby("gage"):
        o, s = group["Q_NATUSBR_cfs"].values, group["Q_NAT2_cfs"].values
        r2, nse, pbias = calc_metrics(o, s)
        kge, r, beta, alpha = calc_kge(o, s)
        rows.append({"gage": gage, "river_name": names.get(gage, gage),
                     "unnested": gage in unnested, "n_months": len(group),
                     "mean_usbr_cfs": o.mean(), "R2": r2, "NSE": nse, "PBIAS": pbias, "KGE": kge,
                     "r": r, "beta": beta, "alpha": alpha,
                     "bias_pct": 100 * (beta - 1), "var_pct": 100 * (alpha - 1)})
    # sorted by size (mean USBR flow): largest first = bottom row, smallest river at the top
    df_metrics = (pd.DataFrame(rows).sort_values("mean_usbr_cfs", ascending=False)
                  .reset_index(drop=True))

    fig = plt.figure(figsize=(17, 6.5))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1, 1.3], wspace=0.62)
    stats = f"$R^2$ = {r2_all:.3f}\nKGE = {kge_all:.3f}\nPBIAS = {pbias_all:.1f}%"
    colors = gage_colors(df_scatter)
    sax = fig.add_subplot(outer[0])
    plot_scatter(sax, df_scatter, stats, colors)
    kaxes = plot_kge_parts(fig, outer[1], df_metrics)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.85, bottom=0.1)
    add_name_dots(fig, kaxes[0], df_metrics["gage"], colors)
    # panel title centred over the four component columns
    x0, x1 = kaxes[0].get_position().x0, kaxes[-1].get_position().x1
    fig.text((x0 + x1) / 2, 0.955, "KGE and its Components by River", ha="center",
             fontsize=12, fontweight="bold")
    # panel letters, top left of each panel (b sits left of the river names)
    fig.text(sax.get_position().x0 - 0.035, 0.955, "a", fontsize=16, fontweight="bold", va="center")
    fig.text(outer[1].get_position(fig).x0 - 0.2, 0.955, "b", fontsize=16, fontweight="bold",
             va="center")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    df_metrics.sort_values("mean_usbr_cfs").to_csv(OUT_DIR / "usbr_comparison_by_gage.csv", index=False)

    print(f"panel a: {len(unnested)} unnested gages ({', '.join(unnested)}), "
          f"{len(df_scatter)} gage-months: R2 {r2_all:.3f}, "
          f"NSE {nse_all:.3f}, KGE {kge_all:.3f}, PBIAS {pbias_all:.1f}%")
    print(df_metrics.sort_values("mean_usbr_cfs").round(3).to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

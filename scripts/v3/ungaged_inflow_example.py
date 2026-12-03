"""
Ungaged-inflow example: the below-reservoir method's leave-one-out test for one basin below a
reservoir (--basin): Blue River below Dillon (09050700, Dillon Reservoir; default) or Gunnison River
near Gunnison (09114500, Taylor Park Reservoir).

(a) map of the basin: inflow-gage drainages, the ungaged remainder, Dillon Reservoir, inflow gages
    and the outlet gage, labelled.
(b) for each scored inflow gage, its daily natural flow (Q_NAT2) against the flow predicted from
    the other inflow gages (held out, as in naturalize.py), stacked on a shared x axis. KGE is over
    the gage's whole scored record (complete water years only), not just the plotted window.

    python scripts/v3/ungaged_inflow_example.py                     # Dillon, WY2016-2020
    python scripts/v3/ungaged_inflow_example.py --basin gunnison    # WY2013-2017
    python scripts/v3/ungaged_inflow_example.py --start-wy 2010 --n-wy 5

Reads  shiny-app/ucol_natural/pipeline/data/naturalized_full/<outlet>.parquet (test_<g> = predicted,
       igage_<g> = gage Q_NAT2, written by naturalize.py), pipeline/data/frac_in.csv (inflow set),
       spatial_data/ (basins, gages, reservoirs)
Writes plots/ungaged_inflow_example.pdf/.png (dillon), plots/ungaged_inflow_example_gunnison.pdf/.png
Basemap tiles (Esri terrain, USGS hydro) need internet.
"""
import argparse
from pathlib import Path

import contextily as cx
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "shiny-app" / "ucol_natural"
SPATIAL = APP / "spatial_data"
DATA = APP / "pipeline" / "data"
LAST_COMPLETE_WY = 2026  # KGE uses complete water years only
CRS = "EPSG:3857"
UNGAGED = "#E69F00"
# Per basin: short map/panel names, colours (Okabe-Ito) of the scored inflow gages (gages in the
# inflow set without a colour are never scored: < 10% of the basin's natural flow,
# C.MIN_VALIDATION_SHARE), map label offsets (points dx, dy, ha[, va]) and a default window where
# every scored gage is scored every year.
CONFIGS = {
    "dillon": dict(
        outlet="09050700", reservoir="Dillon Reservoir", out="ungaged_inflow_example", start_wy=2016,
        short={"09046600": "Blue River near Dillon", "09050100": "Tenmile Creek at Frisco",
               "09047500": "Snake River near Montezuma", "09047700": "Keystone Gulch near Dillon",
               "09050700": "Blue River below Dillon"},
        colors={"09046600": "#0072B2", "09050100": "#009E73", "09047500": "#CC79A7"},
        offsets={"09050700": (8, 6, "left"), "09046600": (8, -12, "left"), "09050100": (-8, 4, "right"),
                 "09047500": (8, 4, "left"), "09047700": (8, -14, "left")}),
    "gunnison": dict(
        outlet="09114500", reservoir="Taylor Park Reservoir", out="ungaged_inflow_example_gunnison",
        start_wy=2013,
        short={"09110000": "Taylor River at Almont", "09112500": "East River at Almont",
               "09113980": "Ohio Creek near Gunnison", "09114500": "Gunnison River near Gunnison"},
        colors={"09110000": "#0072B2", "09112500": "#009E73", "09113980": "#CC79A7"},
        offsets={"09114500": (10, 2, "left", "bottom"), "09110000": (-8, -10, "right"), "09112500": (8, 8, "left"),
                 "09113980": (-8, 6, "right")}),
}


def kge(obs, sim):
    """Kling-Gupta efficiency (Gupta et al. 2009) on days both exist."""
    m = pd.concat([obs, sim], axis=1).dropna()
    o, s = m.iloc[:, 0], m.iloc[:, 1]
    r = o.corr(s)
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--basin", choices=list(CONFIGS), default="dillon")
    p.add_argument("--start-wy", type=int, help="first water year plotted (default per basin)")
    p.add_argument("--n-wy", type=int, default=5)
    args = p.parse_args()
    cfg = CONFIGS[args.basin]
    OUTLET, RESERVOIR, SHORT, COLORS = cfg["outlet"], cfg["reservoir"], cfg["short"], cfg["colors"]
    OUT = REPO / "plots" / cfg["out"]
    if args.start_wy is None:
        args.start_wy = cfg["start_wy"]

    # ---- data ----
    nat = pd.read_parquet(DATA / "naturalized_full" / f"{OUTLET}.parquet")
    nat.index = pd.to_datetime(nat["date"])
    wy = nat.index.year + (nat.index.month >= 10)
    frac = pd.read_csv(DATA / "frac_in.csv", dtype={"gage": str})
    inflow_set = frac[frac.gage == OUTLET]["inflow_gages"].mode().iloc[0].split(";")
    scored = [g for g in COLORS if nat[f"test_{g}"].notna().any()]
    assert set(scored) <= set(inflow_set), (scored, inflow_set)

    start = pd.Timestamp(args.start_wy - 1, 10, 1)
    end = pd.Timestamp(args.start_wy + args.n_wy - 1, 9, 30)

    basins = gpd.read_parquet(SPATIAL / "all_UCOL_basins.parquet")
    basins.index = basins.index.astype(str)
    gages = gpd.read_parquet(SPATIAL / "all_UCOL_gages.parquet")
    gages.index = gages.index.astype(str)
    res = gpd.read_parquet(SPATIAL / "all_UCOL_reservoirs.parquet")
    res = res[res["gnis_name"] == RESERVOIR]

    outlet_b = basins.loc[[OUTLET]].to_crs(CRS)
    inflow_b = basins.loc[inflow_set].to_crs(CRS)
    ungaged = outlet_b.overlay(gpd.GeoDataFrame(geometry=[inflow_b.union_all()], crs=CRS), how="difference")
    pts = gages.loc[inflow_set + [OUTLET]].to_crs(CRS)
    res = res.to_crs(CRS)

    # ---- figure ----
    fig = plt.figure(figsize=(14, 6.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.3, 1.75])
    ax_map = fig.add_subplot(gs[:, 0])
    axs = [fig.add_subplot(gs[0, 1])]
    axs += [fig.add_subplot(gs[i, 1], sharex=axs[0]) for i in (1, 2)]

    # (a) map
    ungaged.plot(ax=ax_map, facecolor=UNGAGED, alpha=0.35, edgecolor="none")
    for g in inflow_set:
        fc = COLORS.get(g, "#9e9e9e")
        inflow_b.loc[[g]].plot(ax=ax_map, facecolor=fc, alpha=0.35, edgecolor=fc, linewidth=1.2)
    outlet_b.plot(ax=ax_map, facecolor="none", edgecolor="black", linewidth=2)
    res.plot(ax=ax_map, facecolor="#7fdbff", edgecolor="#0074d9", linewidth=0.6, zorder=4)
    for g, row in pts.iterrows():
        outlet = g == OUTLET
        ax_map.scatter(row.geometry.x, row.geometry.y, marker="^" if outlet else "o",
                       s=140 if outlet else 60, color="black" if outlet else COLORS.get(g, "#616161"),
                       edgecolor="white", linewidth=1, zorder=6)
    xmin, ymin, xmax, ymax = outlet_b.total_bounds
    pad = 0.06 * max(xmax - xmin, ymax - ymin)
    ax_map.set_xlim(xmin - pad, xmax + pad)
    ax_map.set_ylim(ymin - pad, ymax + pad)
    cx.add_basemap(ax_map, source=cx.providers.Esri.WorldTerrain, attribution_size=6)
    cx.add_basemap(ax_map, source="https://basemap.nationalmap.gov/arcgis/rest/services/"
                                  "USGSHydroCached/MapServer/tile/{z}/{y}/{x}", attribution=False)
    halo = [pe.withStroke(linewidth=3, foreground="white")]
    offsets = cfg["offsets"]
    for g, row in pts.iterrows():
        dx, dy, ha, *va = offsets.get(g, (8, 4, "left"))
        label = SHORT.get(g, g) + ("\n(outlet)" if g == OUTLET else "")
        ax_map.annotate(f"{label}\n{g}", (row.geometry.x, row.geometry.y), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=(va or ["center"])[0], fontsize=8,
                        fontweight="bold" if g == OUTLET else "normal", path_effects=halo, zorder=7)
    # scale bar (Web Mercator metres are stretched by 1/cos(lat))
    lat = np.radians(outlet_b.to_crs(5070).centroid.to_crs(4326).y.iloc[0])
    x0, x1 = ax_map.get_xlim()
    y0, y1 = ax_map.get_ylim()
    sb = 10_000 / np.cos(lat)
    sx, sy = x0 + 0.05 * (x1 - x0), y0 + 0.09 * (y1 - y0)
    ax_map.plot([sx, sx + sb], [sy, sy], color="black", lw=3, zorder=8)
    ax_map.text(sx + sb / 2, sy + 0.012 * (y1 - y0), "10 km", ha="center", va="bottom", fontsize=8,
                fontweight="bold", path_effects=halo, zorder=8)
    ax_map.set_axis_off()
    handles = [
        mpatches.Patch(facecolor="none", edgecolor="black", linewidth=2, label="Basin boundary"),
        mpatches.Patch(facecolor="#bdbdbd", alpha=0.6, edgecolor="#9e9e9e", label="Gaged inflow area"),
        mpatches.Patch(facecolor=UNGAGED, alpha=0.35, label="Ungaged area"),
        mpatches.Patch(facecolor="#7fdbff", edgecolor="#0074d9", label=RESERVOIR),
        Line2D([], [], marker="^", ls="", color="black", markersize=9, label="Outlet gage"),
        Line2D([], [], marker="o", ls="", color="#616161", markersize=7, label="Inflow gage"),
    ]
    ax_map.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
    ax_map.set_title("a", loc="left", fontsize=14, fontweight="bold")

    # (b) leave-one-out hydrographs
    full = wy <= LAST_COMPLETE_WY
    for ax, g in zip(axs, scored):
        obs, sim = nat[f"igage_{g}"], nat[f"test_{g}"]
        score = kge(obs[full], sim[full])
        n_wy = int(pd.Series(wy[full & obs.notna() & sim.notna()]).nunique())
        ax.plot(obs[start:end].index, obs[start:end], color=COLORS[g], lw=1.4, label="Gage (natural flow)")
        ax.plot(sim[start:end].index, sim[start:end], color="black", lw=1.0, ls="--",
                label="Predicted from other inflow gages")
        ax.text(0.01, 0.93, f"{SHORT[g]} ({g})", transform=ax.transAxes, ha="left", va="top",
                fontsize=9, fontweight="bold", color=COLORS[g])
        ax.text(0.99, 0.93, f"KGE = {score:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=9)
        top = np.nanmax([obs[start:end].max(), sim[start:end].max()])
        ax.set_ylim(0, 1.22 * top)  # headroom so peaks don't run through the labels
        ax.grid(color="#e8e8e8", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        print(f"{g} {SHORT[g]}: KGE {score:.3f} over {n_wy} scored water years")
    for ax in axs[:-1]:
        ax.tick_params(labelbottom=False)
    axs[1].set_ylabel("Streamflow (cfs)", fontsize=9)
    axs[-1].set_xlim(start, end)
    axs[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=10))
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("Oct %Y"))
    axs[0].legend(loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.22))
    axs[0].set_title("b", loc="left", fontsize=14, fontweight="bold")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print(f"wrote {OUT.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()

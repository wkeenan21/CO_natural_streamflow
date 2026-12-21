"""
One-page QC figure per basin: median hydrographs (observed and natural flow, storage change,
consumptive use), a map with every diversion point and the routing inflow gages, and key numbers.

    python scripts/v3/plot_basin_qc.py --gages 09355500      # one page per gage
    python scripts/v3/plot_basin_qc.py --all                 # every basin, one PDF

Medians and 25th-75th percentiles are by day of water year over the days with both measured
(not gap-filled) observed flow and natural flow, so all panels use the same days. Feb 29 is dropped
from the medians. Negative days: Q_NAT2 < 0 over every day with natural flow, per 365.25 such days.

Reads  pipeline/data/naturalized_full/, pipeline/data/nat_results.csv, timeseries/basin_info.csv, spatial_data/
Writes plots/QC/basin_qc_<gage>.pdf (one gage) or plots/QC/basin_qc.pdf; --png also writes PNGs
Basemap tiles (Esri terrain, USGS hydro) need internet; without it the map has no background.
"""
import argparse
import textwrap
from pathlib import Path

import contextily as cx
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "shiny-app" / "ucol_natural"
SPATIAL, DATA = APP / "spatial_data", APP / "pipeline" / "data"
OUT = REPO / "plots" / "QC"
WEB = 3857

OBS, NAT, DS = "#1f77b4", "forestgreen", "black"          # as in the app
USES = {  # siteUse: (label, color)
    "irrigation": ("Irrigation", "#8c510a"), "municipal": ("Municipal", "#7570b3"),
    "industrial": ("Industrial", "#666666"), "hydropower": ("Hydropower", "#17becf"),
    "interbasin": ("Export from UCRB", "#e7298a"), "intrabasin": ("Export within UCRB", "#ff7f0e"),
    "transbasin": ("Import", "#1b9e77"),
}
MONTHS = list("ONDJFMAMJJAS")
STARTS = np.cumsum([0, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31])
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]


def load_static():
    s = {}
    s["basins"] = gpd.read_parquet(SPATIAL / "all_UCOL_basins.parquet")
    s["gages"] = gpd.read_parquet(SPATIAL / "all_UCOL_gages.parquet").to_crs(WEB)
    s["dvrs"] = gpd.read_parquet(SPATIAL / "ucrb_diversion_master_table.parquet").to_crs(s["basins"].crs)
    r = pd.read_csv(SPATIAL / "storage_reservoirs.csv")
    s["res"] = gpd.GeoDataFrame(r, geometry=gpd.points_from_xy(r.lon, r.lat), crs=4326).to_crs(s["basins"].crs)
    s["info"] = pd.read_csv(APP / "timeseries" / "basin_info.csv", dtype={"gage": str}).set_index("gage")
    s["nat"] = pd.read_csv(DATA / "nat_results.csv", dtype={"gage": str}, low_memory=False).set_index("gage")
    return s


def by_day(s, ok, dowy):
    """Median and quartiles by day of water year on the ok days."""
    return s[ok].groupby(dowy[ok]).quantile([0.25, 0.5, 0.75]).unstack().reindex(range(365))


def draw(ax, q, color, label, band=True, lw=1.7):
    if band:
        ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.18, lw=0)
    ax.plot(q.index, q[0.5], color=color, lw=lw, label=label)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlim(0, 364)
    ax.set_xticks(STARTS, MONTHS)
    ax.axhline(0, color="#888888", lw=0.8, zorder=1)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if abs(v) >= 10 or v == int(v) else f"{v:g}"))
    ax.set_ylabel("cfs", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(color="#e8e8e8", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, frameon=False, loc="best")


def inflow_list(txt):
    """'gage:wy1-wy2:n;...' -> [(gage, 'wy1-wy2', n)]"""
    return [tuple(x.split(":")) for x in txt.split(";")] if isinstance(txt, str) and txt else []


def draw_map(ax, gage, s, inflows):
    geom = s["basins"].geometry[gage]
    crs = s["basins"].crs
    web = lambda g: gpd.GeoSeries([g], crs=crs).to_crs(WEB)
    web(geom).plot(ax=ax, facecolor="none", edgecolor="black", lw=1.8, zorder=4)
    for g, _, _ in inflows:
        web(s["basins"].geometry[g]).plot(ax=ax, facecolor=OBS, edgecolor=OBS, alpha=0.15, lw=0, zorder=2)
        web(s["basins"].geometry[g]).plot(ax=ax, facecolor="none", edgecolor=OBS, lw=1.0, zorder=3)
    handles = [Line2D([], [], color="black", lw=1.8, label="Basin")]
    d = s["dvrs"][s["dvrs"].within(geom)].to_crs(WEB)
    for use, (label, color) in USES.items():
        x = d[d.siteUse == use]
        if len(x):
            ax.scatter(x.geometry.x, x.geometry.y, s=20, color=color, edgecolor="white", lw=0.5, zorder=5)
            handles.append(Line2D([], [], marker="o", ls="", color=color, mec="white", ms=6, label=f"{label} ({len(x)})"))
    r = s["res"][s["res"].within(geom)].to_crs(WEB)
    if len(r):
        ax.scatter(r.geometry.x, r.geometry.y, s=48, marker="s", color="#ffd400", edgecolor="black", lw=0.7, zorder=6)
        handles.append(Line2D([], [], marker="s", ls="", color="#ffd400", mec="black", ms=7, label=f"Reservoir ({len(r)})"))
    p = s["gages"].geometry
    if inflows:
        ids = [g for g, _, _ in inflows]
        ax.scatter(p[ids].x, p[ids].y, s=60, marker="^", color=OBS, edgecolor="black", lw=0.7, zorder=7)
        handles.append(Line2D([], [], marker="^", ls="", color=OBS, mec="black", ms=8, label=f"Inflow gage ({len(ids)})"))
        for g in ids:
            ax.annotate(g, (p[g].x, p[g].y), xytext=(7, 5), textcoords="offset points", fontsize=7.5,
                        path_effects=HALO, zorder=9)
    ax.scatter(p[gage].x, p[gage].y, s=130, marker="*", color="red", edgecolor="black", lw=0.7, zorder=8)
    handles.append(Line2D([], [], marker="*", ls="", color="red", mec="black", ms=11, label="This gage"))

    # pad to the axes shape so the map fills its panel
    x0, y0, x1, y1 = web(geom).total_bounds
    box = ax.get_position(original=True)     # the full panel, not the aspect-shrunk box
    want = box.width * ax.figure.get_figwidth() / (box.height * ax.figure.get_figheight())
    w, h = (x1 - x0) * 1.1, (y1 - y0) * 1.1
    w, h = max(w, h * want), max(h, w / want)
    cxm, cym = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set_xlim(cxm - w / 2, cxm + w / 2)
    ax.set_ylim(cym - h / 2, cym + h / 2)
    for src in (cx.providers.Esri.WorldTerrain,
                "https://basemap.nationalmap.gov/arcgis/rest/services/USGSHydroCached/MapServer/tile/{z}/{y}/{x}"):
        try:
            cx.add_basemap(ax, source=src, attribution=False)
        except Exception as e:
            print(f"  {gage}: basemap skipped ({type(e).__name__})")
    # scale bar (Web Mercator metres are stretched by 1/cos(lat))
    lat = web(geom).centroid.to_crs(4326).y.iloc[0]
    k = 1 / np.cos(np.radians(lat))
    km = min((1, 2, 5, 10, 20, 50, 100, 200), key=lambda v: abs(v * 1000 * k - w * 0.2))
    bx, by = cxm - w * 0.47, cym - h * 0.46
    ax.plot([bx, bx + km * 1000 * k], [by, by], color="black", lw=3, zorder=9)
    ax.text(bx, by + h * 0.012, f"{km} km", fontsize=8, path_effects=HALO, zorder=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return handles


def page(gage, s):
    i, n = s["info"].loc[gage], s["nat"].loc[gage]
    d = pd.read_parquet(DATA / "naturalized_full" / f"{gage}.parquet")
    d = d.set_index(pd.to_datetime(d["date"]))
    wy = d.index.year + (d.index.month >= 10)
    nat, obs = d["Q_NAT2_cfs"], d["Q_unfilled_cfs"]
    leap = (d.index.month == 2) & (d.index.day == 29)
    ok = pd.Series(nat.notna() & obs.notna() & ~leap, index=d.index)
    noleap = pd.DatetimeIndex(["2001-%02d-%02d" % (m, 28 if (m, x) == (2, 29) else x)
                               for m, x in zip(d.index.month, d.index.day)])
    dowy = pd.Series((noleap.dayofyear - 274) % 365, index=d.index)

    fig = plt.figure(figsize=(14, 8.5))
    left = fig.add_gridspec(3, 1, left=0.055, right=0.515, top=0.885, bottom=0.05, hspace=0.3,
                            height_ratios=[1.6, 1, 1.1])
    a0, a1, a2 = (fig.add_subplot(left[k]) for k in range(3))
    fig.text(0.055, 0.955, f"{i['name']} (USGS-{gage})", fontsize=15, fontweight="bold")
    yrs = wy[ok.values]
    fig.text(0.055, 0.927, (f"Median by day of water year, shading = 25th-75th percentile; WY {yrs.min()}-{yrs.max()}, "
             f"days with measured flow and natural flow") if len(yrs) else "No days with both observed and natural flow",
             fontsize=9, color="#555555")

    if ok.any():
        draw(a0, by_day(obs, ok, dowy), OBS, "Observed")
        draw(a0, by_day(nat, ok, dowy), NAT, "Natural")
    elif obs.notna().any():
        draw(a0, by_day(obs, obs.notna() & ~leap, dowy), OBS, "Observed")
    style(a0, "Streamflow")
    use = ok if ok.any() else pd.Series(obs.notna() & ~leap, index=d.index)

    if "storage_change_cfs" in d:
        draw(a1, by_day(d["storage_change_cfs"], use, dowy), DS, None)
    else:
        a1.text(0.5, 0.6, "No reservoirs with storage records in this basin", transform=a1.transAxes, ha="center",
                fontsize=9, color="#555555")
    style(a1, "Reservoir storage change (dS), including evaporation, routed to the gage (+ = filling)")

    if "Q_CU_cfs" in d:
        shown = [u for u in USES if f"{u}_cfs" in d and d.loc[use, f"{u}_cfs"].abs().mean() > 0]
        draw(a2, by_day(-d["Q_CU_cfs"], use, dowy), "black", "Total", lw=2.0)
        if len(shown) > 1:
            for u in shown:
                draw(a2, by_day(-d[f"{u}_cfs"], use, dowy), USES[u][1], USES[u][0], band=False, lw=1.4)
    else:
        a2.text(0.5, 0.6, "No diversions in this basin", transform=a2.transAxes, ha="center", fontsize=9, color="#555555")
    style(a2, "Consumptive use and transfers (+ = water removed, - = imported)")

    # map and numbers
    inflows = inflow_list(i["inflow_gages"])
    am = fig.add_axes([0.545, 0.365, 0.44, 0.52])
    handles = draw_map(am, gage, s, inflows)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.54, 0.36), ncol=4, fontsize=8, frameon=False,
               columnspacing=1.2, handletextpad=0.4)

    neg = nat.lt(0)
    nval = int(nat.notna().sum())
    per_wy = neg.groupby(wy).sum()
    if nval:
        mon = neg.groupby(d.index.month).sum()
        head = f"Natural flow is negative {neg.sum() / nval * 365.25:.1f} days per year on average"
        sub = (f"{int(neg.sum()):,} of {nval:,} days ({100 * neg.mean() if nval == len(d) else 100 * neg.sum() / nval:.1f}%)"
               + (f"; most in WY {per_wy.idxmax()} ({per_wy.max()} days); lowest {nat.min():,.0f} cfs on {nat.idxmin():%Y-%m-%d}; "
                  f"most common month {pd.Timestamp(2001, mon.idxmax(), 1):%b}" if neg.any() else ""))
    else:
        head, sub = "No natural flow estimated", ""
    fig.text(0.545, 0.262, head, fontsize=13, fontweight="bold")
    fig.text(0.545, 0.252, textwrap.fill(sub, 100), fontsize=8.5, color="#555555", va="top")

    both = nat.notna() & obs.notna()
    res = n["trigger_reservoirs"] if isinstance(n["trigger_reservoirs"], str) else ""
    rows = [("Mean flow", f"observed {obs[both].mean():,.0f} cfs, natural {nat[both].mean():,.0f} cfs" if both.any() else "-"),
            ("Method", f"routed {int(n['wy_routing'])} water years, water balance {int(n['wy_water_balance'])}, "
                       f"missing storage {int(n['wy_nan_storage'])}"),
            ("Basin", f"{i['area_km2']:,.0f} km²; irrigation efficiency {i['irr_cu_factor']:.2f}; "
                      f"irrigated land to stream {i['glover_a_ft'] * 0.3048:,.0f} m"),
            ("Filled flow", f"{int((d['Q_cfs'].notna() & obs.isna()).sum()):,} days of observed flow gap-filled"),
            ("Reservoirs", res.replace(";", ", ") or "none")]
    if inflows:
        rows.append(("Inflows", "; ".join(f"{g} {s['info']['name'].get(g, '')} ({y}, n={c})" for g, y, c in inflows)))
    y = 0.205
    for k, v in rows:
        lines = textwrap.wrap(v, 88)
        lines = lines[:4] + ["..."] if len(lines) > 5 else lines
        fig.text(0.545, y, k, fontsize=8, fontweight="bold", va="top")
        fig.text(0.605, y, "\n".join(lines), fontsize=8, va="top", linespacing=1.25)
        y -= 0.008 + 0.0168 * len(lines)
    print(f"{gage} {i['name']}: {head}")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gages", nargs="+", default=["09355500"])
    p.add_argument("--all", action="store_true", help="every basin in basin_info.csv")
    p.add_argument("--png", action="store_true")
    a = p.parse_args()
    s = load_static()
    gages = list(s["info"].index) if a.all else a.gages
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("basin_qc.pdf" if len(gages) > 1 else f"basin_qc_{gages[0]}.pdf")
    with PdfPages(out) as pdf:
        for g in gages:
            fig = page(g, s)
            pdf.savefig(fig, dpi=150)
            if a.png:
                fig.savefig(OUT / f"basin_qc_{g}.png", dpi=110)
            plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

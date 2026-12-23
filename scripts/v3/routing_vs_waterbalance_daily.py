"""
Diagnostic (no pipeline change): daily natural flow from the current routing method (production
Q_NAT2 below reservoirs: routed natural inflows / frac_in) vs a water balance at the outlet
(standard-method Q_NAT2 + smoothed storage change of every trigger reservoir in the basin, missing
storage = 0; reservoir evaporation is already in Q_NAT), 2015-2018, at the gages that have USBR
natural flows (monthly, shown as steps for reference).

Noise metric (gages with both estimates, 2015-2018): SD of each daily series around its own 7-day centered mean,
as % of its mean flow. Higher = more day-to-day jitter.

    python scripts/v3/routing_vs_waterbalance_daily.py

Reads  pipeline/data/naturalized_full/, nat_results.csv, reservoir_storage_daily_af.parquet,
       spatial_data/storage_reservoirs.csv, all_UCOL_basins.parquet
Writes plots/routing_vs_waterbalance_daily_2015_2018.pdf, plots/routing_vs_waterbalance_noise.csv
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shiny-app" / "ucol_natural" / "pipeline"))
import common as C   # noqa: E402
import storage as ST  # noqa: E402
from usbr_flows import add_usbr   # noqa: E402

START, END = "2015-01-01", "2018-12-31"
PANELS = ["09380000", "09180500", "09315000", "09152500", "09379500", "09302000"]
COL = {"obs": "#9c9c9c", "routing": "#257de0", "wb": "#f47230", "usbr": "#1f1f1f"}


def load():
    sites = pd.read_csv(C.STORAGE_SITES_PATH)
    raw = pd.read_parquet(C.STORAGE_PATH)
    raw.index = pd.to_datetime(raw.index)
    dS = pd.DataFrame({r["name"]: ST.storage_change_cfs(raw[r["name"]], r.capacity_af)
                       for _, r in sites.iterrows()})
    pts = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat), crs=4326).to_crs(C.PROJ_CRS)
    basins = gpd.read_parquet(C.BASINS_PATH).to_crs(C.PROJ_CRS)
    prod = pd.read_csv(C.NAT_RESULTS_PATH, dtype={"gage": str}, low_memory=False).set_index("gage")
    out = {}
    for g in basins.index:
        if str(prod["below_res"].get(g)) != "True":
            continue
        d = pd.read_parquet(C.NATURALIZED_FULL_DIR / f"{g}.parquet")
        d = add_usbr(d.set_index(pd.to_datetime(d["date"])), g)
        if d["Q_NATUSBR_cfs"].notna().sum() < 365 * 10:
            continue
        if "irrigation_cfs" in d.columns:
            std = (d["Q_NAT_noag"] - d["irrigation_diversion_cfs"] + d["lagged_rf_cfs"]).clip(lower=0)
        else:
            std = d["Q_NAT_cfs"]
        names = pts[pts.within(basins.loc[g, "geometry"])]["name"].tolist()
        wb = std + dS[names].reindex(d.index).fillna(0).sum(axis=1)
        out[g] = pd.DataFrame({"obs": d["Q_unfilled_cfs"], "routing": d["Q_NAT2_cfs"], "wb": wb,
                               "usbr": d["Q_NATUSBR_cfs"]}).loc[START:END]
    return out, basins["name"]


def noise(s):
    s = s.dropna()
    return 100 * (s - s.rolling(7, center=True, min_periods=7).mean()).std() / s.mean()


def main():
    data, names = load()
    rows = [dict(gage=g, name=names[g], **{k: noise(df[k]) for k in ("obs", "routing", "wb")})
            for g, df in data.items()]
    nz = pd.DataFrame(rows).dropna(subset=["routing"]).sort_values("wb")   # San Rafael: no routing estimate
    nz.to_csv(C.FIGURES_DIR / "routing_vs_waterbalance_noise.csv", index=False, float_format="%.2f")
    print(nz.round(1).to_string(index=False))

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#1f1f1f",
                         "xtick.color": "#5c5c5c", "ytick.color": "#5c5c5c"})
    fig = plt.figure(figsize=(11, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.15], hspace=0.45, wspace=0.18)
    for k, g in enumerate(PANELS):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        df = data[g]
        ax.plot(df.index, df.obs / 1000, color=COL["obs"], lw=0.8, label="Observed")
        ax.plot(df.index, df.routing / 1000, color=COL["routing"], lw=1.0, label="Routing (current Q_NAT2)")
        ax.plot(df.index, df.wb / 1000, color=COL["wb"], lw=1.0, label="Water balance (standard + ΔS)")
        m = df.usbr.resample("MS").mean()
        ax.step(m.index, m / 1000, where="post", color=COL["usbr"], lw=0.9, ls=(0, (3, 2)),
                label="USBR natural flow (monthly)")
        ax.set_title(f"{names[g]} ({g})", fontsize=8.5, loc="left", color="#1f1f1f")
        ax.set_ylabel("Flow (1,000 cfs)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_xlim(pd.Timestamp(START), pd.Timestamp(END))
        ax.set_ylim(bottom=0)
        if k == 0:
            handles, labels = ax.get_legend_handles_labels()

    # noise dot plot, all gages
    ax = fig.add_subplot(gs[3, :])
    y = np.arange(len(nz))
    for k, off, lab in [("obs", -0.2, "Observed"), ("routing", 0.0, "Routing"), ("wb", 0.2, "Water balance")]:
        ax.scatter(nz[k], y + off, s=22, color=COL[k], edgecolor="white", linewidth=0.8, zorder=3, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n[:34]} ({g})" for g, n in zip(nz.gage, nz.name)], fontsize=7)
    ax.set_xlabel("Day-to-day noise, 2015-2018: SD around the 7-day centered mean (% of mean flow)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_xlim(left=0)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)

    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(top=0.95, bottom=0.05, left=0.25, right=0.98)
    out = C.FIGURES_DIR / "routing_vs_waterbalance_daily_2015_2018.pdf"
    fig.savefig(out)
    fig.savefig(C.DATA_DIR / "plots" / "routing_vs_waterbalance_daily_2015_2018.png", dpi=80)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

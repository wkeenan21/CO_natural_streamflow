"""Four-panel figure of how daily reservoir storage becomes the storage change used in natural flow.

A  storage record: sensor errors (excursions, hand-listed bad periods) removed, then gaps filled by straight lines
B  daily storage change (averaged with tomorrow's for the daily-mean sources) and the evaporation added to it
C  the sum of B, smoothed (naturalize.ds_resolution_filter), then also routed to the gage (route_storage_change)
D  the result with observed and natural flow at the gage
Panels follow the order of naturalize.load_storage and call its functions; the routed series is checked against the
saved storage_change_cfs. Works for a gage with one reservoir upstream. Colors as in plot_hydrographs.py.

    python scripts/v3/plot_storage_cleaning.py [--reservoir ... --gage ... --wy ... --title ...]
-> plots/storage_cleaning_steps.pdf / .png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "shiny-app/ucol_natural/pipeline"))
import common as C
import naturalize as N
import storage as ST

OBS, NAT, STO, EVAP = "royalblue", "forestgreen", "black", "#e6ab02"   # plot_hydrographs.py
FILL, ERR, BEFORE = "#d95f02", "#d62728", "#a8a8a8"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reservoir", default="Groundhog Reservoir")
    p.add_argument("--gage", default="09166500")
    p.add_argument("--wy", type=int, default=2026)
    p.add_argument("--title", default="Groundhog Reservoir and the Dolores River at Dolores, CO")
    p.add_argument("--data-dir", default=str(C.NATURALIZED_FULL_DIR), help="naturalized_full folder to read")
    p.add_argument("--out", default=str(REPO / "plots/storage_cleaning_steps"))
    a = p.parse_args()
    import geopandas as gpd

    sites = pd.read_csv(C.STORAGE_SITES_PATH)
    sites = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat), crs=4326).to_crs(C.PROJ_CRS)
    site = sites.set_index("name").loc[a.reservoir]
    raw = pd.read_parquet(C.STORAGE_PATH)[a.reservoir]
    dsr = pd.read_parquet(C.STORAGE_DS_PATH)
    dsr = dsr[a.reservoir] if a.reservoir in dsr else None
    days = pd.date_range(C.START_DATE, C.end_date())
    f = pd.read_parquet(Path(a.data_dir) / f"{a.gage}.parquet").set_index("date")

    # the steps of naturalize.load_storage and basin_storage_change
    qc = ST.qc_storage(raw, site.capacity_af, dsr)
    filled = qc.interpolate(method="time", limit_area="inside")
    change = ST.storage_change_cfs(None, t=qc)
    daily_mean = site.source in N.DAILY_MEAN_SOURCES
    if daily_mean:
        change = N.center_storage_change(change)
    evap = N.load_storage_evap(sites, days)[a.reservoir].reindex(change.index).fillna(0)
    total = change + evap
    smooth = N.ds_resolution_filter(total, N.storage_resolution_cfs(raw))
    km = pd.read_csv(C.RES_GAGE_DIST_PATH, index_col=0).rename(columns=C.fix_gage_id).at[a.reservoir, a.gage]
    routed, k = N.route_storage_change(smooth.reindex(f.index).fillna(0), km, f["Q_cfs"])

    w = slice(f"{a.wy - 1}-10-01", f"{a.wy}-09-30")
    raw = raw.reindex(days)
    # QC'd storage is raw storage shifted by a constant where level shifts were removed: draw raw on that datum
    raw = raw + (qc - raw).loc[w].median()
    removed = raw.where(qc.isna())
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    (A, B), (Cc, D) = axes

    A.plot(filled.loc[w] / 1000, color=FILL, lw=2, label="Filled by a straight line")
    A.plot(qc.loc[w] / 1000, color=STO, lw=2, label="Reported storage")
    A.plot(removed.loc[w] / 1000, color=ERR, ls="none", marker="x", ms=6, mew=1.6, label="Sensor error, removed")
    A.set_ylabel("Storage (thousand acre-feet)")
    A.set_title("A. Remove sensor errors and fill gaps", loc="left")

    B.fill_between(evap.loc[w].index, evap.loc[w], color=EVAP, lw=0, label="Reservoir evaporation, to be added")
    B.plot(change.loc[w], color=STO, lw=1.3, label="Daily storage change" + (" (two-day average)" if daily_mean else ""))
    B.set_title("B. Convert to storage change and add evaporation", loc="left")

    Cc.plot(total.loc[w], color=BEFORE, lw=1.2, label="Storage change + evaporation")
    Cc.plot(smooth.loc[w], color=FILL, lw=1.6, label="Smoothed")
    Cc.plot(routed.loc[w], color=STO, lw=1.8, label=f"Smoothed and routed {km:.0f} km to the gage")
    Cc.set_title("C. Smooth and route to the gage", loc="left")

    D.plot(routed.loc[w], color=STO, lw=1.4, label="Reservoir storage change (from C)")
    D.plot(f["Q_unfilled_cfs"].loc[w], color=OBS, lw=1.3, zorder=3, label="Observed flow")
    D.plot(f["Q_NAT2_cfs"].loc[w], color=NAT, lw=2.4, label="Estimated natural flow")
    D.set_title("D. Final storage change with observed and natural flow", loc="left")

    where = {A: "center", B: "lower left", Cc: "lower left", D: "upper right"}
    for ax in axes.flat:
        ax.grid(axis="y", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(10, 12, 2, 4, 6, 8)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.margins(x=0.01)
        if ax is not A:
            ax.axhline(0, color="gray", lw=0.6)
            ax.set_ylabel("Flow (cfs)")
        ax.legend(frameon=False, fontsize=8, loc=where[ax])
    fig.suptitle(f"{a.title}, water year {a.wy}", fontsize=12)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=170)
    err = (routed - f["storage_change_cfs"]).abs().loc[w].max()
    r = (total - total.shift()).abs().loc[w].mean(), (smooth - smooth.shift()).abs().loc[w].mean()
    print(f"removed {int(removed.loc[w].notna().sum())} days, missing {int(raw.loc[w].isna().sum())}; travel time "
          f"{k:.2f} d; day-to-day change {r[0]:.1f} -> {r[1]:.1f} cfs; "
          f"max difference from the saved storage change {err:.2g} cfs -> {a.out}.pdf")


if __name__ == "__main__":
    main()

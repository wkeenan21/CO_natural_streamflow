"""
Four stacked daily hydrographs for one water year, drawn like the app's hydrograph (app.py
plot_flows): observed flow, estimated natural flow (Q_NAT2), reservoir storage change
(storage_change_cfs, + = filling, includes reservoir evaporation), consumptive use stacked below
zero and transbasin imports above zero. Unlike the app, both kinds of transbasin export (outside
and within the CRB) are one category, and storage change is also drawn on routed days.

Everything shares one symmetric log axis: linear within +-linthresh (the power of ten at or below
the year's lowest observed flow, at least 1 cfs), logarithmic beyond. The stacked bands are
cumulative totals, so on this axis a band's thickness is not proportional to its volume.

    python scripts/v3/plot_hydrographs.py
    python scripts/v3/plot_hydrographs.py --wy 2018 --gages 09380000 09050700

Reads shiny-app/ucol_natural/timeseries/<gage>.parquet; writes plots/hydrographs_wy<year>.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mticker
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
APP_DIR = REPO / "shiny-app" / "ucol_natural"
TS_DIR = APP_DIR / "timeseries"
OUT_DIR = REPO / "plots"

GAGES = ["09380000", "09291000", "09304800", "09073400"]

# Same colors and stacking order as app.py (first = nearest zero); interbasin + intrabasin
# exports are summed into "exports".
CU = {
    "irrigation": ("irrigation", "#7aab74", ["irrigation"]),
    "evap": ("reservoir evaporation", "#e6ab02", ["evap"]),
    "exports": ("transbasin exports", "#d95f02", ["interbasin", "intrabasin"]),
    "municipal": ("municipal", "#7570b3", ["municipal"]),
    "industrial": ("industrial", "#666666", ["industrial"]),
    "hydropower": ("hydropower", "#1b7837", ["hydropower"]),
}
IMPORT = ("transbasin imported", "#e7298a", "transbasin")
STORAGE = "reservoir storage change"


def load(gage, wy):
    df = pd.read_parquet(TS_DIR / f"{gage}.parquet")
    df = df.set_index(pd.to_datetime(df["date"])).loc[f"{wy - 1}-10-01":f"{wy}-09-30"]
    for key, (_, _, types) in CU.items():
        cols = [f"{t}_cfs" for t in types if f"{t}_cfs" in df.columns]
        df[f"cu_{key}"] = df[cols].sum(axis=1) if cols else 0.0
    return df


def plot_panel(ax, df):
    """Draw every series on one symmetric log axis. Return {label: handle} for the legend."""
    handles = {}
    x = df.index
    stack = [k for k in CU if df[f"cu_{k}"].abs().sum() > 0]
    if stack:
        polys = ax.stackplot(x, *[df[f"cu_{k}"] for k in stack],
                             colors=[CU[k][1] for k in stack], alpha=0.6, lw=0.5)
        handles.update({CU[k][0]: p for k, p in zip(stack, polys)})
    imp = f"{IMPORT[2]}_cfs"
    if imp in df.columns and df[imp].abs().sum() > 0:
        handles[IMPORT[0]] = ax.fill_between(x, 0, df[imp], color=IMPORT[1], alpha=0.6, lw=0.5)
    ax.axhline(0, color="gray", lw=0.6)

    if "storage_change_cfs" in df.columns and df["storage_change_cfs"].abs().sum() > 0:
        handles[STORAGE], = ax.plot(x, df["storage_change_cfs"], color="black", lw=1.2)
    handles["observed flow"], = ax.plot(x, df["Q_unfilled_cfs"], color="royalblue", lw=1.5)
    handles["estimated natural flow"], = ax.plot(x, df["Q_NAT2_cfs"], color="forestgreen", lw=2)

    low = df["Q_unfilled_cfs"][df["Q_unfilled_cfs"] > 0].min()
    linthresh = max(1.0, 10.0 ** np.floor(np.log10(low)))
    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.6)
    # fixed ticks: the symlog locator also labels decades inside the linear part, which overlap at 0
    decades = linthresh * 10.0 ** np.arange(6)
    minor = np.outer(decades, np.arange(2, 10)).ravel()
    lims = ax.get_ylim()
    ax.yaxis.set_major_locator(mticker.FixedLocator(np.r_[-decades[::-1], 0, decades]))
    ax.yaxis.set_minor_locator(mticker.FixedLocator(np.r_[-minor[::-1], minor]))
    ax.set_ylim(lims)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(color="#f0f0f0", which="major")
    ax.set_axisbelow(True)
    return handles


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wy", type=int, default=2020, help="water year (Oct 1 - Sep 30)")
    p.add_argument("--gages", nargs="+", default=GAGES)
    p.add_argument("--out", type=Path, help="output file, .png or .pdf (default plots/hydrographs_wy<year>.png)")
    args = p.parse_args()

    info = pd.read_csv(TS_DIR / "basin_info.csv", dtype={"gage": str}).set_index("gage")
    n = len(args.gages)
    fig = plt.figure(figsize=(10, 3.4 * n))
    outer = fig.add_gridspec(n, 1, hspace=0.28)
    axes = []
    handles = {}
    for i, gage in enumerate(args.gages):
        ax = fig.add_subplot(outer[i], sharex=axes[0] if axes else None)
        axes.append(ax)
        handles.update(plot_panel(ax, load(gage, args.wy)))
        name = info.loc[gage, "name"] if gage in info.index else gage
        ax.set_title(f"({chr(97 + i)}) {name} (USGS-{gage})", loc="left", fontsize=11)
        ax.set_ylabel("Flow (cfs, symmetric log)")
        if i < n - 1:
            ax.tick_params(labelbottom=False)

    axes[-1].set_xlabel(f"Water year {args.wy}")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[-1].set_xlim(pd.Timestamp(f"{args.wy - 1}-10-01"), pd.Timestamp(f"{args.wy}-09-30"))
    fig.align_ylabels(axes)

    order = ["observed flow", "estimated natural flow", STORAGE,
             IMPORT[0]] + [v[0] for v in CU.values()]
    labels = [k for k in order if k in handles]
    fig.legend([handles[k] for k in labels], labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.995), frameon=False)
    fig.subplots_adjust(top=0.935, bottom=0.05)

    out = args.out or OUT_DIR / f"hydrographs_wy{args.wy}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

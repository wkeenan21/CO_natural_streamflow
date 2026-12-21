"""
How the hybrid method builds natural flow at Yampa River below Stagecoach Reservoir (09237500), 2026-12-21.

Natural flow = G (natural flow of the inflow gage, Yampa above Stagecoach 09237450, routed down) + filtered leftover.
Leftover = water balance at the outlet - G: the 11% of the basin below the inflow gage, plus Stagecoach's storage
change with the sign reversed (Stagecoach has no storage record, so the water balance lacks it).

(a) Mean by day of the water year over the routed years: G, natural flow, observed flow below the dam.
(b) The same for the leftover: before and after the filter, and the flow the ungaged area would give if it
    yielded like the gaged area (G x ungaged / gaged area).
(c, d) One water year, daily, with the filter's kept events shaded.

    python scripts/v3/plot_hybrid_stagecoach.py [--gage 09237500] [--wy 2011]
Writes plots/QC/hybrid_components_<gage>_WY<wy>.pdf and .png
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "shiny-app" / "ucol_natural"
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#333333"
MONTHS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]
MONTH_START = [0, 31, 61, 92, 123, 151, 182, 212, 243, 273, 304, 335]   # day of water year (non-leap)


def load(gage):
    d = pd.read_parquet(APP / "pipeline" / "data" / "naturalized_full" / f"{gage}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date")
    d = d[d["nat_method"].astype(str).str.contains("rout")]          # routed (hybrid) days only
    d["wy"] = d.index.year + (d.index.month >= 10)
    d["dowy"] = (d.index - pd.to_datetime((d["wy"] - 1).astype(str) + "-10-01").values).days
    return d


def wrap(text, width=205):
    return "\n".join(textwrap.wrap(text, width))


def label_end(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.plot([x], [y], "o", ms=4, color=color, mec="white", mew=1.2, zorder=5)


def style(ax, ylabel):
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel(ylabel)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gage", default="09237500")
    p.add_argument("--wy", type=int, default=2011)
    a = p.parse_args()

    info = pd.read_csv(APP / "timeseries" / "basin_info.csv", dtype={"gage": str}).set_index("gage").loc[a.gage]
    fy = pd.read_csv(APP / "pipeline" / "data" / "frac_in.csv", dtype={"gage": str})
    gaged = fy.loc[fy["gage"] == a.gage, "frac_covered"].median()      # share of basin area above the inflow gage(s)
    inflow = info["inflow_gages"].split(":")[0]
    d = load(a.gage)
    years = sorted(d["wy"].unique())
    d["expected"] = d["G_routed_inflow_cfs"] * (1 - gaged) / gaged

    cols = ["G_routed_inflow_cfs", "Q_NAT2_cfs", "Q_unfilled_cfs", "local_inflow_raw_cfs", "local_inflow_cfs", "expected"]
    clim = d[d["dowy"] < 365].groupby("dowy")[cols].mean().rolling(7, center=True, min_periods=1).mean()

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.2), gridspec_kw={"height_ratios": [1.25, 1]})
    fig.suptitle(f"How the hybrid method builds natural flow: {info['name']} ({a.gage})", fontsize=13,
                 fontweight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.955, wrap(f"Natural flow = upstream natural flow routed down (inflow gage {inflow}, {gaged:.0%} of the "
             f"basin) + filtered leftover.   Leftover = water balance at this gage - routed upstream flow: the "
             f"{1 - gaged:.0%} of the basin below the inflow gage, plus Stagecoach's storage change with the sign "
             "reversed (no storage record, so the water balance lacks it). Filter: rises >= 3 sigma above the 31-day "
             "running median for >= 2 days are kept; everything else becomes a 31-day running mean."),
             fontsize=8.8, color="#555555", va="top")

    # (a) seasonal components
    x = clim.index
    A = ax[0, 0]
    for c, col, name, lw in [("G_routed_inflow_cfs", BLUE, "Upstream natural flow, routed", 2),
                             ("Q_NAT2_cfs", AQUA, "Natural flow (hybrid)", 2.4),
                             ("Q_unfilled_cfs", GRAY, "Observed below the dam", 1.6)]:
        A.plot(x, clim[c], color=col, lw=lw, ls="--" if c == "Q_unfilled_cfs" else "-", label=name)
    A.set_title(f"(a) Mean by day of water year, WY{years[0]}-{years[-1]} ({len(years)} years)", loc="left", fontsize=10)
    style(A, "cfs")
    A.legend(frameon=False, fontsize=8.5, loc="upper left")

    # (b) seasonal leftover
    B = ax[0, 1]
    B.plot(x, clim["local_inflow_raw_cfs"], color=GRAY, lw=1.4, label="Leftover before filter")
    B.plot(x, clim["local_inflow_cfs"], color=ORANGE, lw=2.2, label="Leftover after filter (added to natural flow)")
    B.plot(x, clim["expected"], color=BLUE, lw=1.6, ls=":",
           label=f"If the area below the inflow gage yielded\nlike the area above it (upstream x {1 - gaged:.2f}/{gaged:.2f})")
    B.fill_between(x, clim["local_inflow_cfs"], 0, where=clim["local_inflow_cfs"] < 0, color=ORANGE, alpha=0.15, lw=0)
    B.set_title("(b) The leftover, same mean", loc="left", fontsize=10)
    style(B, "cfs")
    B.legend(frameon=False, fontsize=8.5, loc="upper left")
    lo = clim.loc[150:240, "local_inflow_cfs"]
    B.annotate("below 0: Stagecoach filling\n(local area cannot have\nnegative inflow)", (lo.idxmin(), lo.min()),
               xytext=(lo.idxmin() + 45, lo.min() + 2), fontsize=8.5, color=INK, va="center",
               arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    hi = clim.loc[300:364, "local_inflow_cfs"]
    B.annotate("Stagecoach releasing", (hi.idxmax(), hi.max()), xytext=(hi.idxmax() - 95, hi.max() + 9),
               fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    for axx in (A, B):
        axx.set_xticks(MONTH_START)
        axx.set_xticklabels(MONTHS)
        axx.set_xlim(0, 364)

    # (c, d) one water year, daily
    w = d[d["wy"] == a.wy]
    C, D = ax[1, 0], ax[1, 1]
    C.plot(w.index, w["G_routed_inflow_cfs"], color=BLUE, lw=1.6, label="Upstream natural flow, routed")
    C.plot(w.index, w["Q_NAT2_cfs"], color=AQUA, lw=1.8, label="Natural flow (hybrid)")
    C.plot(w.index, w["Q_unfilled_cfs"], color=GRAY, lw=1.3, ls="--", label="Observed below the dam")
    C.set_title(f"(c) Water year {a.wy}, daily", loc="left", fontsize=10)
    style(C, "cfs")
    C.legend(frameon=False, fontsize=8.5, loc="upper left")
    ev = w["local_inflow_event"].fillna(False).astype(bool)
    for axx in (D,):
        for k, grp in (ev != ev.shift()).cumsum()[ev].groupby((ev != ev.shift()).cumsum()[ev]):
            axx.axvspan(grp.index[0], grp.index[-1] + pd.Timedelta(days=1), color=ORANGE, alpha=0.12, lw=0)
    D.plot(w.index, w["local_inflow_raw_cfs"], color=GRAY, lw=1.1, label="Leftover before filter")
    D.plot(w.index, w["local_inflow_cfs"], color=ORANGE, lw=1.9, label="Leftover after filter")
    D.plot(w.index, w["expected"], color=BLUE, lw=1.4, ls=":", label="Area-scaled upstream flow")
    D.fill_between([], [], color=ORANGE, alpha=0.12, label="Kept daily as events (storms, melt)")
    D.set_title(f"(d) Leftover, water year {a.wy}", loc="left", fontsize=10)
    style(D, "cfs")
    D.legend(frameon=False, fontsize=8.5, loc="upper left")
    for axx in (C, D):
        axx.xaxis.set_major_locator(mdates.MonthLocator())
        axx.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axx.set_xlim(pd.Timestamp(f"{a.wy - 1}-10-01"), pd.Timestamp(f"{a.wy}-09-30"))

    m = d.groupby(d.index.month)[["local_inflow_cfs", "Q_NAT2_cfs"]].mean()
    fig.text(0.01, 0.005, wrap(f"Annual means over the routed years: upstream routed {d['G_routed_inflow_cfs'].mean():.0f} cfs, "
             f"leftover {d['local_inflow_cfs'].mean():.1f} cfs ({d['local_inflow_cfs'].mean() / d['G_routed_inflow_cfs'].mean():.1%} "
             f"of upstream; area ratio {(1 - gaged) / gaged:.1%}), natural flow {d['Q_NAT2_cfs'].mean():.0f} cfs, observed "
             f"{d['Q_unfilled_cfs'].mean():.0f} cfs. Leftover after filter: April {m.loc[4, 'local_inflow_cfs']:+.0f} cfs, "
             f"September {m.loc[9, 'local_inflow_cfs']:+.0f} cfs. Panels (a)-(b) are 7-day smoothed."),
             fontsize=8.3, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    out = REPO / "plots" / "QC" / f"hybrid_components_{a.gage}_WY{a.wy}"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print(f"-> {out}.pdf / .png")


if __name__ == "__main__":
    main()

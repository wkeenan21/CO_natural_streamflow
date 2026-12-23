"""
Natural flow by method at reservoir gages: routing (Muskingum-routed inflow Q_NAT2 / frac_in, the
production choice where data allow) vs the water balance (observed + depletions + storage change,
`nat2_water_balance_cfs`, computed every day at every gage and independent of upstream methods,
so it is exactly what the gage would get if routing were dropped everywhere).

Only days where the gage used routing (nat_method == 'routing') and both series exist are compared.
Per gage (one row):
  left    median by day of water year (25-75th percentile shaded for both methods), observed flow and
          USBR natural flow (monthly, stepped) on the same water years
  middle  one example water year, daily
  right   mean monthly difference (water balance - routing, cfs)
Stats in the left title box: monthly KGE vs USBR for each method, negative days, mean |day-to-day change|.
Prototype lines (2026-12-18, scripts/v3/hybrid_local_inflow.py): hybrid (routed gaged inflow + filtered
local inflow) and routing + events (volume neutral).

    python scripts/v3/routing_vs_waterbalance_hydrographs.py
Writes plots/routing_vs_waterbalance_hydrographs.pdf (+ .png)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_local_inflow as H  # noqa: E402
from usbr_flows import add_usbr  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FULL = REPO / "shiny-app" / "ucol_natural" / "pipeline" / "data" / "naturalized_full"
INFO = REPO / "shiny-app" / "ucol_natural" / "timeseries" / "basin_info.csv"
GAGES = ["09234500", "09355500", "09050700", "09109000", "09219200", "09380000"]
EXAMPLE_WY = {"09219200": 2019}     # default 2011
COL = {"obs": "#9aa5b1", "rt": "#1b7837", "wb": "#d95f02", "usbr": "black", "hy": "#7570b3", "ev": "#e7298a"}
ALL_SERIES = [("Q_NAT2_cfs", "rt", "routing"), ("nat2_water_balance_cfs", "wb", "water balance"),
          ("hybrid_cfs", "hy", "hybrid"), ("hybrid_ev_cfs", "ev", "routing + events")]
MONTHS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]
TICKS = [1, 32, 62, 93, 124, 152, 183, 213, 244, 274, 305, 336]


def kge(o, s):
    m = pd.concat([o, s], axis=1).dropna()
    o, s = m.iloc[:, 0], m.iloc[:, 1]
    return 1 - np.sqrt((o.corr(s) - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2 + (s.std() / o.std() - 1) ** 2)


def load(g):
    d = add_usbr(H.hybrid(g).loc["1980-10-01":], g)
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    d["wy"] = d.index.year + (d.index.month >= 10)
    d["dowy"] = d.groupby("wy").cumcount() + 1
    ok = d["nat_method"].eq("routing") & d["Q_NAT2_cfs"].notna() & d["nat2_water_balance_cfs"].notna()
    full = ok.groupby(d["wy"]).transform("sum") == 365            # whole water years only
    return d, d[ok & full]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="default plots/routing_vs_waterbalance_hydrographs[_<methods>].pdf")
    ap.add_argument("--methods", default="rt,wb,hy,ev",
                    help="comma list of rt (routing), wb (water balance), hy (hybrid), ev (routing + events)")
    a = ap.parse_args()
    keys = a.methods.split(",")
    SERIES = [t for t in ALL_SERIES if t[1] in keys]
    if a.out is None:
        sfx = "" if a.methods == "rt,wb,hy,ev" else "_" + "_".join(keys)
        a.out = str(REPO / "plots" / f"routing_vs_waterbalance_hydrographs{sfx}.pdf")
    labs = {"rt": "routing", "wb": "WB", "hy": "hybrid", "ev": "rt+events"}
    shade_keys = [k for k in keys if k in ("rt", "wb")] or [k for k in keys if k == "hy"]
    names = pd.read_csv(INFO, dtype={"gage": str}).set_index("gage")["name"]

    fig, axs = plt.subplots(len(GAGES), 3, figsize=(17, 3.3 * len(GAGES)),
                            gridspec_kw=dict(width_ratios=[1.3, 1.3, 0.8]))
    rows = []
    for i, g in enumerate(GAGES):
        d, c = load(g)
        rt, wb = c["Q_NAT2_cfs"], c["nat2_water_balance_cfs"]
        mon = c.resample("MS").mean(numeric_only=True)
        st = dict(gage=g, name=names.get(g, g), n_wy=c["wy"].nunique(), wy=f"{c['wy'].min()}-{c['wy'].max()}")
        has_usbr = "Q_NATUSBR_cfs" in c and c["Q_NATUSBR_cfs"].notna().sum() > 365
        for col, key, _ in ALL_SERIES:
            x = c[col]
            st[f"mean_{key}"] = x.mean()
            st[f"neg_{key}"] = int((x < 0).sum())
            st[f"rough_{key}"] = x.diff().abs().mean()
            st[f"peak_{key}"] = x.groupby(c["wy"]).max().median()
            if has_usbr:
                st[f"kge_{key}"] = kge(mon["Q_NATUSBR_cfs"], mon[col])
        rows.append(st)

        # left: median hydrograph
        ax = axs[i, 0]
        for col, key, lab in [("Q_unfilled_cfs", "obs", "observed")] + SERIES:
            q = c.groupby("dowy")[col].quantile([0.25, 0.5, 0.75]).unstack()
            if key in shade_keys:
                ax.fill_between(q.index, q[0.25], q[0.75], color=COL[key], alpha=0.15, lw=0)
            ax.plot(q.index, q[0.5], color=COL[key], lw=1.2 if key == "obs" else 1.5, label=lab)
        if has_usbr:
            u = c.groupby("dowy")["Q_NATUSBR_cfs"].median()
            ax.plot(u.index, u.values, color=COL["usbr"], lw=1.2, ls="--", drawstyle="steps-mid", label="USBR")
        def four(k, f):
            return " / ".join(f.format(st[f"{k}_{key}"]) for _, key, _ in SERIES)
        txt = (f"{st['n_wy']} routed WY ({st['wy']}); {' / '.join(labs[k] for k in keys)}\n"
               f"negative days: {four('neg', '{:d}')}\n"
               f"mean |daily change|: {four('rough', '{:,.0f}')} cfs\n"
               f"median annual peak: {four('peak', '{:,.0f}')} cfs")
        if has_usbr:
            txt += f"\nmonthly KGE vs USBR: {four('kge', '{:.2f}')}"
        ax.text(0.01, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7.5,
                bbox=dict(facecolor="white", alpha=0.85, lw=0))
        ax.set_title(f"({'abcdef'[i]}) {st['name']} ({g})", loc="left", fontsize=10)
        ax.set_xticks(TICKS, MONTHS, fontsize=8); ax.set_xlim(1, 365); ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        ax.set_ylabel("cfs")
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8, loc="upper right")

        # middle: example water year
        ax = axs[i, 1]
        wys = sorted(c["wy"].unique())
        want = EXAMPLE_WY.get(g, 2011)
        wy = want if want in wys else wys[-1]
        e = c[c["wy"] == wy]
        ax.plot(e.index, e["Q_unfilled_cfs"], color=COL["obs"], lw=1, label="observed")
        for col, key, lab in SERIES:
            ax.plot(e.index, e[col], color=COL[key], lw=1.4 if key == "rt" else 1.1, label=lab)
        if has_usbr:
            ax.plot(e.index, e["Q_NATUSBR_cfs"], color=COL["usbr"], lw=1, ls="--", label="USBR")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(f"Water year {wy}", loc="left", fontsize=10)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)

        # right: monthly mean difference
        ax = axs[i, 2]
        order = [10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        if "rt" in keys:      # others minus routing
            ref, ref_lab, others = rt, "routing", SERIES[1:]
        else:                 # others minus the first method (e.g. hybrid - water balance)
            ref, ref_lab, others = c[SERIES[0][0]], SERIES[0][2], SERIES[1:]
        wbar = 0.8 / max(len(others), 1)
        for j, (col, key, lab) in enumerate(others):
            diff = (c[col] - ref).groupby(c.index.month).mean().reindex(order)
            ax.bar(np.arange(12) + (j - (len(others) - 1) / 2) * wbar, diff.values, color=COL[key],
                   width=wbar * 0.92, label=lab)
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_xticks(range(12), [m[0] for m in MONTHS], fontsize=8)
        ax.set_title(f"{' / '.join(l for _, _, l in others)} minus {ref_lab}, monthly mean (cfs)",
                     loc="left", fontsize=9)
        if i == 0:
            ax.legend(fontsize=7)
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.3)

    desc = {"rt": "routing (green)", "wb": "water balance (orange)",
            "hy": "hybrid = routed gaged inflow + filtered local inflow (purple)",
            "ev": "routing + events, volume neutral (pink)"}
    fig.suptitle("Natural flow by method on routed water years: " + ", ".join(desc[k] for k in keys),
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = Path(a.out)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=110, bbox_inches="tight")
    s = pd.DataFrame(rows)
    s.to_csv(out.with_suffix(".csv"), index=False)
    pd.set_option("display.width", 220)
    print(s.round(2).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()

"""
Components of the hybrid natural flow vs routing, one page per basin-year (prototype, 2026-12-18).

(a) Natural flow: observed, water balance, routing, hybrid. Red bands: hybrid < 0 while routing >= 0.
(b) Routing = routed gaged inflow G + ungaged share G x (1 / frac_in - 1).
(c) Hybrid local inflow: L_raw = water balance - G, its 31-day running median (baseline), the event
    threshold (baseline + 3 sigma), the smoothed non-event part, events (shaded) and the hybrid local
    inflow (= smoothed + events). Routing's ungaged share for comparison. Hybrid = G + local inflow.
(d) What L_raw is made of: each water-balance term at the outlet minus the same term summed over the
    year's inflow gages (unrouted), plus "inflow adjustments" (Muskingum timing of the inflows and, where
    an inflow gage itself uses routing, its routing - water balance). The lines sum to L_raw in (c).
    Water balance = observed + storage change (incl. evaporation) + irrigation diversions added back
    + lagged irrigation return flow (negative) + imports / other consumptive use.

    python scripts/v3/plot_hybrid_components.py
Writes plots/hybrid_components.pdf (+ one .png per page)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_local_inflow as H  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CASES = [  # gage, water year, why
    ("09149500", 2020, "hybrid negative where routing is not (211 days)"),
    ("09380000", 2011, "storm below the inflow gages (Oct 2010)"),
    ("09219200", 2019, "early low-elevation melt below the inflow gage (Apr 2019)"),
]
COL = {"obs": "#9aa5b1", "rt": "#1b7837", "rt_u": "#a6dba0", "wb": "#d95f02", "hy": "#7570b3",
       "ev": "#e7298a", "neg": "#ec4647"}
TERMS = [("Q", "observed flow", "#257de0"), ("dS", "storage change (incl. evaporation)", "#00b894"),
         ("div", "irrigation diversions added back", "#f2a600"),
         ("rf", "lagged irrigation return flow", "#ec4647"),
         ("oth", "imports / other consumptive use", "#8c564b"),
         ("adj", "inflow adjustments (timing, inflow method)", "0.35")]


def terms(d):
    """Water-balance terms (cfs) whose sum is nat2_water_balance_cfs."""
    z = pd.Series(0.0, index=d.index)
    col = lambda c: d[c].fillna(0) if c in d.columns else z  # noqa: E731
    return pd.DataFrame({
        "Q": d["Q_cfs"],
        "dS": col("storage_change_cfs"),
        "div": -col("irrigation_diversion_cfs"),
        "rf": col("lagged_rf_cfs"),
        "oth": -(col("Q_CU_cfs") - col("irrigation_cfs")),
    })


def case_frame(g, wy, dm):
    d = H.hybrid(g)
    f = pd.read_csv(H.FRAC, dtype={"gage": str})
    f = f[(f["gage"] == g) & (f["water_year"] == wy)].iloc[0]
    sl = slice(f"{wy - 1}-10-01", f"{wy}-09-30")
    c = d.loc[sl].copy()
    parts = H.local_filter_parts(d["L_raw_cfs"]).loc[sl]
    T = terms(c)
    inflows = f["inflow_gages"].split(";")
    Tin = 0
    Gu = 0
    wb_in = 0
    for h in inflows:
        x = H.load_gage(h).reindex(d.index)
        q2 = x["Q_NAT2_cfs"].interpolate(limit=36, limit_area="inside")
        Gu = Gu + q2.loc[sl]
        Tin = Tin + terms(x.loc[sl])
        wb_in = wb_in + x["nat2_water_balance_cfs"].loc[sl]
    D = T - Tin
    # L_raw = WB_out - G_routed = sum(T - Tin) + (WB_in - Gu) + (Gu - G_routed)
    D["adj"] = (wb_in - Gu) + (Gu - c["G_cfs"])
    return c, parts, D, f, inflows


def main():
    out = REPO / "plots" / "hybrid_components.pdf"
    names = pd.read_csv(REPO / "shiny-app/ucol_natural/timeseries/basin_info.csv",
                        dtype={"gage": str}).set_index("gage")["name"]
    dm = pd.read_csv(H.DM, dtype={"gage": str}).set_index("gage")
    with PdfPages(out) as pdf:
        for n, (g, wy, why) in enumerate(CASES):
            c, p, D, f, inflows = case_frame(g, wy, dm)
            chk = (D.sum(axis=1) - c["L_raw_cfs"]).abs().max()
            print(f"{g} WY{wy}: |sum of terms - L_raw| max {chk:.2f} cfs; "
                  f"neg days hybrid {(c['hybrid_cfs'] < 0).sum()}, routing {(c['Q_NAT2_cfs'] < 0).sum()}")
            x = c.index
            fig, axs = plt.subplots(4, 1, figsize=(13, 14), sharex=True,
                                    gridspec_kw=dict(height_ratios=[1.2, 1, 1.1, 1.2]))
            negmask = (c["hybrid_cfs"] < 0) & (c["Q_NAT2_cfs"] >= 0)

            def shade(ax):
                ax.fill_between(x, 0, 1, where=negmask.values, transform=ax.get_xaxis_transform(),
                                color=COL["neg"], alpha=0.10, lw=0, step="mid")

            # (a) natural flow
            ax = axs[0]
            shade(ax)
            ax.plot(x, c["Q_unfilled_cfs"], color=COL["obs"], lw=1.2, label="observed")
            ax.plot(x, c["nat2_water_balance_cfs"], color=COL["wb"], lw=0.9, label="water balance")
            ax.plot(x, c["Q_NAT2_cfs"], color=COL["rt"], lw=1.8, label="routing")
            ax.plot(x, c["hybrid_cfs"], color=COL["hy"], lw=1.6, label="hybrid")
            ax.set_title("(a) Natural flow (red bands: hybrid < 0, routing >= 0)", loc="left", fontsize=10)
            ax.legend(fontsize=8, loc="upper right", ncol=4)

            # (b) routing build
            ax = axs[1]
            shade(ax)
            ax.fill_between(x, 0, c["G_cfs"], color=COL["rt"], alpha=0.35, lw=0,
                            label="routed gaged inflow G")
            ax.fill_between(x, c["G_cfs"], c["Q_NAT2_cfs"], color=COL["rt_u"], alpha=0.9, lw=0,
                            label=f"ungaged share G x (1/frac_in - 1), frac_in = {f['frac_in']:.2f}" + (" (negative: G above routing)" if f["frac_in"] > 1 else ""))
            ax.plot(x, c["Q_NAT2_cfs"], color=COL["rt"], lw=1.4, label="routing = G / frac_in")
            ax.set_title(f"(b) Routing: inflow gages {', '.join(inflows)} "
                         f"({100 * f['frac_covered']:.0f}% of the area), Muskingum-routed and scaled",
                         loc="left", fontsize=10)
            ax.legend(fontsize=8, loc="upper right")

            # (c) hybrid local inflow
            ax = axs[2]
            shade(ax)
            ax.plot(x, c["L_raw_cfs"], color="0.55", lw=0.8, label="water balance - G (L_raw)")
            ax.plot(x, p["base"], color="black", lw=1, ls="--", label="31-day running median")
            ax.plot(x, p["thresh"], color="black", lw=0.8, ls=":", label="event threshold (median + 3 sigma)")
            ax.plot(x, p["rest"], color=COL["hy"], lw=1, ls="--", label="31-day mean of non-event part")
            ax.fill_between(x, p["rest"], p["out"], where=p["event"].values, color=COL["ev"], alpha=0.35,
                            lw=0, label="events (kept daily)")
            ax.plot(x, p["out"], color=COL["hy"], lw=1.6, label="hybrid local inflow")
            ax.plot(x, c["Q_NAT2_cfs"] - c["G_cfs"], color=COL["rt"], lw=1.2,
                    label="routing's ungaged share (b)")
            ax.axhline(0, color="0.4", lw=0.6)
            ax.set_title("(c) Local (ungaged-area) inflow: hybrid = G + hybrid local inflow",
                         loc="left", fontsize=10)
            ax.legend(fontsize=7.5, loc="upper right", ncol=2)

            # (d) terms of L_raw
            ax = axs[3]
            shade(ax)
            for k, lab, colr in TERMS:
                ax.plot(x, D[k], color=colr, lw=1.3, label=lab)
            ax.plot(x, c["L_raw_cfs"], color="0.55", lw=0.8, ls="-", label="sum = L_raw (as in c)")
            ax.axhline(0, color="0.4", lw=0.6)
            ax.set_title("(d) L_raw by water-balance term: outlet minus the inflow gages' sum",
                         loc="left", fontsize=10)
            ax.legend(fontsize=7.5, loc="upper right", ncol=2)

            for ax in axs:
                ax.set_ylabel("cfs")
                ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
                ax.grid(alpha=0.3)
                ax.spines[["top", "right"]].set_visible(False)
            axs[-1].xaxis.set_major_locator(mdates.MonthLocator())
            axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
            neg = int(negmask.sum())
            fig.suptitle(f"{names.get(g, g)} ({g}), water year {wy}: {why}\n"
                         f"means: routing {c['Q_NAT2_cfs'].mean():,.0f}, hybrid {c['hybrid_cfs'].mean():,.0f}, "
                         f"water balance {c['nat2_water_balance_cfs'].mean():,.0f} cfs; "
                         f"days hybrid < 0 and routing >= 0: {neg}",
                         x=0.01, ha="left", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(fig)
            fig.savefig(out.with_name(f"{out.stem}_{n + 1}_{g}_WY{wy}.png"), dpi=90)
            plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

"""
How the hybrid natural flow is built, one page per basin-year (prototype, 2026-12-18).

(a) Routed inflows: each inflow gage's natural flow (Q_NAT2), Muskingum-routed to the outlet, stacked;
    their sum is G. Water balance (orange) and hybrid (purple) on top.
(b) Leftover = water balance - G (gray), 31-day running median (dashed), noise threshold = median +
    3 sigma (dotted; band shaded), the smoothed non-event part (purple dashed) and events (pink).
(c) Result: G + smoothed leftover + events = hybrid, vs the water balance.
(d) sigma by calendar month: robust SD of the leftover's day-to-day changes (1.4826 MAD / sqrt 2),
    over the whole record; the selected water year's months are marked.

    python scripts/v3/plot_hybrid_method.py
Writes plots/hybrid_method.pdf (+ one .png per page)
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
CASES = [("09380000", 2011), ("09234500", 2011), ("09219200", 2019)]
STACK = ["#257de0", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8c564b", "#9aa5b1", "#17becf"]
COL = {"wb": "#d95f02", "hy": "#7570b3", "ev": "#e7298a", "obs": "#4d4d4d"}
MONTHS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]


def main():
    out = REPO / "plots" / "hybrid_method.pdf"
    info = pd.read_csv(REPO / "shiny-app/ucol_natural/timeseries/basin_info.csv",
                       dtype={"gage": str}).set_index("gage")
    dm = pd.read_csv(H.DM, dtype={"gage": str}).set_index("gage")
    fr = pd.read_csv(H.FRAC, dtype={"gage": str})
    with PdfPages(out) as pdf:
        for n, (g, wy) in enumerate(CASES):
            d = H.hybrid(g)
            parts = H.local_filter_parts(d["L_raw_cfs"])
            sl = slice(f"{wy - 1}-10-01", f"{wy}-09-30")
            c, p = d.loc[sl], parts.loc[sl]
            row = fr[(fr["gage"] == g) & (fr["water_year"] == wy)].iloc[0]
            inflows = row["inflow_gages"].split(";")
            routed = {}
            for h in inflows:
                q = H.load_gage(h)["Q_NAT2_cfs"].reindex(d.index).interpolate(limit=36, limit_area="inside")
                routed[h] = H.route(q, h, g, dm).loc[sl]
            R = pd.DataFrame(routed)
            R = R[R.mean().sort_values(ascending=False).index]          # largest at the bottom
            chk = (R.sum(axis=1) - c["G_cfs"]).abs().max()
            sig_m = parts["sigma"].groupby(parts.index.month).first().reindex([10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9])
            print(f"{g} WY{wy}: |sum routed inflows - G| max {chk:.1f} cfs; sigma by month "
                  + ", ".join(f"{m} {v:,.0f}" for m, v in zip(MONTHS, sig_m.values)))

            fig = plt.figure(figsize=(15, 12.5))
            gs = fig.add_gridspec(3, 2, width_ratios=[4.2, 1], height_ratios=[1.15, 1.1, 1], wspace=0.18, hspace=0.28)
            ax_a = fig.add_subplot(gs[0, 0])
            ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
            ax_c = fig.add_subplot(gs[2, 0], sharex=ax_a)
            ax_d = fig.add_subplot(gs[1, 1])
            ax_t = fig.add_subplot(gs[0, 1]); ax_t.axis("off")
            ax_e = fig.add_subplot(gs[2, 1]); ax_e.axis("off")
            x = c.index

            # (a) routed inflows stacked
            base = np.zeros(len(x))
            for j, h in enumerate(R.columns):
                v = R[h].fillna(0).values
                ax_a.fill_between(x, base, base + v, color=STACK[j % len(STACK)], alpha=0.75, lw=0,
                                  label=f"{info['name'].get(h, h)} ({h})")
                base = base + v
            ax_a.plot(x, c["nat2_water_balance_cfs"], color=COL["wb"], lw=1.0, label="water balance")
            ax_a.plot(x, c["hybrid_cfs"], color=COL["hy"], lw=1.6, label="hybrid")
            ax_a.set_title(f"(a) Routed inflows (stacked; sum = G, {100 * row['frac_covered']:.0f}% of the "
                           f"basin area). Gap between G and the water balance = leftover", loc="left", fontsize=10)
            ax_a.legend(fontsize=7.5, loc="upper left", ncol=2 if len(R.columns) > 3 else 1)

            # (b) leftover with threshold
            ax_b.fill_between(x, p["base"], p["thresh"], color="0.85", alpha=0.6, lw=0,
                              label="noise band: median to median + 3 sigma (smoothed)")
            ax_b.plot(x, c["L_raw_cfs"], color="0.45", lw=0.8, label="leftover = water balance - G")
            ax_b.plot(x, p["base"], color="black", lw=1, ls="--", label="31-day running median")
            ax_b.plot(x, p["thresh"], color="black", lw=0.8, ls=":", label="threshold = median + 3 sigma")
            ax_b.plot(x, p["rest"], color=COL["hy"], lw=1.3, ls="--", label="31-day mean of non-event part")
            ev = p["event"].values
            ax_b.fill_between(x, p["rest"], p["out"], where=ev, color=COL["ev"], alpha=0.45, lw=0,
                              label="events: >= 2 days above threshold, kept daily")
            ax_b.axhline(0, color="0.4", lw=0.6)
            ax_b.set_title("(b) Leftover water balance and the noise threshold", loc="left", fontsize=10)
            ax_b.legend(fontsize=7.5, loc="upper right", ncol=2)

            # (c) result
            ax_c.fill_between(x, 0, c["G_cfs"], color=STACK[0], alpha=0.25, lw=0, label="G (routed inflows)")
            ax_c.plot(x, c["nat2_water_balance_cfs"], color=COL["wb"], lw=0.9, label="water balance")
            ax_c.plot(x, c["hybrid_cfs"], color=COL["hy"], lw=1.6,
                      label="hybrid = G + smoothed leftover + events")
            ax_c.axhline(0, color="0.4", lw=0.6)
            ax_c.set_title("(c) Result", loc="left", fontsize=10)
            ax_c.legend(fontsize=7.5, loc="upper right")

            for ax in (ax_a, ax_b, ax_c):
                ax.set_ylabel("cfs")
                ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
                ax.grid(alpha=0.3)
                ax.spines[["top", "right"]].set_visible(False)
            ax_c.xaxis.set_major_locator(mdates.MonthLocator())
            ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            plt.setp(ax_a.get_xticklabels(), visible=False)
            plt.setp(ax_b.get_xticklabels(), visible=False)

            # (d) sigma by month
            ax_d.bar(range(12), sig_m.values, color="0.6", width=0.75)
            ax_d.set_xticks(range(12), [m[0] for m in MONTHS], fontsize=8)
            ax_d.set_title("(d) Noise level sigma by month\n(whole record), cfs", loc="left", fontsize=10)
            ax_d.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
            ax_d.grid(axis="y", alpha=0.3)
            ax_d.spines[["top", "right"]].set_visible(False)

            # text: the year in numbers
            vol = lambda s: s.mean()  # noqa: E731
            E = p["E"].where(p["event"], 0)
            txt = (f"Water year {wy}, means (cfs)\n"
                   f"  water balance   {vol(c['nat2_water_balance_cfs']):>9,.0f}\n"
                   f"  G (inflows)     {vol(c['G_cfs']):>9,.0f}\n"
                   f"  leftover        {vol(c['L_raw_cfs']):>9,.0f}\n"
                   f"    smoothed      {vol(p['rest']):>9,.0f}\n"
                   f"    events        {vol(E):>9,.0f}\n"
                   f"  hybrid          {vol(c['hybrid_cfs']):>9,.0f}\n"
                   f"  routing (G/frac_in, frac_in {row['frac_in']:.2f})\n"
                   f"                  {vol(c['Q_NAT2_cfs']):>9,.0f}\n\n"
                   f"event days {int(p['event'].sum())}\n"
                   f"mean |daily change|: WB {c['nat2_water_balance_cfs'].diff().abs().mean():,.0f}, "
                   f"hybrid {c['hybrid_cfs'].diff().abs().mean():,.0f}")
            ax_t.text(0.0, 1.0, txt, va="top", family="monospace", fontsize=8.5, transform=ax_t.transAxes)
            ax_e.text(0.0, 1.0,
                      "Steps\n1. G = sum of routed inflow\n   natural flow (no frac_in)\n"
                      "2. leftover = WB - G\n3. sigma: robust SD of the\n   leftover's daily changes,\n"
                      "   per calendar month\n4. threshold = 31-day median\n   + 3 sigma; >= 2 days above\n"
                      "   = event (extended to where\n   it meets the median)\n"
                      "5. rest: 31-day mean\n   (dips are always rest)\n6. hybrid = G + rest + events",
                      va="top", fontsize=8.5, transform=ax_e.transAxes)
            fig.suptitle(f"Hybrid method: {info['name'].get(g, g)} ({g}), water year {wy}",
                         x=0.01, ha="left", fontsize=13)
            pdf.savefig(fig, bbox_inches="tight")
            fig.savefig(out.with_name(f"{out.stem}_{n + 1}_{g}_WY{wy}.png"), dpi=90, bbox_inches="tight")
            plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

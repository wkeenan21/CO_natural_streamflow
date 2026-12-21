"""
When and where natural streamflow is estimated (2026-12-21): one row per gage, smallest basin at the top,
one column per day from WY1980.

    blank  no observed flow and no natural flow
    blue   observed flow (Q_cfs: measured or gap-filled), no natural flow
    green  natural flow (Q_NAT2_cfs)

Natural flow on a day without observed flow (routed days at an outlet with a gap) also counts as green;
the number of such days is printed and written in the caption.

    python scripts/v3/plot_estimate_coverage.py
Writes plots/natural_flow_coverage.pdf and .png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[2]
TS = REPO / "shiny-app" / "ucol_natural" / "timeseries"
BLUE, GREEN = "#257de0", "#008a17"
START = pd.Timestamp("1979-10-01")


def main():
    info = pd.read_csv(TS / "basin_info.csv", dtype={"gage": str}).set_index("gage").sort_values("area_km2")
    gages = [g for g in info.index if (TS / f"{g}.parquet").exists()]
    days = pd.date_range(START, "2026-09-30")
    grid = np.zeros((len(gages), len(days)), dtype=np.int8)
    nat_no_obs = 0
    for i, g in enumerate(gages):
        d = pd.read_parquet(TS / f"{g}.parquet", columns=["date", "Q_cfs", "Q_NAT2_cfs"])
        d = d.set_index(pd.to_datetime(d["date"])).reindex(days)
        obs, nat = d["Q_cfs"].notna().values, d["Q_NAT2_cfs"].notna().values
        grid[i] = np.where(nat, 2, np.where(obs, 1, 0))
        nat_no_obs += int((nat & ~obs).sum())

    n_obs, n_nat = (grid > 0).sum(), (grid == 2).sum()
    gage_any = (grid == 2).any(axis=1).sum()
    print(f"{len(gages)} gages, {n_obs:,} gage-days with observed or natural flow, {n_nat:,} with natural flow "
          f"({n_nat / n_obs:.0%}), {gage_any} gages with any natural flow; natural without observed: {nat_no_obs:,}")

    fig, ax = plt.subplots(figsize=(12, 8.5))
    x0, x1 = mdates.date2num(days[0]), mdates.date2num(days[-1] + pd.Timedelta(days=1))
    ax.imshow(grid, aspect="auto", interpolation="nearest", extent=(x0, x1, len(gages), 0),
              cmap=ListedColormap(["white", BLUE, GREEN]), vmin=0, vmax=2)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator(5, month=1, day=1))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1, month=1, day=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(mdates.date2num(pd.Timestamp("1980-01-01")), x1)
    ax.set_yticks([])
    ax.set_ylabel(f"{len(gages)} gages, by drainage area\n"
                  f"smallest ({info['area_km2'].min():.0f} km²) at top, largest ({info['area_km2'].max():,.0f} km²) at bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("When and where natural streamflow is estimated, Upper Colorado River Basin",
                 loc="left", fontsize=13, fontweight="bold")
    ax.legend(handles=[Patch(color=GREEN, label=f"Observed and natural flow ({n_nat:,} gage-days)"),
                       Patch(color=BLUE, label=f"Observed flow only ({n_obs - n_nat:,} gage-days)"),
                       Patch(facecolor="white", edgecolor="#999999", label="Neither")],
              loc="upper left", bbox_to_anchor=(0, -0.06), ncol=3, frameon=False, fontsize=9.5)
    fig.text(0.01, 0.01, f"Observed flow = measured or gap-filled (Q_cfs). {gage_any} of {len(gages)} gages have natural "
             f"flow on some days.\nNatural flow on days without observed flow ({nat_no_obs:,} gage-days, routed days "
             "at an outlet gap) is shown green.\nThe timeseries start on 1981-01-01.", fontsize=8.3, color="#555555")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = REPO / "plots" / "natural_flow_coverage"
    fig.savefig(out.with_suffix(".pdf"), dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"-> {out}.pdf / .png")


if __name__ == "__main__":
    main()

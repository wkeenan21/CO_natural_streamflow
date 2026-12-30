"""Paired-catchment test of natural flow: does Q_NAT2 at an influenced gage have the hydrograph shape of a similar,
mostly uninfluenced catchment?

    python scripts/v3/paired_catchments.py                      # Cimarron nr Cimarron vs Uncompahgre nr Ouray
    python scripts/v3/paired_catchments.py --pair 09126000 09146020 [--pair INFLUENCED REFERENCE ...]

Three daily series: observed (Q_unfilled_cfs) and natural (Q_NAT2_cfs) at the influenced gage, observed at the
reference gage. Only water years complete in all three are used; Feb 29 is dropped.
Left column: flow in mm/day (cfs / basin area). Right column: each day as % of that water year's flow, which removes the
difference in water yield and leaves only shape. Lines are medians by day of water year; the band is the reference's
25th-75th percentile range.

Scores (reference = truth, so a perfect natural flow estimate still would not score 1: the catchments differ):
  median_*  the median hydrographs; the 90% range resamples water years (500 draws)
  yearly_*  median over water years of the score of each single year's % of annual flow
  half_day  day of water year by which half the year's flow has passed (median over years)
Writes plots/paired_catchments.png / .pdf and plots/paired_catchments_scores.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TS_DIR = REPO / "shiny-app" / "ucol_natural" / "timeseries"
DEFAULT_PAIRS = [("09126000", "09146020")]
CFS_KM2_TO_MMD = 0.0283168466 * 86400 / 1000   # cfs per km2 -> mm/day
MONTHS = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]
MONTH_START = np.cumsum([0, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31])
SEASONS = {"Oct-Mar": (0, 182), "Apr-Jul": (182, 304), "Aug-Sep": (304, 365)}
REF, OBS, NAT = "reference_obs", "influenced_obs", "influenced_nat"
STYLE = {REF: ("black", 1.8), OBS: ("#1f77b4", 1.6), NAT: ("forestgreen", 1.8)}   # observed / natural as in the app


def read(gage, col, area):
    d = pd.read_parquet(TS_DIR / f"{gage}.parquet", columns=["date", col])
    return d.set_index(pd.to_datetime(d["date"]))[col] / area * CFS_KM2_TO_MMD


def load_pair(influenced, reference, info):
    """{series: array (water years, 365 days) in mm/day} and the water years shared by all three."""
    a, b = info.loc[influenced, "area_km2"], info.loc[reference, "area_km2"]
    df = pd.DataFrame({REF: read(reference, "Q_unfilled_cfs", b), OBS: read(influenced, "Q_unfilled_cfs", a),
                       NAT: read(influenced, "Q_NAT2_cfs", a)})
    df = df[~((df.index.month == 2) & (df.index.day == 29))]
    wy = df.index.year + (df.index.month >= 10)
    good = df.notna().all(axis=1).groupby(wy).agg(["sum", "size"])
    wys = good.index[(good["sum"] == 365) & (good["size"] == 365)]
    if not len(wys):
        raise SystemExit(f"{influenced} / {reference}: no water year complete in all three series")
    df = df[wy.isin(wys)]
    return {s: df[s].to_numpy().reshape(len(wys), 365) for s in df}, wys


def nse(sim, obs):
    return 1 - ((sim - obs) ** 2).sum(-1) / ((obs - obs.mean(-1, keepdims=True)) ** 2).sum(-1)


def pct_of_year(q):
    return 100 * q / q.sum(axis=1, keepdims=True)


def scores(q, seed=0, draws=500):
    pct = {s: pct_of_year(v) for s, v in q.items()}
    n = len(q[REF])
    picks = np.random.default_rng(seed).integers(0, n, (draws, n))
    rows = []
    for s in (OBS, NAT, REF):
        r = {"series": s, "mean_mm_yr": q[s].sum(1).mean(),
             "half_day": np.median((np.cumsum(pct[s], axis=1) >= 50).argmax(1)) + 1,
             "median_peak_mm_d": np.median(q[s].max(1))}
        r |= {f"pct_{k}": np.median(pct[s][:, a:b].sum(1)) for k, (a, b) in SEASONS.items()}
        if s != REF:
            for tag, d in (("mm", q), ("shape", pct)):
                r[f"median_nse_{tag}"] = nse(np.median(d[s], 0), np.median(d[REF], 0))
                boot = [nse(np.median(d[s][p], 0), np.median(d[REF][p], 0)) for p in picks]
                r[f"median_nse_{tag}_p05"], r[f"median_nse_{tag}_p95"] = np.percentile(boot, [5, 95])
            r["yearly_nse_shape"] = np.median(nse(pct[s], pct[REF]))
        rows.append(r)
    better = nse(pct[NAT], pct[REF]) > nse(pct[OBS], pct[REF])
    rows[1]["years_nat_better"] = better.sum()
    return pd.DataFrame(rows)


def short(name):
    return name.rsplit(",", 1)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", nargs=2, action="append", metavar=("INFLUENCED", "REFERENCE"))
    p.add_argument("--out", type=Path, default=REPO / "plots" / "paired_catchments")
    args = p.parse_args()
    pairs = args.pair or DEFAULT_PAIRS
    info = pd.read_csv(TS_DIR / "basin_info.csv", dtype={"gage": str}).set_index("gage")

    fig, axes = plt.subplots(len(pairs), 2, figsize=(12, 4.6 * len(pairs)), squeeze=False)
    table = []
    for row, (inf, ref) in zip(axes, pairs):
        q, wys = load_pair(inf, ref, info)
        t = scores(q)
        table.append(t.assign(influenced=inf, reference=ref, n_years=len(wys), first_wy=wys[0], last_wy=wys[-1]))
        label = {REF: f"{short(info.loc[ref, 'name'])}: observed (reference)",
                 OBS: f"{short(info.loc[inf, 'name'])}: observed", NAT: f"{short(info.loc[inf, 'name'])}: natural (estimated)"}
        sc = t.set_index("series")
        for ax, data, tag, ylabel, title in (
                (row[0], q, "mm", "Flow (mm/day)", "Median flow per unit area"),
                (row[1], {s: pct_of_year(v) for s, v in q.items()}, "shape", "Share of the year's flow (% per day)",
                 "Median share of annual flow (shape only)")):
            x = np.arange(365)
            lo, hi = np.percentile(data[REF], [25, 75], axis=0)
            ax.fill_between(x, lo, hi, color="black", alpha=0.10, lw=0, label="Reference, 25th-75th percentile")
            for s in (REF, OBS, NAT):
                ax.plot(x, np.median(data[s], 0), color=STYLE[s][0], lw=STYLE[s][1], label=label[s])
            ax.set(xlim=(0, 364), ylabel=ylabel, xticks=MONTH_START)
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]) if min(np.median(v, 0).min() for v in data.values()) < 0 else 0)
            ax.set_xticklabels(MONTHS, ha="left", fontsize=9)
            ax.set_title(title, loc="left", fontsize=11)
            ax.grid(color="#e8e8e8", lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.text(0.02, 0.95, f"WY {wys[0]}-{wys[-1]}, n = {len(wys)}\nNSE against reference\n"
                    f"  observed: {sc.loc[OBS, f'median_nse_{tag}']:.2f}\n  natural: {sc.loc[NAT, f'median_nse_{tag}']:.2f}",
                    transform=ax.transAxes, va="top", fontsize=9, color="#333333")
        h, l = row[0].get_legend_handles_labels()
        leg = row[0].legend(h[1:] + h[:1], l[1:] + l[:1], loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2,
                            frameon=False, fontsize=9)
        leg.set_in_layout(False)   # it spans both panels; don't let it squeeze them
    fig.tight_layout(h_pad=5)
    for ext in ("png", "pdf"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight", bbox_extra_artists=[row[0].get_legend() for row in axes])
    out = pd.concat(table, ignore_index=True)
    out.round(3).to_csv(f"{args.out}_scores.csv", index=False)
    print(out.round(3).T.to_string())


if __name__ == "__main__":
    main()

"""
One-at-a-time sensitivity of the median natural-flow hydrograph to irrigation efficiency and
the Glover return-flow timescale.

Reads four naturalize.py runs made with --out-dir pipeline/data/sensitivity_oat/<run>, each
changing one parameter from production (flood 0.5, sprinkler 0.8, T = 5,000 ft2/day):
  ie-low    flood 0.2, sprinkler 0.6
  ie-high   flood 0.6, sprinkler 0.9
  T-1000    T = 1,000 ft2/day   (--timescale-mult 5: slower, longer-lagged return flow)
  T-50000   T = 50,000 ft2/day  (--timescale-mult 0.1: return flow arrives almost at once)

    python pipeline/plot_sensitivity_oat.py
    python pipeline/plot_sensitivity_oat.py --gages 09306500 09379500 --linear

One row per gage. Left: production and the low/high efficiency runs; right: production and the
two transmissivity runs. Each line is the daily median of Q_NAT2 by day of water year over
complete water years (WY_RANGE; 365 days with a value in every run, Feb 29 dropped). The area
between production and each bound is lightly shaded. "Mean irrigation efficiency" is the basin's
irr_cu_factor in each run's basin_info.csv (flood/sprinkler/drip efficiencies weighted by the
basin's irrigated area shares). Efficiency = consumed fraction of diverted water, so higher
efficiency gives higher natural flow.

Outputs
  <repo>/plots/sensitivity_oat_hydrographs.pdf (_linear.pdf with --linear)
  pipeline/data/plots/sensitivity_oat_hydrographs.csv   median hydrographs (cfs) per gage and run
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OAT_DIR = C.DATA_DIR / "sensitivity_oat"
WY_RANGE = (1982, 2025)
DEFAULT_GAGES = ['09306500', '09379500', '09380000']   # White nr Watson, San Juan nr Bluff, Lees Ferry
MONTH_START = np.cumsum([0, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31])
MONTHS = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep']

PROD = '#008a17'                                  # reference palette: green
IE_RUNS = {'ie-high': '#f47230', 'ie-low': '#6a4ce2'}         # orange, violet
T_RUNS = {'T-50000': ('#257de0', (0, (5, 2))), 'T-1000': ('#ec4647', (0, (1.5, 1.5)))}  # blue, red
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'


def run_dir(run):
    return C.TIMESERIES_DIR if run == 'production' else OAT_DIR / run / "timeseries"


def load_gage(gage, runs):
    """Daily Q_NAT2 (cfs) of every run on complete shared water years, with wy and day-of-WY."""
    q = {}
    for run in runs:
        d = pd.read_parquet(run_dir(run) / f"{gage}.parquet", columns=['date', 'Q_NAT2_cfs'])
        q[run] = d.set_index(pd.to_datetime(d['date']))['Q_NAT2_cfs']
    q = pd.DataFrame(q)
    q = q[~((q.index.month == 2) & (q.index.day == 29))]
    q['wy'] = q.index.year + (q.index.month >= 10)
    q = q[q['wy'].between(*WY_RANGE)]
    full = q.groupby('wy')[list(runs)].apply(lambda g: len(g) == 365 and g.notna().all().all())
    q = q[q['wy'].isin(full[full].index)].copy()
    q['dowy'] = q.groupby('wy').cumcount()
    return q


def cu_factor(run, gage):
    b = pd.read_csv(run_dir(run) / "basin_info.csv", dtype={'gage': str}).set_index('gage')
    return b.loc[gage, 'irr_cu_factor']


def style_axis(ax, log):
    if log:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(mticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(0, 364)
    ax.set_xticks(MONTH_START)
    ax.set_xticklabels(MONTHS)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gages', nargs='+', default=DEFAULT_GAGES)
    p.add_argument('--linear', action='store_true', help='linear instead of log y-axis')
    args = p.parse_args()
    runs = ['production', *IE_RUNS, *T_RUNS]
    for run in runs[1:]:
        if not (OAT_DIR / run / "timeseries").exists():
            raise SystemExit(f"{OAT_DIR / run} not found; run naturalize.py --out-dir for each run")
    params = {r: json.loads((OAT_DIR / r / "run_params.json").read_text()) for r in runs[1:]}
    names = pd.read_csv(C.BASIN_INFO_PATH, dtype={'gage': str}).set_index('gage')['name']
    gages = [C.fix_gage_id(g) for g in args.gages]

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9, 'axes.edgecolor': INK2,
                         'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK,
                         'text.color': INK})
    n = len(gages)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3.1 * n + 1.0), sharex=True, sharey='row', squeeze=False)
    rows = []
    for i, gage in enumerate(gages):
        q = load_gage(gage, runs)
        med = q.groupby('dowy')[runs].median()
        x = med.index.values
        wys = q['wy'].unique()
        for run in runs:
            rows.append(pd.DataFrame({'gage': gage, 'run': run, 'dowy': x, 'median_Q_NAT2_cfs': med[run].values}))
        axl, axr = axes[i]

        # left: irrigation efficiency
        ie = {r: cu_factor(r, gage) for r in ['production', *IE_RUNS]}
        lab = {'ie-high': 'Upper', 'ie-low': 'Lower'}
        for run, color in IE_RUNS.items():
            axl.fill_between(x, med['production'], med[run], color=color, alpha=0.13, lw=0)
            pp = params[run]
            axl.plot(x, med[run], color=color, lw=1.4,
                     label=f"{lab[run]}: mean efficiency {ie[run]:.2f} "
                           f"(flood {pp['flood_eff']:g}, sprinkler {pp['sprinkler_eff']:g})")
        axl.plot(x, med['production'], color=PROD, lw=2.0, zorder=3,
                 label=f"Production: mean efficiency {ie['production']:.2f} (flood 0.5, sprinkler 0.8)")
        h, l = axl.get_legend_handles_labels()
        order = [2, 0, 1]   # production, upper, lower
        axl.legend([h[k] for k in order], [l[k] for k in order], loc='upper left', fontsize=7.5,
                   frameon=True, framealpha=0.9, edgecolor='none', handlelength=2.2)

        # right: transmissivity / timescale
        for run, (color, ls) in T_RUNS.items():
            axr.fill_between(x, med['production'], med[run], color=color, alpha=0.13, lw=0)
            T = params[run]['glover_T']
            lag = 'shorter' if T > 5000 else 'longer'
            axr.plot(x, med[run], color=color, lw=1.6, ls=ls,
                     label=f"T = {T:,.0f} ft²/day ({lag} return-flow lag)")
        axr.plot(x, med['production'], color=PROD, lw=2.0, zorder=3,
                 label="Production: T = 5,000 ft²/day")
        h, l = axr.get_legend_handles_labels()
        axr.legend([h[k] for k in order], [l[k] for k in order], loc='upper left', fontsize=7.5,
                   frameon=True, framealpha=0.9, edgecolor='none', handlelength=2.6)

        for ax in (axl, axr):
            style_axis(ax, not args.linear)
        axl.set_ylabel('Median natural flow (cfs)')
        gname = names.get(gage, gage).split(',')[0]
        axl.set_title(f"({chr(97 + 2 * i)}) {gname}: irrigation efficiency", loc='left', fontsize=9)
        axr.set_title(f"({chr(98 + 2 * i)}) {gname}: return-flow timescale", loc='left', fontsize=9)
        axr.text(0.99, 0.97, f"USGS-{gage}\nWY{wys.min()}–{wys.max()}, n = {len(wys)}",
                 transform=axr.transAxes, ha='right', va='top', fontsize=7.5, color=INK2)
        # headroom above the peak for the legend
        lo, hi = np.nanmin(med.values), np.nanmax(med.values)
        if args.linear:
            axl.set_ylim(0, hi * 1.45)
        else:
            axl.set_ylim(lo / 1.3, hi * 3.5)

    fig.text(0.5, 0.008, "Daily median of Q_NAT2 by day of water year. One parameter changed at a time; "
             "shading = area between production and each run. Efficiency = consumed fraction of diverted "
             "water;\nmean efficiency = basin irrigated-area-weighted value. Glover timescale a²S/T with "
             f"S = 0.2: lower transmissivity T spreads return flow over a longer time."
             + ("" if args.linear else " Log scale."), ha='center', fontsize=7.5, color=INK2)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.08, right=0.985, top=1 - 0.35 / h, bottom=0.75 / h, hspace=0.28, wspace=0.08)

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    C.VALIDATION_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out = C.FIGURES_DIR / f"sensitivity_oat_hydrographs{'_linear' if args.linear else ''}.pdf"
    fig.savefig(out)
    t = pd.concat(rows)
    t.to_csv(C.VALIDATION_PLOT_DIR / "sensitivity_oat_hydrographs.csv", index=False, float_format='%.4g')
    print(f"wrote {out}")
    s = t.pivot_table(index=['gage', 'dowy'], columns='run', values='median_Q_NAT2_cfs')
    for gage in gages:
        g = s.loc[gage]
        pct = (g.div(g['production'], axis=0) - 1) * 100
        print(gage, names.get(gage, gage))
        print('  median-hydrograph volume vs production (%):', (g.sum() / g['production'].sum() * 100 - 100).round(1).to_dict())
        print('  range of daily % change:', {r: (round(pct[r].min(), 1), round(pct[r].max(), 1)) for r in runs[1:]})


if __name__ == '__main__':
    main()

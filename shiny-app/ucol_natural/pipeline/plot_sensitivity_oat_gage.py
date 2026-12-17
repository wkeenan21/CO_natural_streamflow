"""
One-at-a-time sensitivity at a single gage (default Colorado River at Lees Ferry).

Uses the runs in pipeline/data/sensitivity_oat/ (see plot_sensitivity_oat.py).

    python pipeline/plot_sensitivity_oat_gage.py
    python pipeline/plot_sensitivity_oat_gage.py --gage 09379500

(a) median hydrograph, production and the upper/lower irrigation efficiency runs (linear axis)
(b) median hydrograph, production and the T = 50,000 / 1,000 ft2/day runs (log axis)
(c) % change from production in four annual metrics of daily Q_NAT2, each a mean over complete
    water years: annual volume, annual peak (largest daily flow), annual minimum (smallest daily
    flow) and annual flow range (peak - minimum). Production's own value is under each group.

Outputs
  <repo>/plots/sensitivity_oat_<gage>.pdf
  pipeline/data/plots/sensitivity_oat_<gage>_metrics.csv
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import matplotlib.ticker as mticker
from plot_sensitivity_oat import (OAT_DIR, IE_RUNS, T_RUNS, MONTHS, MONTH_START,
                                  load_gage, cu_factor)

# Theme of scripts/v3/usbr_median_hydrographs.py: matplotlib defaults, light grid, forestgreen
# natural flow, 1.6 pt lines, 0.18 shading, size-8 tick labels, size-9 axis labels.
PROD = 'forestgreen'
LW, SHADE, GRID, NOTE = 1.6, 0.18, '#e8e8e8', '#555555'


def style_axis(ax, log):
    if log:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(mticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlim(0, 364)
    ax.set_xticks(MONTH_START)
    ax.set_xticklabels(MONTHS, fontsize=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(axis='y', labelsize=8)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)

CFS_TO_CMS = 0.028316847
METRICS = {  # key -> (label, production-value formatter)
    'volume': ('Annual volume', lambda v: f"{v * CFS_TO_CMS * 86400 / 1e9:,.1f} × 10⁹ m³"),
    'peak':   ('Annual peak flow', lambda v: f"{v:,.0f} cfs"),
    'min':    ('Annual minimum flow', lambda v: f"{v:,.0f} cfs"),
    'range':  ('Annual flow range (peak − min)', lambda v: f"{v:,.0f} cfs"),
}


def annual_metrics(q, runs):
    """Mean over water years: volume (cfs-days), peak, minimum and range (cfs)."""
    g = q.groupby('wy')[runs]
    mx, mn = g.max(), g.min()
    return pd.DataFrame({'volume': g.sum().mean(), 'peak': mx.mean(), 'min': mn.mean(),
                         'range': (mx - mn).mean()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gage', default='09380000')
    args = p.parse_args()
    gage = C.fix_gage_id(args.gage)
    runs = ['production', *IE_RUNS, *T_RUNS]
    params = {r: json.loads((OAT_DIR / r / "run_params.json").read_text()) for r in runs[1:]}
    name = pd.read_csv(C.BASIN_INFO_PATH, dtype={'gage': str}).set_index('gage')['name'].get(gage, gage)

    q = load_gage(gage, runs)
    med = q.groupby('dowy')[runs].median()
    x = med.index.values
    wys = q['wy'].unique()
    ie = {r: cu_factor(r, gage) for r in ['production', *IE_RUNS]}
    labels = {
        'production': 'Reference',
        'ie-high': "High irrigation efficiency",
        'ie-low': "Low irrigation efficiency",
        'T-50000': 'T = 50,000 ft²/day',
        'T-1000': 'T = 1,000 ft²/day',
    }

    fig = plt.figure(figsize=(11, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.45, wspace=0.2)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, :])

    # (a) efficiency, linear
    for run, color in IE_RUNS.items():
        axa.fill_between(x, med['production'], med[run], color=color, alpha=SHADE, lw=0)
        axa.plot(x, med[run], color=color, lw=LW,
                 label=f"{'High' if run == 'ie-high' else 'Low'}: irrigation efficiency {ie[run]:.2f}")
    axa.plot(x, med['production'], color=PROD, lw=LW, zorder=3,
             label=f"Reference: irrigation efficiency {ie['production']:.2f}")
    # (b) transmissivity, log
    for run, (color, ls) in T_RUNS.items():
        axb.fill_between(x, med['production'], med[run], color=color, alpha=SHADE, lw=0)
        T = params[run]['glover_T']
        axb.plot(x, med[run], color=color, lw=LW, ls=ls,
                 label=f"T = {T:,.0f} ft²/day")
    axb.plot(x, med['production'], color=PROD, lw=LW, zorder=3, label="Reference: T = 5,000 ft²/day")
    order = [2, 0, 1]
    for ax, log in ((axa, False), (axb, True)):
        h, l = ax.get_legend_handles_labels()
        ax.legend([h[k] for k in order], [l[k] for k in order], loc='upper left', fontsize=8, handlelength=2.6)
        style_axis(ax, log)
    lo, hi = np.nanmin(med.values), np.nanmax(med.values)
    axa.set_ylim(0, hi * 1.45)
    axb.set_ylim(lo / 1.3, hi * 3.5)
    axa.set_ylabel('Median natural flow (cfs)', fontsize=9)
    axb.set_ylabel('Median natural flow (cfs)', fontsize=9)
    axa.set_title("(a) Irrigation efficiency", loc='left', fontsize=9.5)
    axb.set_title("(b) Return-flow timescale (log scale)", loc='left', fontsize=9.5)

    # (c) annual metrics
    m = annual_metrics(q, runs)
    pct = (m / m.loc['production'] - 1) * 100
    scen = ['ie-high', 'ie-low', 'T-50000', 'T-1000']
    colors = {**IE_RUNS, **{r: c for r, (c, _) in T_RUNS.items()}}
    w = 0.19
    gx = np.arange(len(METRICS))
    for j, run in enumerate(scen):
        xs = gx + (j - 1.5) * w
        vals = pct.loc[run, list(METRICS)].values
        axc.bar(xs, vals, width=w * 0.88, color=colors[run], label=labels[run], zorder=3)
        for xi, v in zip(xs, vals):
            axc.text(xi, v + (0.6 if v >= 0 else -0.6), f"{v:+.1f}".replace('-', '−'),
                     ha='center', va='bottom' if v >= 0 else 'top', fontsize=7, color=NOTE)
    axc.axhline(0, color=PROD, lw=LW, zorder=4, label='Reference')
    axc.set_xticks(gx)
    axc.set_xticklabels([f"{lab}\nReference: {fmt(m.loc['production', k])}"
                         for k, (lab, fmt) in METRICS.items()], fontsize=8)
    axc.tick_params(axis='x', length=0, pad=8)
    axc.set_ylabel('Change from reference (%)', fontsize=9)
    axc.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:+.0f}".replace('-', '−') if v else '0'))
    span = np.nanmax(np.abs(pct.loc[scen, list(METRICS)].values))
    axc.set_ylim(min(pct.loc[scen].min().min() * 1.25, -2), max(pct.loc[scen].max().max() * 1.25, 2) + 0.05 * span)
    axc.tick_params(axis='y', labelsize=8)
    axc.grid(axis='y', color=GRID, lw=0.7)
    axc.set_axisbelow(True)
    h, l = axc.get_legend_handles_labels()
    by = dict(zip(l, h))
    keys = ['Reference', *[labels[r] for r in scen]]
    axc.legend([by[k] for k in keys], keys, loc='lower left', ncol=5, fontsize=9,
               frameon=False, bbox_to_anchor=(0, 1.0), handlelength=1.6, columnspacing=1.6)
    axc.set_title("(c) Annual metrics", loc='left', fontsize=9.5, pad=24)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.96, bottom=0.07)

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    C.VALIDATION_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out = C.FIGURES_DIR / f"sensitivity_oat_{gage}.pdf"
    fig.savefig(out)
    t = m.rename(columns={'volume': 'volume_cfs_days'}).assign(
        volume_m3=m['volume'] * CFS_TO_CMS * 86400)
    t = t.join(pct.add_prefix('pct_'))
    t.index.name = 'run'
    t.to_csv(C.VALIDATION_PLOT_DIR / f"sensitivity_oat_{gage}_metrics.csv", float_format='%.6g')
    print(f"wrote {out}")
    print(pct.round(1).to_string())


if __name__ == '__main__':
    main()

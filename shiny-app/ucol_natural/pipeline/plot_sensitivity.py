"""
Sensitivity of natural flow to the irrigation parameters: annual volume, peak and minimum.

Reads the four corner runs of naturalize.py made with --out-dir pipeline/data/sensitivity/<run>
(Glover timescale a^2*S/T x0.1 / x10, flood/sprinkler irrigation efficiency 0.2/0.6 and
0.6/0.9) and the production run (timescale x1, 0.5/0.8) in timeseries/.

    python pipeline/plot_sensitivity.py
    python pipeline/plot_sensitivity.py --gages 09251000 09380000

For each gage, from Q_NAT2 on complete water years (WY_RANGE; 365 days with a value in every run,
Feb 29 dropped):
  annual volume   mean over water years of the annual total (m3)
  peak            mean of each water year's largest daily flow (m3/s)
  minimum         mean of each water year's smallest daily flow (m3/s)
Each scenario is plotted as % change from production; production's own value is printed on each
row. Color = irrigation efficiency (orange high, purple low), marker = return-flow timescale.

Efficiency here is the consumed fraction of diverted water (the CU factor). Diversions are
measured, so a higher efficiency means more of each diversion was consumed and less returned:
the depletion added back is larger and natural flow is higher.

Default gages: the ten in scripts/v3/usbr_median_hydrographs.py (largest river with USBR natural
flows, one gage per river), in the same order.

Outputs
  <repo>/plots/sensitivity_metrics.pdf
  pipeline/data/plots/sensitivity_metrics.csv   values per gage, scenario and metric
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

SENS_DIR = C.DATA_DIR / "sensitivity"
WY_RANGE = (1982, 2025)
DEFAULT_GAGES = ['09380000', '09315000', '09152500', '09379500', '09251000', '09180000',
                 '09302000', '09306500', '09260000', '09109000']
CFS_TO_CMS = 0.028316847

PROD = '#008a17'                                # reference palette slot 6 (green)
HIGH_IE, LOW_IE = '#f47230', '#6a4ce2'          # slots 2 (orange) and 7 (violet)
# run -> (label, color, marker). Color = irrigation efficiency, marker = timescale.
RUNS = {
    'ts-low_ie-high':  ('High efficiency, short timescale', HIGH_IE, 'o'),
    'ts-high_ie-high': ('High efficiency, long timescale', HIGH_IE, 'D'),
    'ts-low_ie-low':   ('Low efficiency, short timescale', LOW_IE, 'o'),
    'ts-high_ie-low':  ('Low efficiency, long timescale', LOW_IE, 'D'),
}
METRICS = {  # key -> (panel title, unit of the production value, scale for that unit)
    'volume': ('Annual volume', '10⁹ m³', 1e-9),
    'peak':   ('Annual peak flow', 'm³/s', 1.0),
    'min':    ('Annual minimum flow', 'm³/s', 1.0),
}
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
CAP_PCT = 100   # x-axis limit; larger changes (tiny minimum flows) sit at the edge, labelled


def read_q(ts_dir, gage):
    d = pd.read_parquet(Path(ts_dir) / f"{gage}.parquet", columns=['date', 'Q_NAT2_cfs'])
    return d.set_index(pd.to_datetime(d['date']))['Q_NAT2_cfs'] * CFS_TO_CMS


def load_gage(gage):
    """Daily Q_NAT2 (m3/s) of production and every run, complete shared water years only."""
    q = {'production': read_q(C.TIMESERIES_DIR, gage)}
    for run in RUNS:
        q[run] = read_q(SENS_DIR / run / "timeseries", gage)
    q = pd.DataFrame(q)
    q = q[~((q.index.month == 2) & (q.index.day == 29))]
    q['wy'] = q.index.year + (q.index.month >= 10)
    q = q[q['wy'].between(*WY_RANGE)]
    cols = [c for c in q.columns if c != 'wy']
    full = q.groupby('wy')[cols].apply(lambda g: len(g) == 365 and g.notna().all().all())
    return q[q['wy'].isin(full[full].index)]


def metrics(q):
    """Per scenario: mean annual volume (m3), mean annual peak and minimum (m3/s)."""
    g = q.groupby('wy')
    cols = [c for c in q.columns if c != 'wy']
    return pd.DataFrame({
        'volume': (g[cols].sum() * 86400).mean(),
        'peak': g[cols].max().mean(),
        'min': g[cols].min().mean(),
    })  # index = scenario


def short_name(name):
    """'Colorado River At Lees Ferry, AZ' -> 'Colorado R. at Lees Ferry'."""
    n = name.split(',')[0]
    for a, b in ((' River ', ' R. '), (' Near ', ' nr '), (' At ', ' at '), (' Below ', ' below '),
                 (' Reservoir', ' Res.')):
        n = n.replace(a, b)
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gages', nargs='+', default=DEFAULT_GAGES)
    args = p.parse_args()
    for run in RUNS:
        if not (SENS_DIR / run / "timeseries").exists():
            raise SystemExit(f"{SENS_DIR / run} not found; run naturalize.py --out-dir for each run")
    params = {run: json.loads((SENS_DIR / run / "run_params.json").read_text()) for run in RUNS}
    names = pd.read_csv(C.BASIN_INFO_PATH, dtype={'gage': str}).set_index('gage')['name']
    gages = [C.fix_gage_id(g) for g in args.gages]

    rows = []
    for gage in gages:
        q = load_gage(gage)
        m = metrics(q)
        for scen, r in m.iterrows():
            for k in METRICS:
                rows.append({'gage': gage, 'name': names.get(gage, gage), 'scenario': scen,
                             'metric': k, 'value': r[k],
                             'pct_vs_production': 100 * (r[k] / m.loc['production', k] - 1),
                             'n_water_years': q['wy'].nunique(),
                             'first_wy': q['wy'].min(), 'last_wy': q['wy'].max()})
    t = pd.DataFrame(rows)

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9, 'axes.edgecolor': INK2,
                         'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK,
                         'text.color': INK})
    n = len(gages)
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.52 * n + 2.4), sharey=True)
    y = np.arange(n)[::-1]          # first gage at the top
    for ax, (k, (title, unit, scale)) in zip(axes, METRICS.items()):
        d = t[t['metric'] == k].set_index(['gage', 'scenario'])
        for i, gage in enumerate(gages):
            ax.axhspan(y[i] - 0.5, y[i] + 0.5, color='#f6f6f6' if i % 2 else 'none', lw=0, zorder=0)
        ax.axvline(0, color=PROD, lw=2.0, zorder=1)
        for j, (run, (label, color, marker)) in enumerate(RUNS.items()):
            off = (j - 1.5) * 0.17   # small vertical offset so overlapping markers stay visible
            x = np.array([d.loc[(g, run), 'pct_vs_production'] for g in gages])
            xc = np.clip(x, -CAP_PCT, CAP_PCT)
            ax.scatter(xc, y + off, s=34, marker=marker, color=color, edgecolor='white',
                       linewidth=0.8, zorder=3)
            for xi, xci, yi in zip(x, xc, y + off):
                if xi != xci:   # off scale: print the value next to the edge marker
                    lab = f"{xi:+.0f}%".replace('-', '−')
                    ax.text(xci - np.sign(xi) * 0.06 * CAP_PCT, yi, lab, va='center',
                            ha='right' if xi > 0 else 'left', fontsize=7, color=INK2, zorder=4)
        # production value at the right edge of each row
        for i, gage in enumerate(gages):
            v = d.loc[(gage, 'production'), 'value'] * scale
            ax.text(1.03, y[i], f"{v:,.1f}" if v < 100 else f"{v:,.0f}", transform=ax.get_yaxis_transform(),
                    va='center', ha='left', fontsize=8, color=INK2)
        ax.text(1.03, n - 0.35, f"Production\n({unit})", transform=ax.get_yaxis_transform(),
                va='bottom', ha='left', fontsize=7.5, color=INK2)
        ax.set_title(title, loc='left', fontsize=10, fontweight='bold')
        ax.set_xlabel('Change from production (%)')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:+.0f}".replace('-', '−') if v else '0'))
        lim = min(np.nanmax(np.abs(d['pct_vs_production'])), CAP_PCT) * 1.12
        ax.set_xlim(-lim, lim)
        ax.grid(axis='x', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, n - 0.4)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([short_name(names.get(g, g)) for g in gages], fontsize=8.5)

    handles = [plt.Line2D([], [], color=PROD, lw=2.0)]
    labels = ['Production (flood 0.5, sprinkler 0.8; timescale 1×)']
    for run, (label, color, marker) in RUNS.items():
        pp = params[run]
        handles.append(plt.Line2D([], [], ls='none', marker=marker, color=color, markersize=6.5,
                                  markeredgecolor='white'))
        labels.append(f"{label} (flood {pp['flood_eff']:g}, sprinkler {pp['sprinkler_eff']:g}; "
                      f"{pp['timescale_mult']:g}×)")
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.995), handletextpad=0.6, columnspacing=2.0)
    yrs = t.groupby('gage')[['first_wy', 'last_wy']].first()
    fig.text(0.5, 0.01, f"Natural flow (Q_NAT2) on complete water years, WY{yrs['first_wy'].min()}"
             f"–{yrs['last_wy'].max()} (fewer at some gages). Each panel is a mean over water years "
             "of the annual total, the largest daily flow or the smallest daily flow.\n"
             f"Changes beyond ±{CAP_PCT}% are drawn at the axis edge with their value. "
             "Timescale = Glover return-flow timescale a²S/T relative to production "
             "(T = 5,000 ft²/day, S = 0.2).\nEfficiency = consumed fraction of diverted water.",
             ha='center', fontsize=7.5, color=INK2)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.17, right=0.93, bottom=1.2 / h, top=1 - 1.05 / h, wspace=0.38)

    C.VALIDATION_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = C.FIGURES_DIR / "sensitivity_metrics.pdf"
    fig.savefig(out)
    t.to_csv(C.VALIDATION_PLOT_DIR / "sensitivity_metrics.csv", index=False, float_format='%.6g')
    print(f"wrote {out}")
    print(t.pivot_table(index='name', columns=['metric', 'scenario'], values='pct_vs_production')
          .round(1).to_string())


if __name__ == '__main__':
    main()

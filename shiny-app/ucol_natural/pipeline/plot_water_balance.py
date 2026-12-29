"""Diagnostic figures: every term of the water-balance naturalization for chosen gages.

Q_NAT2 (water balance) = Q_obs
                         + each non-irrigation diversion added back (-CU: exports +, imports -)
                         + irrigation diversions added back (full diversion)
                         - Glover-lagged irrigation return flow
                         + storage change of each trigger reservoir (+ = filling)
                         (reservoir evaporation is included in storage change)
                         floored at 0 (routing years replace it; see nat_method)

One page per gage, read from pipeline/data/naturalized_full/<gage>.parquet (no rerun needed):
  1. daily flows over the last --years water years: observed, water balance before the floor,
     final Q_NAT2 (routing / no-estimate days shaded)
  2. daily contribution of each term over the same window
  3. median contribution by day of water year (WY --clim-start to the last full WY)
  4. water-year mean contribution of each term (records starting / stopping show up here)
The script checks that Q_obs + the terms reproduces nat2_water_balance_unclipped_cfs.

    python plot_water_balance.py --gages 09021000 09064000 09220000
-> pipeline/data/plots/water_balance_terms.pdf (or --out)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import naturalize as N

# categorical slots, fixed order (dataviz reference palette, light mode)
SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
OTHER = '#9a9a9a'
OBS, NAT2, WB = '#191919', '#257de0', '#9a9a9a'
TERM_SLOTS = SLOTS[1:]  # blue is kept for Q_NAT2
MAX_TERMS = len(TERM_SLOTS)  # the smallest fold into 'other' past this


def site_names():
    m = pd.read_parquet(C.DIVERSION_MASTER_PARQUET)
    names = dict(zip(m['siteID'], m['siteName']))
    return {k: str(v).split('_', 2)[-1].replace('_', ' ') if str(v).count('_') >= 2 else str(v)
            for k, v in names.items()}


def terms_for(gage, df, dS_all, res_names, names, smoothed=False):
    """Signed contribution of each term to the unclipped water balance (cfs), largest first."""
    t = {}
    for c in [c for c in df.columns if c.startswith('div_') and c.endswith('_CU_cfs')]:
        sid = c[:-len('_CU_cfs')]
        if sid.endswith('_irrigation'):
            continue  # in the irrigation terms below
        use = sid.split('_')[-1]
        t[f"{sid[4:8]} {names.get(sid, '')} ({use})"] = -df[c].fillna(0)
    if 'irrigation_diversion_cfs' in df.columns:
        t['irrigation diversions added back'] = -df['irrigation_diversion_cfs'].fillna(0)
        t['lagged irrigation return flow'] = df['lagged_rf_cfs'].fillna(0)
    for r in res_names:
        s = dS_all[r].loc[df.index[0]:].fillna(0)  # past the last diversion day, as in the pipeline
        t[f'storage change: {r}'] = s.reindex(df.index).fillna(0)
    if 'storage_change_raw_cfs' in df.columns:
        # naturalize.py: volume-conserving block mean where natural flow <= 0 (NEG_SMOOTH_DAYS)
        t['storage smoothing where natural flow <= 0'] = (df['storage_change_cfs']
                                                         - df['storage_change_raw_cfs']).fillna(0)
    if 'evap_cfs' in df.columns:
        t['reservoir evaporation'] = -df['evap_cfs'].fillna(0)
    t = pd.DataFrame(t, index=df.index)
    if t.empty:
        return t
    order = t.abs().mean().sort_values(ascending=False).index
    t = t[order]
    if t.shape[1] > MAX_TERMS:  # fold the smallest into one series
        keep, rest = list(order[:MAX_TERMS - 1]), list(order[MAX_TERMS - 1:])
        t = pd.concat([t[keep], t[rest].sum(axis=1).rename(f'{len(rest)} other terms')], axis=1)
    return t


def page(pdf, gage, res_row, dS_all, names, n_years, clim_start, png_dir=None):
    df = pd.read_parquet(C.NATURALIZED_FULL_DIR / f"{gage}.parquet")
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date')
    res_names = [r for r in str(res_row.get('reservoirs', '') or '').split(';')
                 if r and r != 'nan']
    smoothed = str(res_row.get('transfer_smoothing', False)) == 'True'
    t = terms_for(gage, df, dS_all, res_names, names, smoothed)

    # the terms must add up to the pipeline's water balance
    recon = df['Q_cfs'] + (t.sum(axis=1) if not t.empty else 0)
    err = (recon - df['nat2_water_balance_unclipped_cfs']).abs()
    max_err = err[df['nat2_water_balance_unclipped_cfs'].notna()].max()
    if max_err > 0.01:
        print(f"  {gage}: WARNING terms differ from nat2_water_balance_unclipped_cfs by up to {max_err:.2f} cfs")

    colors = {c: (OTHER if 'other terms' in c else TERM_SLOTS[i]) for i, c in enumerate(t.columns)}
    wyi = df.index.year + (df.index.month >= 10)
    last_wy = int(wyi[df['Q_cfs'].notna()].max())
    if (df.index[-1].month, df.index[-1].day) != (9, 30):
        last_wy -= 1  # last full water year
    win = slice(pd.Timestamp(last_wy - n_years, 10, 1), pd.Timestamp(last_wy, 9, 30))

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.1, 1.1], hspace=0.38, wspace=0.18)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[2, 1])
    for ax in (ax1, ax2, ax3, ax4):
        ax.grid(color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)

    # 1. daily flows
    w = df.loc[win]
    for meth, col in (('routing', '#dbe9fb'), ('none', '#eeeeee')):
        on = (w['nat_method'] == meth).astype(int)
        if on.any():
            ax1.fill_between(w.index, 0, 1, where=on.astype(bool), color=col, lw=0,
                             transform=ax1.get_xaxis_transform(), step='mid')
    ax1.plot(w.index, w['nat2_water_balance_unclipped_cfs'], color=WB, lw=1.2, ls='--',
             label='water balance before floor at 0')
    ax1.plot(w.index, w['Q_cfs'], color=OBS, lw=1.2, label='observed (gap-filled)')
    ax1.plot(w.index, w['Q_NAT2_cfs'], color=NAT2, lw=2, label='Q_NAT2 (final)')
    ax1.axhline(0, color='#666666', lw=0.8)
    h, l = ax1.get_legend_handles_labels()
    h += [Patch(color='#dbe9fb', label='routing days'), Patch(color='#eeeeee', label='no estimate')]
    ax1.legend(handles=h, fontsize=8, ncol=5, loc='upper left', frameon=False)
    ax1.set_ylabel('cfs')
    ax1.set_title(f'Daily flows, WY{last_wy - n_years + 1}-{last_wy}', loc='left', fontsize=10)

    # 2. daily terms
    for c in t.columns:
        ax2.plot(t.loc[win].index, t.loc[win, c], color=colors[c], lw=1.4, label=c)
    ax2.axhline(0, color='#666666', lw=0.8)
    ax2.set_ylabel('cfs added to natural flow')
    ax2.set_title('Daily contribution of each term (+ adds to natural flow, - removes)', loc='left', fontsize=10)
    ax2.legend(fontsize=7.5, ncol=2, loc='upper left', frameon=False)

    # 3. median by day of water year
    sel = (wyi >= clim_start) & (wyi <= last_wy)
    dowy = (df.index - pd.to_datetime((wyi - 1).astype(str) + '-10-01')).days
    clim = pd.concat([df[['Q_cfs', 'Q_NAT2_cfs']], t], axis=1)[sel].groupby(dowy[sel]).median()
    clim = clim[clim.index < 365]
    for c in t.columns:
        ax3.plot(clim.index, clim[c], color=colors[c], lw=1.4)
    ax3.plot(clim.index, clim['Q_cfs'], color=OBS, lw=1.2)
    ax3.plot(clim.index, clim['Q_NAT2_cfs'], color=NAT2, lw=2)
    ax3.axhline(0, color='#666666', lw=0.8)
    starts = [0, 31, 61, 92, 123, 151, 182, 212, 243, 273, 304, 335]
    ax3.set_xticks(starts)
    ax3.set_xticklabels(list('ONDJFMAMJJAS'))
    ax3.set_xlim(0, 364)
    ax3.set_ylabel('cfs')
    ax3.set_title(f'Median by day of water year, WY{clim_start}-{last_wy} (colors as above; '
                  'black observed, blue Q_NAT2)', loc='left', fontsize=10)

    # 4. water-year means
    ann = pd.concat([df[['Q_cfs', 'Q_NAT2_cfs']], t], axis=1).groupby(wyi).mean()
    ann = ann[(ann.index > 1980) & (ann.index <= last_wy)]
    for c in t.columns:
        ax4.plot(ann.index, ann[c], color=colors[c], lw=1.4, marker='o', ms=3)
    ax4.plot(ann.index, ann['Q_cfs'], color=OBS, lw=1.2)
    ax4.plot(ann.index, ann['Q_NAT2_cfs'], color=NAT2, lw=2)
    ax4.axhline(0, color='#666666', lw=0.8)
    ax4.set_ylabel('cfs')
    ax4.set_title('Water-year mean (Q_NAT2 mean skips days with no estimate)', loc='left', fontsize=10)

    meth = res_row.get('method', '')
    fig.suptitle(f"{gage}  {df['name'].iloc[0]}   |   app method: {meth}   |   trigger reservoirs: "
                 f"{', '.join(res_names) or 'none'}   |   storage daily, {N.NEG_SMOOTH_DAYS}-day block mean where natural flow <= 0"
                 f"   |   irrigation CU factor "
                 f"{res_row.get('irr_cu_factor', np.nan):.2f}, Glover a {res_row.get('glover_a_ft', np.nan):,.0f} ft",
                 x=0.06, ha='left', fontsize=11, y=0.95)
    pdf.savefig(fig, bbox_inches='tight')
    if png_dir:
        fig.savefig(Path(png_dir) / f'water_balance_{gage}.png', dpi=80, bbox_inches='tight')
    plt.close(fig)
    print(f"  {gage}: {t.shape[1]} terms, terms reproduce water balance to {max_err:.3g} cfs")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gages', nargs='+', required=True)
    p.add_argument('--years', type=int, default=4, help='water years in the daily panels')
    p.add_argument('--clim-start', type=int, default=2001, help='first water year of the climatology')
    p.add_argument('--data-dir', help='a naturalize.py --out-dir run to plot instead of production')
    p.add_argument('--png-dir', help='also write one PNG per gage here')
    p.add_argument('--out', default=str(C.VALIDATION_PLOT_DIR / 'water_balance_terms.pdf'))
    a = p.parse_args()
    if a.data_dir:
        d = Path(a.data_dir)
        C.NATURALIZED_FULL_DIR, C.NAT_RESULTS_PATH = d / 'naturalized_full', d / 'nat_results.csv'
        C.BASIN_INFO_PATH = d / 'timeseries' / 'basin_info.csv'

    res = pd.read_csv(C.NAT_RESULTS_PATH, dtype={'gage': str}, low_memory=False).set_index('gage')
    info = pd.read_csv(C.BASIN_INFO_PATH, dtype={'gage': str}).set_index('gage')
    _, dS_all, _, _ = N.load_storage()   # evaporation included
    names = site_names()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        for g in [C.fix_gage_id(g) for g in a.gages]:
            row = res.loc[g].to_dict()
            row['method'] = info.loc[g, 'method'] if g in info.index else ''
            page(pdf, g, row, dS_all, names, a.years, a.clim_start, a.png_dir)
    print(f"wrote {out}")


if __name__ == '__main__':
    main()

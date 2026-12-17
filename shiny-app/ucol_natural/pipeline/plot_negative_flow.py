"""When and where is estimated natural flow (Q_NAT2_cfs) negative, and why?

Reads pipeline/data/naturalized_full/<gage>.parquet (WY1981 on, days with Q_NAT2) and
attributes each negative day to its most negative water-balance term:
  return flow   lagged_rf_cfs (Glover-lagged + same-day irrigation return flow, subtracted)
  storage       storage_change_cfs < 0 (trigger reservoirs drawing down)
  imports       -transbasin_cfs (water delivered into the basin, subtracted)
  other         what is left of the balance (mostly DRI evap and transfer edits) when < 0
Days built by routing (nat_method == 'routing') are labelled 'routed': they inherit
negative inflows from upstream basins.

Outputs: <repo>/plots/negative_natural_flow.pdf (+ .png),
pipeline/data/plots/negative_natural_flow_by_gage.csv and ..._days.parquet.
  python plot_negative_flow.py [--data-dir DIR]
"""
import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

CAUSES = ['return flow', 'storage', 'imports', 'other', 'routed']
COLORS = {'return flow': '#257de0', 'storage': '#f47230', 'imports': '#00b894',
          'other': '#8c8c8c', 'routed': '#f2a600'}
LABELS = {'return flow': 'Irrigation return flow', 'storage': 'Reservoir storage drawdown',
          'imports': 'Imported water', 'other': 'Other (evaporation, etc.)',
          'routed': 'Routed (negative upstream inflow)'}
START = pd.Timestamp('1980-10-01')


def gage_days(path):
    d = pd.read_parquet(path)
    d['date'] = pd.to_datetime(d['date'])
    d = d[(d['date'] >= START) & d['Q_NAT2_cfs'].notna()]
    z = lambda c: d[c].fillna(0) if c in d.columns else pd.Series(0.0, index=d.index)
    q, cu, irr = z('Q_cfs'), z('Q_CU_cfs'), z('irrigation_cfs')
    terms = pd.DataFrame({
        'return flow': z('lagged_rf_cfs'),
        'storage': z('storage_change_cfs'),
        'imports': -z('transbasin_cfs'),
    })
    # Q_CU_cfs holds imports with a + sign, so q - (cu - irr) already subtracts them
    known = q - (cu - irr) - z('irrigation_diversion_cfs') + terms['return flow'] + terms['storage']
    terms['other'] = d['nat2_water_balance_cfs'] - known
    neg = terms.clip(upper=0)
    out = pd.DataFrame({'date': d['date'], 'q_nat2': d['Q_NAT2_cfs'],
                        'method': d['nat_method']})
    out = pd.concat([out, neg.add_prefix('neg_')], axis=1)
    out['cause'] = neg.idxmin(axis=1).where(neg.min(axis=1) < 0, 'other')
    out.loc[out['method'] == 'routing', 'cause'] = 'routed'
    out['gage'] = C.fix_gage_id(path.stem)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=C.DATA_DIR)
    a = ap.parse_args()
    files = sorted((a.data_dir / 'naturalized_full').glob('*.parquet'))
    rows, negs = [], []
    for f in files:
        g = gage_days(f)
        if g.empty:
            continue
        n = g[g['q_nat2'] < 0]
        cnt = n['cause'].value_counts()
        vol = {c: -n[f'neg_{c}'].sum() for c in ['return flow', 'storage', 'imports', 'other']}
        rows.append({'gage': g['gage'].iat[0], 'days': len(g), 'neg_days': len(n),
                     'pct_neg': 100 * len(n) / len(g),
                     'neg_volume_af_per_yr': -n['q_nat2'].sum() * 1.9835 / (len(g) / 365.25),
                     **{f'days_{c}': int(cnt.get(c, 0)) for c in CAUSES},
                     'dominant': (cnt.idxmax() if len(n) else 'none')})
        negs.append(n)
    s = pd.DataFrame(rows)
    nd = pd.concat(negs, ignore_index=True)
    out_dir = a.data_dir / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    s.to_csv(out_dir / 'negative_natural_flow_by_gage.csv', index=False)
    nd.to_parquet(out_dir / 'negative_natural_flow_days.parquet', index=False)

    gages = gpd.read_parquet(C.GAGES_PATH).to_crs(5070).reset_index()
    idcol = next(c for c in ['gage', 'site_no', 'STAID', 'gage_id'] if c in gages.columns)
    gages['gage'] = gages[idcol].map(C.fix_gage_id)
    gs = gages[['gage', 'geometry']].merge(s, on='gage')
    ucol = gpd.read_parquet(C.UCOL_PATH).to_crs(5070)

    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9c9c9c', 'xtick.color': '#555', 'ytick.color': '#555'})
    fig = plt.figure(figsize=(11, 7.6))
    gsp = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], hspace=0.38, wspace=0.32)

    # (a) map
    ax = fig.add_subplot(gsp[:, 0])
    ucol.boundary.plot(ax=ax, color='#9c9c9c', lw=0.6)
    zero = gs[gs['neg_days'] == 0]
    ax.scatter(zero.geometry.x, zero.geometry.y, s=6, c='white', edgecolor='#9c9c9c', lw=0.5,
               zorder=2)
    pos = gs[gs['neg_days'] > 0].sort_values('pct_neg', ascending=False)
    size = lambda p: 10 + 9 * np.sqrt(p)
    ax.scatter(pos.geometry.x, pos.geometry.y, s=size(pos['pct_neg']),
               c=pos['dominant'].map(COLORS), edgecolor='white', lw=0.6, zorder=3)
    ax.set_aspect('equal'); ax.set_axis_off()
    ax.set_title('a. Gages with negative natural flow\n(color = dominant cause, size = % of days)',
                 loc='left', fontsize=9)
    h = [plt.Line2D([], [], ls='', marker='o', ms=7, mfc=COLORS[c], mec='white',
                    label=f'{LABELS[c]} ({(pos["dominant"] == c).sum()})')
         for c in CAUSES if (pos['dominant'] == c).any()]
    h.append(plt.Line2D([], [], ls='', marker='o', ms=3, mfc='white', mec='#9c9c9c',
                        label=f'No negative days ({len(zero)})'))
    for p in [1, 10, 50]:
        h.append(plt.Line2D([], [], ls='', marker='o', ms=np.sqrt(size(p)), mfc='#cccccc',
                            mec='white', label=f'{p}% of days'))
    ax.legend(handles=h, loc='upper left', bbox_to_anchor=(0, -0.0), frameon=False, ncol=1,
              fontsize=7)

    # (b) month
    ax = fig.add_subplot(gsp[0, 1:])
    nd['month'] = nd['date'].dt.month
    m = nd.groupby(['month', 'cause']).size().unstack(fill_value=0).reindex(
        index=[10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9], columns=CAUSES, fill_value=0)
    allm = pd.concat([pd.read_parquet(f, columns=['date', 'Q_NAT2_cfs']) for f in files])
    allm['date'] = pd.to_datetime(allm['date'])
    allm = allm[(allm['date'] >= START) & allm['Q_NAT2_cfs'].notna()]
    gd = allm.groupby(allm['date'].dt.month).size().reindex(m.index)
    pm = 100 * m.div(gd, axis=0)
    bottom = np.zeros(len(pm))
    x = np.arange(len(pm))
    for c in [c for c in CAUSES if pm[c].sum() > 0]:
        ax.bar(x, pm[c], bottom=bottom, color=COLORS[c], width=0.75, edgecolor='white', lw=1,
               label=LABELS[c])
        bottom += pm[c].values
    ax.set_xticks(x, ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul',
                      'Aug', 'Sep'])
    ax.set_ylabel('% of gage-days negative')
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.set_title('b. Negative days by month (all gages, WY1981 on), by cause', loc='left',
                 fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=2)
    ax.set_ylim(0, bottom.max() * 1.35)

    # (c) frequency histogram
    ax = fig.add_subplot(gsp[1, 1])
    bins = [-0.001, 0, 1, 2, 5, 10, 20, 100]
    lab = ['0', '0-1', '1-2', '2-5', '5-10', '10-20', '>20']
    cut = pd.cut(s['pct_neg'], bins, labels=lab)
    hc = pd.crosstab(cut, s['dominant']).reindex(index=lab, fill_value=0)
    bottom = np.zeros(len(hc))
    for c in ['none'] + CAUSES:
        if c not in hc:
            continue
        ax.bar(range(len(hc)), hc[c], bottom=bottom, width=0.75, edgecolor='white', lw=1,
               color=COLORS.get(c, '#e0e0e0'))
        bottom += hc[c].values
    for i, v in enumerate(bottom):
        ax.text(i, v + 1, f'{int(v)}', ha='center', va='bottom', fontsize=7, color='#333')
    ax.set_xticks(range(len(hc)), lab, fontsize=7)
    ax.set_xlabel('% of days with negative natural flow')
    ax.set_ylabel('Number of gages')
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f'c. Frequency per gage ({(s["neg_days"] > 0).sum()} of {len(s)} gages)',
                 loc='left', fontsize=9)
    ax.set_ylim(0, bottom.max() * 1.15)

    # (d) water year
    ax = fig.add_subplot(gsp[1, 2])
    wyf = lambda t: t.dt.year + (t.dt.month >= 10)
    nd['wy'] = wyf(nd['date'])
    last_wy = wyf(allm['date']).max() - (allm['date'].max().month != 9)
    w = nd.groupby(['wy', 'cause']).size().unstack(fill_value=0).reindex(columns=CAUSES,
                                                                       fill_value=0)
    gy = allm.groupby(wyf(allm['date'])).size()
    w = 100 * w.div(gy, axis=0).loc[:last_wy]
    ax.stackplot(w.index, *[w[c] for c in CAUSES], colors=[COLORS[c] for c in CAUSES],
                 edgecolor='white', lw=0.4)
    ax.set_xlabel('Water year'); ax.set_ylabel('% of gage-days negative')
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.set_title('d. Negative days by water year', loc='left', fontsize=9)
    ax.set_xlim(w.index.min(), w.index.max())

    fig.suptitle(f'Negative estimated natural flow: {len(nd):,} gage-days at '
                 f'{(s["neg_days"] > 0).sum()} gages', x=0.02, ha='left', fontsize=11)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(C.FIGURES_DIR / f'negative_natural_flow.{ext}', dpi=200, bbox_inches='tight')
    print(f'{len(nd)} negative days at {(s["neg_days"] > 0).sum()} of {len(s)} gages')
    print(nd['cause'].value_counts().to_string())
    print(pm.round(2).to_string())
    print(s['dominant'].value_counts().to_string())
    print(s.sort_values('neg_days', ascending=False).head(15).to_string())
    print(w.sum(axis=1).round(2).to_string())
    p = s.loc[s['neg_days'] > 0, 'pct_neg']
    print('pct_neg among gages with negatives: median %.2f, >1%%: %d, >5%%: %d, >10%%: %d'
          % (p.median(), (p > 1).sum(), (p > 5).sum(), (p > 10).sum()))
    print('share of negative days by season:',
          (nd['month'].map(lambda m: 'Jul-Sep' if m in (7, 8, 9) else 'Oct-Dec' if m >= 10
                           else 'Jan-Apr' if m <= 4 else 'May-Jun').value_counts(normalize=True)
           * 100).round(1).to_dict())


if __name__ == '__main__':
    main()

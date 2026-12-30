"""Find influenced / uninfluenced basin pairs, then compare hydrograph shape by basin size and by kind of regulation.

    python scripts/v3/paired_catchments_bins.py [--max-dist-km 100 --max-dz 300 --max-dlog-area 0.5 --out-dir ...]

Influence = the water balance's corrections as a share of the whole balance, over the years a pair shares:
    share = C / (Q_observed + C),   C = irrigation + transfers + reservoir + other, each a mean of daily absolute values
    irrigation  |diversion - lagged return flow| (the net daily correction; --gross counts the two separately)
    transfers   interbasin + intrabasin exports, transbasin imports
    reservoir   |storage change|, evaporation included
    other       municipal + industrial + hydropower
Reference: share < 5%. Influenced: share > 30%. Major regulation = the largest of the four.
A share of 0 only means nothing is recorded, so a reference is also dropped when > 0.5% of its basin is mapped as
irrigated (GMIA-NEXT) or it is in REF_EXCLUDE.

Matching: each influenced basin gets the reference nearest in log10 area, mean basin elevation (HydroATLAS) and basin
centroid (from latitude and longitude), each difference divided by its limit; a pair beyond any limit is not made.
References can be reused. Nested basins are never paired (a gage upstream can be routed into the natural flow it would
be testing). Needs >= 10 water years complete at both gages. Hydrograph shape is never used to choose a pair.

Comparison: each day as % of its water year's flow -> median over years per pair -> median over the pairs of a bin.
Second row of each figure: monthly deviation from the reference, 100 x (influenced - reference) / reference, where each
month is its median share of the year's flow; bars are the median over the pairs, whiskers the middle half of pairs.
KGE box plots (paired_kge_boxes*): r, bias (ratio of means) and variability (ratio of coefficients of variation, KGE 2012)
of each pair's median hydrographs in mm/day, against the reference; 1 is perfect. In mm/day because shares of annual flow
have no bias. Values off the top of an axis are printed there. Bias therefore includes real differences in water yield between the two basins.
Ceiling: the same matching between references (each with its nearest other reference), i.e. how alike two natural
basins are; an estimate can't be expected to beat it.
Writes plots/paired_bins_area, plots/paired_bins_regulation (.png, .pdf), paired_bins_pairs.csv, paired_bins_summary.csv,
paired_bins_gages.csv, paired_bins_monthly.csv,
plots/paired_bins_all_pairs.pdf (one page per pair),
plots/paired_kge_boxes, plots/paired_kge_boxes_regulation (.png, .pdf)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from paired_catchments import CFS_KM2_TO_MMD, MONTH_START, MONTHS, NAT, OBS, REF, REPO, SEASONS, STYLE, nse, pct_of_year

APP = REPO / "shiny-app" / "ucol_natural"
REF_MAX, INF_MIN = 0.05, 0.30
MIN_YEARS = 10             # per gage, and shared by the pair
MAX_IRRIGATED_PCT = 0.5
NESTED_FRAC = 0.05          # overlap / smaller basin above which two basins count as nested
REF_EXCLUDE = {             # influenced, but the diversions have no records
    "09032000": "Moffat Tunnel feeder (236 mm/yr vs ~340 at Elk and Cabin creeks)",
    "09033100": "below 09032000",
    "09026500": "Moffat Tunnel feeder (239 mm/yr vs ~340 at Elk and Cabin creeks)",
}
AREA_EDGES = [1.5, 2.5, 3.0, 3.5]     # log10 km2
TERMS = ["irrigation", "transfers", "reservoir", "other"]
COLS = {"transfers": ["interbasin_cfs", "intrabasin_cfs", "transbasin_cfs"], "reservoir": ["storage_change_cfs"],
        "other": ["municipal_cfs", "industrial_cfs", "hydropower_cfs"]}
IRR = ["irrigation_diversion_cfs", "lagged_rf_cfs"]


def load_gage(path, gross=False):
    """Complete water years of one gage: {'wy', 'obs', 'nat' (years x 365), 'terms' (years x 4 means)}."""
    want = ["date", "Q_unfilled_cfs", "Q_NAT2_cfs", *IRR, *sum(COLS.values(), [])]
    d = pd.read_parquet(path, columns=[c for c in want if c in pq.read_schema(path).names])
    d = d.set_index(pd.to_datetime(d["date"])) if "date" in d else d
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    wy = d.index.year + (d.index.month >= 10)
    ok = d[["Q_unfilled_cfs", "Q_NAT2_cfs"]].notna().all(axis=1).groupby(wy).agg(["sum", "size"])
    wys = ok.index[(ok["sum"] == 365) & (ok["size"] == 365)]
    d = d[wy.isin(wys)]

    def get(c):
        return d[c].fillna(0) if c in d else pd.Series(0.0, d.index)

    div, back = -get(IRR[0]), -get(IRR[1])
    t = pd.DataFrame({"irrigation": div.abs() + back.abs() if gross else (div - back).abs()}, index=d.index)
    for k, cols in COLS.items():
        t[k] = sum(get(c).abs() for c in cols)
    shape = (len(wys), 365)
    return {"wy": np.asarray(wys), "obs": d["Q_unfilled_cfs"].to_numpy().reshape(shape),
            "nat": d["Q_NAT2_cfs"].to_numpy().reshape(shape), "terms": t[TERMS].to_numpy().reshape(*shape, 4).mean(1)}


def share(g, rows):
    c = g["terms"][rows].mean(0)
    return c.sum() / (g["obs"][rows].mean() + c.sum()), c


def basin_table():
    info = pd.read_csv(APP / "timeseries/basin_info.csv", dtype={"gage": str}).set_index("gage")
    att = pd.read_csv(APP / "attributes/all_UCOL_attributes.csv", dtype={"gage": str})
    att["gage"] = att["gage"].str.split(".").str[0].str.zfill(8)
    t = info[["name", "area_km2", "irrigated_km2"]].join(att.drop_duplicates("gage").set_index("gage")["ele_mt_sav"])
    basins = gpd.read_parquet(APP / "spatial_data/all_UCOL_basins.parquet").geometry.loc[t.index]
    c = basins.centroid                         # EPSG:5070, so distances are in metres
    t["x_km"], t["y_km"] = c.x / 1000, c.y / 1000
    ll = c.to_crs(4326)
    t["lon"], t["lat"] = ll.x, ll.y
    t["log_area"] = np.log10(t["area_km2"])
    return t, basins.simplify(100).buffer(0)


def nested(basins, a, b):
    ga, gb = basins[a], basins[b]
    return ga.intersects(gb) and ga.intersection(gb).area > NESTED_FRAC * min(ga.area, gb.area)


def kge_parts(sim, ref):
    r, bias = np.corrcoef(sim, ref)[0, 1], sim.mean() / ref.mean()
    var = (sim.std() / sim.mean()) / (ref.std() / ref.mean())
    return {"kge_r": r, "kge_bias": bias, "kge_var": var,
            "kge": 1 - np.sqrt((r - 1) ** 2 + (bias - 1) ** 2 + (var - 1) ** 2)}


def find_pairs(targets, refs, g, t, basins, lim, want_influenced):
    """Nearest usable reference for each target."""
    out, lost = [], []
    r = t.loc[refs]
    for i in targets:
        b = t.loc[i]
        d = pd.DataFrame({"dlog_area": r["log_area"] - b["log_area"], "dz_m": r["ele_mt_sav"] - b["ele_mt_sav"],
                          "dist_km": np.hypot(r["x_km"] - b["x_km"], r["y_km"] - b["y_km"])}).drop(i, errors="ignore")
        z = d.abs() / [lim.max_dlog_area, lim.max_dz, lim.max_dist_km]
        cand = np.sqrt((z ** 2).sum(axis=1))[(z <= 1).all(axis=1)].sort_values()
        why = "no reference within the limits"
        for j, dist in cand.items():
            wys, ii, jj = np.intersect1d(g[i]["wy"], g[j]["wy"], return_indices=True)
            pos = g[i]["nat"][ii].sum(1) > 0            # % of annual flow is undefined otherwise
            n_bad = int((~pos).sum())
            wys, ii, jj = wys[pos], ii[pos], jj[pos]
            if len(wys) < MIN_YEARS or nested(basins, i, j):
                why = f"only nested references or < {MIN_YEARS} shared years"
                continue
            si, ci = share(g[i], ii)
            sj, _ = share(g[j], jj)
            if sj >= REF_MAX or (si <= INF_MIN if want_influenced else si >= REF_MAX):
                why = "influence outside the thresholds in the shared years"
                continue
            q = {REF: g[j]["obs"][jj], OBS: g[i]["obs"][ii], NAT: g[i]["nat"][ii]}
            med = {s: np.median(pct_of_year(v), axis=0) for s, v in q.items()}
            med["month"] = {s: np.median(np.add.reduceat(pct_of_year(v), MONTH_START, axis=1), axis=0) for s, v in q.items()}
            med["band"] = np.percentile(pct_of_year(q[REF]), [25, 75], axis=0)
            row = {"gage": i, "name": b["name"], "ref": j, "ref_name": t.loc[j, "name"], "n_years": len(wys),
                   "first_wy": wys[0], "last_wy": wys[-1], "years_nat_total_below_0": n_bad, "area_km2": b["area_km2"],
                   "log_area": b["log_area"], **d.loc[j].to_dict(), "distance": dist, "influence": si,
                   "ref_influence": sj, "regulation": TERMS[int(ci.argmax())],
                   **{f"part_{k}": v / ci.sum() if ci.sum() else 0 for k, v in zip(TERMS, ci)},
                   "nse_obs": nse(med[OBS], med[REF]), "nse_nat": nse(med[NAT], med[REF])}
            ref_mm = np.median(q[REF], axis=0) / t.loc[j, "area_km2"] * CFS_KM2_TO_MMD
            for tag, s in (("obs", OBS), ("nat", NAT)):
                k = kge_parts(np.median(q[s], axis=0) / b["area_km2"] * CFS_KM2_TO_MMD, ref_mm)
                row |= {f"{c}_{tag}": v for c, v in k.items()}
            out.append((row, med))
            break
        else:
            lost.append((i, why))
    table = pd.DataFrame([x[0] for x in out])
    return table, [x[1] for x in out], pd.DataFrame(lost, columns=["gage", "why"])


def summarize(sel, meds, ceiling):
    r = {"n_pairs": len(sel), "n_references": sel["ref"].nunique(), "nse_obs": sel["nse_obs"].median(),
         "nse_nat": sel["nse_nat"].median(), "nat_closer": int((sel["nse_nat"] > sel["nse_obs"]).sum()),
         "ceiling_nse": ceiling["nse_obs"].median(), "ceiling_n": len(ceiling)}
    bins = {s: np.median([m[s] for m in meds], axis=0) for s in (REF, OBS, NAT)}
    r |= {"bin_nse_obs": nse(bins[OBS], bins[REF]), "bin_nse_nat": nse(bins[NAT], bins[REF])}
    for s in (REF, OBS, NAT):
        r |= {f"{s}_{k}": np.median([100 * m[s][a:b].sum() / m[s].sum() for m in meds]) for k, (a, b) in SEASONS.items()}
    return r, bins


def monthly_deviation(meds, s):
    """pairs x 12: % difference of each month's share of the year's flow from the reference's."""
    return np.array([100 * (m["month"][s] / m["month"][REF] - 1) for m in meds])


def figure(groups, pairs, meds, ceilings, out, by):
    groups = [(k, m) for k, m in groups if m.any()]
    n = len(groups)
    fig, axes = plt.subplots(2, n, figsize=(4.7 * n, 7.6), sharey="row", squeeze=False)
    rows, months, x = [], [], np.arange(365)
    for (ax, dev), (label, mask) in zip(axes.T, groups):
        idx = np.flatnonzero(mask)
        sel, m = pairs.iloc[idx], [meds[k] for k in idx]
        r, bins = summarize(sel, m, ceilings[label])
        rows.append({"by": by, "bin": label, **r})
        lo, hi = np.percentile([v[REF] for v in m], [25, 75], axis=0)
        ax.fill_between(x, lo, hi, color="black", alpha=0.10, lw=0, label="Reference, middle half of pairs")
        for s, name in ((REF, "Reference: observed"), (OBS, "Influenced: observed"), (NAT, "Influenced: natural (estimated)")):
            ax.plot(x, bins[s], color=STYLE[s][0], lw=STYLE[s][1], label=name)
        ax.set_title(label, loc="left", fontsize=11)
        ax.text(0.02, 0.97, f"{r['n_pairs']} pairs, {r['n_references']} references\nMedian pair NSE\n"
                f"  observed: {r['nse_obs']:.2f}\n  natural: {r['nse_nat']:.2f}\n"
                f"Natural closer: {r['nat_closer']} of {r['n_pairs']}",
                transform=ax.transAxes, va="top", fontsize=8.5, color="#333333")
        ax.set(xlim=(0, 364), xticks=MONTH_START)
        ax.set_xticklabels(MONTHS, ha="left", fontsize=8)

        for s, shift in ((OBS, -0.2), (NAT, 0.2)):
            q25, q50, q75 = np.percentile(monthly_deviation(m, s), [25, 50, 75], axis=0)
            at = np.arange(12) + shift
            dev.bar(at, q50, width=0.36, color=STYLE[s][0], zorder=2)
            dev.vlines(at, q25, q75, color="#333333", lw=0.9, zorder=3)
            months += [{"by": by, "bin": label, "series": s, "month": k, "deviation_pct": b, "p25": a, "p75": c}
                       for k, a, b, c in zip(MONTHS, q25, q50, q75)]
        dev.axhline(0, color="black", lw=1, zorder=4)
        dev.set(xlim=(-0.6, 11.6), xticks=range(12))
        dev.set_xticklabels(MONTHS, fontsize=8)
        for v in (ax, dev):
            v.grid(color="#e8e8e8", lw=0.7, axis="both" if v is ax else "y")
            v.set_axisbelow(True)
            v.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Share of the year's flow (% per day)")
    axes[1, 0].set_ylabel("Deviation from reference (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    h, l = h[1:] + h[:1], l[1:] + l[:1]
    h.append(Line2D([], [], color="#333333", lw=0.9, marker="|", ls="none", markersize=11))
    l.append("Deviation, middle half of pairs")
    fig.tight_layout(h_pad=2)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=5, frameon=False, fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rows, months


def paired_boxes(ax, data, labels, top=None, fmt=None):
    """Side-by-side observed / natural boxes per label, with every pair as a point. data = {series: pairs x labels}.
    Points above `top` are drawn as triangles at the top edge with their values. No `top`: boxes only, no points."""
    for s, shift in ((OBS, -0.2), (NAT, 0.2)):
        d, at = np.asarray(data[s]), np.arange(len(labels)) + shift
        c = STYLE[s][0]
        ax.boxplot(d, positions=at, widths=0.34, showfliers=False, patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=matplotlib.colors.to_rgba(c, 0.35), edgecolor=c), whiskerprops=dict(color=c),
                   capprops=dict(color=c), medianprops=dict(color="black", lw=1.6), zorder=2)
        if top is None:
            continue
        jit = np.random.default_rng(0).uniform(-0.09, 0.09, d.shape)
        ax.scatter((at + jit).ravel(), np.where(d > top, np.nan, d).ravel(), s=7, color=c, alpha=0.75, lw=0, zorder=3)
        for k in range(len(labels)):
            high = np.sort(d[:, k][d[:, k] > top])[::-1]
            if len(high):
                ax.plot(at[k], top, marker="^", color=c, ms=5, clip_on=False, zorder=4)
                ax.annotate("\n".join(fmt.format(v) for v in high), (at[k], top), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7, color="#333333", annotation_clip=False)
    ax.set(xlim=(-0.6, len(labels) - 0.4), xticks=range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(color="#e8e8e8", lw=0.7, axis="y")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def overview_figure(meds, pairs, out):
    """All pairs: median hydrograph, KGE components, monthly deviation. Whiskers reach 1.5 x IQR; outliers are not drawn."""
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1])
    hyd, kge, dev = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    x = np.arange(365)
    for s in (REF, OBS, NAT):
        hyd.plot(x, np.median([m[s] for m in meds], axis=0), color=STYLE[s][0], lw=STYLE[s][1])
    hyd.set(xlim=(0, 364), xticks=MONTH_START, ylabel="Share of the year's flow (%)")
    hyd.set_ylim(bottom=0)
    hyd.set_xticklabels(MONTHS, ha="left", fontsize=9)
    hyd.grid(color="#e8e8e8", lw=0.7)
    hyd.set_axisbelow(True)
    hyd.spines[["top", "right"]].set_visible(False)
    hyd.set_title("(a) Median hydrograph", loc="left", fontsize=11)
    paired_boxes(kge, {s: pairs[[f"kge_r_{tag}", f"kge_bias_{tag}", f"kge_var_{tag}", f"kge_{tag}"]] for s, tag in ((OBS, "obs"), (NAT, "nat"))},
                 ["r (Correlation)", "Bias", "Variability", "KGE"])
    kge.axhline(1, color="black", lw=1, ls="--", zorder=1)
    kge.set_title("(b) Comparison metrics", loc="left", fontsize=11)
    paired_boxes(dev, {s: monthly_deviation(meds, s) for s in (OBS, NAT)}, MONTHS)
    dev.axhline(0, color="black", lw=1, ls="--", zorder=1)
    dev.set_ylabel("Deviation from reference basin (%)")
    dev.set_title("(c) Monthly share of the year's flow", loc="left", fontsize=11)
    h = [Patch(facecolor=matplotlib.colors.to_rgba(STYLE[s][0], 0.35), edgecolor=STYLE[s][0]) for s in (OBS, NAT)]
    h += [Line2D([], [], color=STYLE[REF][0], lw=STYLE[REF][1])]
    fig.tight_layout(h_pad=2, w_pad=2)
    fig.legend(h, ["Observed flow at influenced basins", "Naturalized flow at influenced basins", "Observed flow at reference basins"], loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False, fontsize=9.5)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def kge_figure(groups, pairs, meds, out):
    """One row per group: KGE components (left), monthly deviation from the reference (right)."""
    groups = [(k, m) for k, m in groups if m.any()]
    fig, axes = plt.subplots(len(groups), 2, figsize=(13, 4.1 * len(groups)), sharey="col", squeeze=False,
                             gridspec_kw={"width_ratios": [1, 2.6]})
    for (left, right), (label, mask) in zip(axes, groups):
        idx = np.flatnonzero(mask)
        sel, m = pairs.iloc[idx], [meds[k] for k in idx]
        paired_boxes(left, {s: sel[[f"kge_{c}_{tag}" for c in ("r", "bias", "var")]] for s, tag in ((OBS, "obs"), (NAT, "nat"))},
                     ["r", "Bias", "Variability"], 2, "{:.1f}")
        left.axhline(1, color="black", lw=1, ls="--", zorder=1)
        left.set_ylim(0, 2)
        left.set_ylabel("KGE component (1 = same as reference)")
        left.set_title(f"{label} ({len(sel)} pairs)", loc="left", fontsize=11, pad=30)
        paired_boxes(right, {s: monthly_deviation(m, s) for s in (OBS, NAT)}, MONTHS, 350, "{:.0f}")
        right.axhline(0, color="black", lw=1, ls="--", zorder=1)
        right.set_ylim(-110, 350)
        right.set_ylabel("Deviation from reference (%)")
        right.set_title("Monthly share of the year's flow", loc="left", fontsize=11, pad=30)
    h = [Patch(facecolor=matplotlib.colors.to_rgba(STYLE[s][0], 0.35), edgecolor=STYLE[s][0]) for s in (OBS, NAT)]
    fig.tight_layout(h_pad=2)
    fig.legend(h, ["Influenced: observed", "Influenced: natural (estimated)"], loc="upper center", bbox_to_anchor=(0.5, 0),
               ncol=2, frameon=False, fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def pair_pages(pairs, meds, t, out):
    """One page per pair, grouped by major regulation, smallest influenced basin first."""
    order = pairs.assign(k=pairs["regulation"].map(TERMS.index)).sort_values(["k", "area_km2"]).index
    x = np.arange(365)
    with PdfPages(out) as pdf:
        for n, i in enumerate(order, 1):
            r, m = pairs.loc[i], meds[i]
            fig, ax = plt.subplots(figsize=(10, 6.2))
            ax.fill_between(x, *m["band"], color="black", alpha=0.10, lw=0, label="Reference, 25th-75th percentile of years")
            for s, name in ((REF, "Reference: observed"), (OBS, "Influenced: observed"), (NAT, "Influenced: natural (estimated)")):
                ax.plot(x, m[s], color=STYLE[s][0], lw=STYLE[s][1], label=name)
            ax.set(xlim=(0, 364), xticks=MONTH_START, ylabel="Median share of the year's flow (% per day)")
            ax.set_ylim(bottom=min(0, 1.05 * min(m[s].min() for s in (REF, OBS, NAT))))
            ax.set_xticklabels(MONTHS, ha="left")
            ax.grid(color="#e8e8e8", lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            z = t["ele_mt_sav"]
            ax.set_title(f"Influenced: {r['name']} ({r['gage']}), {r['area_km2']:,.0f} km², mean elevation {z[r['gage']]:,.0f} m\n"
                         f"Reference: {r['ref_name']} ({r['ref']}), {t.loc[r['ref'], 'area_km2']:,.0f} km², "
                         f"mean elevation {z[r['ref']]:,.0f} m", loc="left", fontsize=10.5, linespacing=1.5)
            parts = ", ".join(f"{k} {100 * r[f'part_{k}']:.0f}%" for k in TERMS if r[f"part_{k}"] >= 0.005)
            text = (f"WY {r['first_wy']}-{r['last_wy']}, n = {r['n_years']}\nBasin centers {r['dist_km']:.0f} km apart\n"
                    f"Influence: {100 * r['influence']:.0f}% (reference {100 * r['ref_influence']:.1f}%)\n  {parts}\n"
                    f"NSE against reference\n  observed: {r['nse_obs']:.2f}\n  natural: {r['nse_nat']:.2f}")
            if r["years_nat_total_below_0"]:
                text += f"\n{r['years_nat_total_below_0']} years left out (natural total <= 0)"
            ax.text(0.015, 0.98, text, transform=ax.transAxes, va="top", fontsize=9, color="#333333")
            h, l = ax.get_legend_handles_labels()
            ax.legend(h[1:] + h[:1], l[1:] + l[:1], loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, fontsize=9)
            fig.text(0.985, 0.012, f"{n} of {len(order)}", ha="right", fontsize=8, color="#777777")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-dlog-area", type=float, default=0.5)
    p.add_argument("--max-dz", type=float, default=300, help="mean basin elevation, m")
    p.add_argument("--max-dist-km", type=float, default=100, help="between basin centroids")
    p.add_argument("--gross", action="store_true", help="count irrigation diversion and return flow separately")
    p.add_argument("--out-dir", type=Path, default=REPO / "plots")
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    t, basins = basin_table()
    paths = {f.stem: f for f in (APP / "pipeline/data/naturalized_full").glob("*.parquet") if f.stem in t.index}
    with ThreadPoolExecutor(4) as ex:
        g = dict(zip(paths, ex.map(lambda f: load_gage(f, a.gross), paths.values())))
    g = {k: v for k, v in g.items() if len(v["wy"]) >= MIN_YEARS}
    t["n_years"] = pd.Series({k: len(v["wy"]) for k, v in g.items()})
    t["influence"] = pd.Series({k: share(v, slice(None))[0] for k, v in g.items()})
    t["irrigated_pct"] = 100 * t["irrigated_km2"].fillna(0) / t["area_km2"]
    t["group"] = np.select([t["influence"].isna(), t["influence"] < REF_MAX, t["influence"] > INF_MIN],
                           ["too few years", "reference", "influenced"], "between")
    bad = (t["group"] == "reference") & ((t["irrigated_pct"] > MAX_IRRIGATED_PCT) | t.index.isin(REF_EXCLUDE))
    t.loc[bad, "group"] = "reference dropped"
    t.drop(columns=["x_km", "y_km"]).round(4).to_csv(a.out_dir / "paired_bins_gages.csv")
    print(t["group"].value_counts().to_string())
    print("references dropped:", "; ".join(t.loc[bad, "name"]))
    print("no elevation:", list(t.index[t["ele_mt_sav"].isna()]))

    refs = t.index[t["group"] == "reference"]
    pairs, meds, lost = find_pairs(t.index[t["group"] == "influenced"], refs, g, t, basins, a, True)
    ceil, _, _ = find_pairs(refs, refs, g, t, basins, a, False)
    pairs.round(4).to_csv(a.out_dir / "paired_bins_pairs.csv", index=False)
    print(f"{len(pairs)} pairs, {pairs['ref'].nunique()} references\n{lost['why'].value_counts().to_string()}")

    pair_pages(pairs, meds, t, a.out_dir / "paired_bins_all_pairs.pdf")

    edges = [-np.inf, *AREA_EDGES[1:-1], np.inf]
    names = [f"< {10 ** edges[1]:,.0f} km²"] + [f"{10 ** lo:,.0f}-{10 ** hi:,.0f} km²" for lo, hi in zip(edges[1:-2], edges[2:-1])] \
        + [f"> {10 ** edges[-2]:,.0f} km²"]
    area = [(n, pairs["log_area"].between(lo, hi, inclusive="left").to_numpy()) for n, lo, hi in zip(names, edges, edges[1:])]
    c_area = {n: ceil[ceil["log_area"].between(lo, hi, inclusive="left")] for n, lo, hi in zip(names, edges, edges[1:])}
    reg_names = {"irrigation": "Mostly irrigation", "transfers": "Mostly transbasin diversions", "reservoir": "Mostly reservoirs",
                 "other": "Mostly municipal, industrial, hydropower"}
    reg = [(n, (pairs["regulation"] == k).to_numpy()) for k, n in reg_names.items()]
    rows, months = figure(area, pairs, meds, c_area, a.out_dir / "paired_bins_area", "area")
    more, more_months = figure(reg, pairs, meds, {n: ceil for n in reg_names.values()}, a.out_dir / "paired_bins_regulation",
                               "regulation")
    rows += more
    pd.DataFrame(months + more_months).round(1).to_csv(a.out_dir / "paired_bins_monthly.csv", index=False)
    overview_figure(meds, pairs, a.out_dir / "paired_kge_boxes")
    kge_figure(reg, pairs, meds, a.out_dir / "paired_kge_boxes_regulation")
    s = pd.DataFrame(rows)
    s.round(3).to_csv(a.out_dir / "paired_bins_summary.csv", index=False)
    print(s.round(2).T.to_string())


if __name__ == "__main__":
    main()

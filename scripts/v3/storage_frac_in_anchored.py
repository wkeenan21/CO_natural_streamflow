"""
Diagnostic for the proposed frac_in (no pipeline change):

    frac_in = sum inflow Q_NAT2 / sum (outlet Q_NAT + dS of the trigger reservoirs upstream of the outlet)

Outlet Q_NAT is already observed + consumptive use + reservoir evaporation. Trigger reservoirs are the
NHD reservoirs > 3 km2 that make a basin below-reservoir (naturalize.py), with daily storage from
USBR HydroData. "Upstream" is every trigger reservoir inside the outlet basin, including those above
the inflow gages, so the outlet stays anchored to its own (now de-regulated) volume and upstream
errors still self-correct. One frac_in per inflow set, on the pipeline's overlap days; dS is set to 0
outside a reservoir's record (flagged as missing_storage_pct). Wolford Mountain has no record.

    python scripts/v3/storage_frac_in_anchored.py

Reads  pipeline/data/naturalized_full/, frac_in.csv, spatial_data basins + NHD reservoirs,
       pipeline/data/usbr_storage/
Writes plots/storage_frac_in_anchored.csv, plots/storage_frac_in_anchored.png/.pdf

NOTE: the plots/ outputs were made from pipeline outputs before frac_in got its storage term
(2026-12-03). naturalize.py now includes it, so rerunning reads storage-adjusted Q_NAT2 and
frac_in.csv; compare with frac_in.csv's frac_in_no_storage for the old values.
"""
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from storage_frac_in_sets import APP, DATA, OUT, AF_PER_CFS_DAY, storage, nat

# NHD trigger reservoir (gnis_name) -> USBR HydroData storage site ids (several = same reservoir,
# combined); empty = no storage record
TRIGGERS = {
    "Lake Powell": [919], "Flaming Gorge Reservoir": [917], "Strawberry Reservoir": [962],
    "Navajo Reservoir": [920], "Blue Mesa Reservoir": [913], "Fontenelle Reservoir": [916],
    "Lake Granby": [1999, 100010], "McPhee Reservoir": [958], "Dillon Reservoir": [1998, 100002],
    "Starvation Reservoir": [928], "Scofield Reservoir": [931], "Vallecito Reservoir": [933],
    "Big Sandy Reservoir": [936], "Green Mountain Reservoir": [2000, 100089],
    "Taylor Park Reservoir": [912], "Williams Fork Reservoir": [2005, 100053],
    "Shadow Mountain Lake": [2003, 100049], "Wolford Mountain Reservoir": [],
    "Joes Valley Reservoir": [932], "Ruedi Reservoir": [2002, 100032], "Ridgway Reservoir": [948],
    "Eden Reservoir": [954], "Morrow Point Reservoir": [914], "Moon Lake": [930],
}
KS = [1, 2, 3, 5, 10]


def trigger_storage():
    """Daily storage (af) per trigger reservoir, NaN outside its record."""
    out = {}
    for name, ids in TRIGGERS.items():
        s = None
        for sid in ids:
            x = storage(sid)
            s = x if s is None else s.combine_first(x)
        out[name] = s if s is not None else pd.Series(dtype=float)
    return out


def main():
    basins = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_basins.parquet").to_crs(5070)
    nhd = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_reservoirs.parquet").to_crs(5070)
    nhd = nhd[nhd.areasqkm > 3].dissolve("gnis_name").reset_index()
    assert set(nhd.gnis_name) == set(TRIGGERS), set(nhd.gnis_name) ^ set(TRIGGERS)
    pts = nhd.set_index("gnis_name").representative_point()
    stor = trigger_storage()
    dS_all = {n: s.diff() / AF_PER_CFS_DAY for n, s in stor.items()}
    frac = pd.read_csv(DATA / "frac_in.csv", dtype={"gage": str})

    rows, conv = [], []
    for (gage, inflow_str), f in frac.groupby(["gage", "inflow_gages"], sort=False):
        inflows = inflow_str.split(";")
        up = [n for n, p in pts.items() if basins.loc[gage].geometry.contains(p)]
        above_inflows = [n for n in up if basins.loc[inflows].geometry.contains(pts[n]).any()]

        allA = pd.concat([nat(g)["Q_NAT2_cfs"] for g in inflows] + [nat(gage)["Q_NAT_cfs"]], axis=1)
        idx = allA.index[allA.notna().all(axis=1)]          # pipeline overlap days
        A = sum(nat(g)["Q_NAT2_cfs"] for g in inflows).reindex(idx)
        O = nat(gage)["Q_NAT_cfs"].reindex(idx)
        if up:
            d = pd.concat([dS_all[n].reindex(idx).rename(n) for n in up], axis=1)
            missing = d.isna().any(axis=1).mean() * 100
            dS = d.fillna(0).sum(axis=1)
        else:
            missing, dS = 0.0, pd.Series(0.0, idx)

        f_cur = A.sum() / O.sum()
        f_anc = A.sum() / (O + dS).sum()
        rows.append({"gage": gage, "name": f["name"].iloc[0], "inflow_gages": inflow_str,
                     "water_years_used": len(f), "frac_covered": f["frac_covered"].iloc[0],
                     "pipeline_frac_in": f["frac_in"].iloc[0], "frac_current": f_cur,
                     "frac_anchored": f_anc, "net_dS_share_pct": dS.sum() / (O + dS).sum() * 100,
                     "qnat2_change_pct": (f_cur / f_anc - 1) * 100,
                     "overlap_years": len(idx) / 365.25, "missing_storage_pct": missing,
                     "trigger_reservoirs_upstream": ";".join(up),
                     "of_which_above_inflow_gages": ";".join(above_inflows)})

        # record-length check (informational; MIN_INFLOW_YEARS stays 10)
        df = pd.DataFrame({"A": A, "O": O, "dS": dS})
        wy = df.index.year + (df.index.month >= 10)
        g = df.groupby(wy)
        y = g.sum()[g.size() >= 330]
        if len(y) >= 12 and up:
            full_c, full_a = y.A.sum() / y.O.sum(), y.A.sum() / (y.O + y.dS).sum()
            for k in KS:
                for i in range(len(y) - k + 1):
                    w = y.iloc[i:i + k]
                    if w.index[-1] - w.index[0] == k - 1:
                        conv.append({"gage": gage, "k": k,
                                     "err_current": abs(w.A.sum() / w.O.sum() / full_c - 1) * 100,
                                     "err_anchored": abs(w.A.sum() / (w.O + w.dS).sum() / full_a - 1) * 100})

    res, conv = pd.DataFrame(rows), pd.DataFrame(conv)
    res.to_csv(OUT / "storage_frac_in_anchored.csv", index=False)
    print(f"reproduces pipeline frac_in to within {(res.frac_current / res.pipeline_frac_in - 1).abs().max():.2%}")
    for _, x in res.iterrows():
        print(f"{x.gage} {x['name'][:30]:30s} n{x.water_years_used:2d} cov{x.frac_covered:.2f} "
              f"cur{x.frac_current:.3f} anc{x.frac_anchored:.3f} dS{x.net_dS_share_pct:6.1f}% "
              f"Q{x.qnat2_change_pct:6.1f}% miss{x.missing_storage_pct:4.0f}% [{x.trigger_reservoirs_upstream[:60]}]")
    print(f"\n{(res.qnat2_change_pct.abs() < 2).sum()} of {len(res)} sets change < 2%; "
          f"{(res.qnat2_change_pct.abs() >= 5).sum()} change >= 5%")
    print("below 0.5 now:", res.loc[res.frac_anchored <= 0.5, ["name", "frac_current", "frac_anchored"]].to_string())
    if len(conv):
        print(f"\nrecord-length check ({conv.gage.nunique()} basins), |k-year / full-record - 1| %")
        print(pd.concat({"median": conv.groupby("k")[["err_current", "err_anchored"]].median(),
                         "p90": conv.groupby("k")[["err_current", "err_anchored"]].quantile(0.9)}, axis=1).round(1))
    plot(res)


def plot(res):
    fig, ax = plt.subplots(figsize=(7, 6.2), layout="constrained")
    has = res.trigger_reservoirs_upstream != ""
    ax.scatter(res.frac_current[~has], res.frac_anchored[~has], s=26, color="#999999",
               label="No trigger reservoir upstream")
    ax.scatter(res.frac_current[has], res.frac_anchored[has], s=34, color="#0072B2",
               label="Trigger reservoir(s) upstream")
    lim = [0.1, max(1.25, res[["frac_current", "frac_anchored"]].max().max() + 0.05)]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.axvline(0.5, color="#d62728", lw=0.8, ls="--")
    ax.axhline(0.5, color="#d62728", lw=0.8, ls="--")
    big = res[res.qnat2_change_pct.abs() >= 3].copy()
    big["d"] = big.qnat2_change_pct.abs()
    for _, x in big.sort_values("d").drop_duplicates("name", keep="last").iterrows():
        ax.annotate(x["name"].split(",")[0].title()[:28], (x.frac_current, x.frac_anchored), fontsize=7,
                    xytext=(5, -9 if x.frac_anchored < x.frac_current else 3), textcoords="offset points")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("frac_in, current method")
    ax.set_ylabel("frac_in, with upstream trigger-reservoir storage change")
    ax.grid(color="#e8e8e8", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="upper left")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"storage_frac_in_anchored.{ext}", dpi=200)
    print(f"wrote {OUT / 'storage_frac_in_anchored.png'}")


if __name__ == "__main__":
    main()

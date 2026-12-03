"""
Diagnostic: add a reservoir storage term to the pipeline's frac_in (one value per inflow set,
summed over the days the whole set and the outlet overlap). No pipeline change.

    current   frac = sum A / sum O                         (naturalize.py:584-586)
    reach     frac = sum A / sum (A + O - I)               consistent reach balance, no storage
    storage   frac = sum A / sum (A + O - I + dS)          + storage change of the reach reservoirs
A = inflow gages' Q_NAT2, I = inflow gages' Q_NAT, O = outlet Q_NAT, dS = daily storage change of
USBR HydroData reservoirs inside the outlet basin and outside every inflow basin.

Tests
  1. bias:  current vs storage frac_in per set, and the implied change in Q_NAT2 (current / storage)
  2. record length: frac_in from every run of k consecutive water years (k = 1, 2, 3, 5, 10) vs the
     full-record value, with and without storage (median absolute % difference)
  3. the frac_in > 0.5 rule: which sets cross 0.5 with storage

    python scripts/v3/storage_frac_in_sets.py

Reads  pipeline/data/naturalized_full/, frac_in.csv, spatial_data basins + NHD reservoirs,
       pipeline/data/usbr_storage/ (downloads missing HydroData storage records)
Writes plots/storage_frac_in_sets.csv, plots/storage_frac_in_sets_convergence.csv,
       plots/storage_frac_in_sets.png/.pdf

NOTE: the plots/ outputs were made from pipeline outputs before frac_in got its storage term
(2026-12-03). naturalize.py now includes it, so rerunning reads storage-adjusted Q_NAT2 and
frac_in.csv; compare with frac_in.csv's frac_in_no_storage for the old values.
"""
from pathlib import Path
import urllib.request

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "shiny-app" / "ucol_natural"
DATA = APP / "pipeline" / "data"
CACHE = DATA / "usbr_storage"
OUT = REPO / "plots"
HYDRODATA = "https://www.usbr.gov/uc/water/hydrodata/reservoir_data"
AF_PER_CFS_DAY = 1.98347
KS = [1, 2, 3, 5, 10]
# held near a fixed level by operating rules: storage change 0 outside their record
CONSTANT_LEVEL = {"GRAND LAKE", "SHADOW MOUNTAIN RESERVOIR"}


def storage_sites():
    m = pd.read_csv(CACHE / "meta.csv")
    m = m[m["datatype_id"] == 17].drop_duplicates("site_id")
    name = (m["site_metadata.site_name"].str.upper()
            .str.replace(r"\s+(NR|NEAR)\s.*", "", regex=True).str.strip())
    return gpd.GeoDataFrame({"site_id": m["site_id"].values, "res": name.values},
                            geometry=gpd.points_from_xy(m["site_metadata.longi"], m["site_metadata.lat"]),
                            crs=4326).to_crs(5070)


_store = {}


def storage(site_id):
    if site_id not in _store:
        path = CACHE / f"storage_{site_id}.csv"
        if not path.exists():
            urllib.request.urlretrieve(f"{HYDRODATA}/{site_id}/csv/17.csv", path)
        try:
            s = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime").iloc[:, 0]
            s = s[~s.index.duplicated()].asfreq("D").interpolate(limit_area="inside")  # gaps: dS spread evenly
        except (KeyError, ValueError):
            s = pd.Series(dtype=float)
        _store[site_id] = s
    return _store[site_id]


_nat = {}


def nat(gage):
    if gage not in _nat:
        d = pd.read_parquet(DATA / "naturalized_full" / f"{gage}.parquet",
                            columns=["date", "Q_NAT_cfs", "Q_NAT2_cfs"])
        _nat[gage] = d.set_index(pd.to_datetime(d["date"])).drop(columns="date")
    return _nat[gage]


def main():
    basins = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_basins.parquet").to_crs(5070)
    nhd = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_reservoirs.parquet").to_crs(5070)
    nhd = nhd[nhd.areasqkm > 3]
    sites = storage_sites()
    frac = pd.read_csv(DATA / "frac_in.csv", dtype={"gage": str})

    rows, conv = [], []
    for (gage, inflow_str), f in frac.groupby(["gage", "inflow_gages"], sort=False):
        inflows = inflow_str.split(";")
        reach = basins.loc[gage].geometry.difference(basins.loc[inflows].geometry.union_all())
        here = sites[sites.within(reach)]
        res_series = {}
        for res, grp in here.groupby("res"):       # same reservoir under two site ids: combine
            s = None
            for sid in grp.site_id:
                x = storage(sid)
                s = x if s is None else s.combine_first(x)
            if s is not None and s.notna().any():
                res_series[res] = s
        big = nhd[nhd.representative_point().within(reach)]
        no_storage = [n for n in big.gnis_name.fillna("(unnamed NHD)")
                      if not any(n.upper().split()[0] in r for r in res_series)]

        # same dates as naturalize.py: every inflow Q_NAT2 and the outlet Q_NAT present
        df = pd.DataFrame({"A": sum(nat(g)["Q_NAT2_cfs"] for g in inflows),
                           "I": sum(nat(g)["Q_NAT_cfs"] for g in inflows),
                           "O": nat(gage)["Q_NAT_cfs"]})
        allA = pd.concat([nat(g)["Q_NAT2_cfs"] for g in inflows] + [nat(gage)["Q_NAT_cfs"]], axis=1)
        df = df[allA.notna().all(axis=1)]
        if res_series:
            dS = sum(s.diff().fillna(0) if r in CONSTANT_LEVEL else s.diff()
                     for r, s in res_series.items()) / AF_PER_CFS_DAY
            df["dS"] = dS.reindex(df.index)
        else:
            df["dS"] = 0.0
        # reach and storage versions: days where A, I, O and dS all exist, so the numerator and
        # denominator are summed over the same days
        df_r = df.dropna(subset=["A", "I", "O"])
        df_s = df.dropna(subset=["A", "I", "O", "dS"])

        f_cur = df.A.sum() / df.O.sum()
        f_reach = df_r.A.sum() / (df_r.A + df_r.O - df_r.I).sum()
        f_sto = df_s.A.sum() / (df_s.A + df_s.O - df_s.I + df_s.dS).sum() if len(df_s) else np.nan
        f_cur_same = df_s.A.sum() / df_s.O.sum() if len(df_s) else np.nan  # current, storage dates
        net_dS = df_s.dS.sum() / (df_s.A + df_s.O - df_s.I + df_s.dS).sum() if len(df_s) else np.nan
        rows.append({"gage": gage, "name": f["name"].iloc[0], "inflow_gages": inflow_str,
                     "water_years_used": len(f), "frac_covered": f["frac_covered"].iloc[0],
                     "pipeline_frac_in": f["frac_in"].iloc[0], "frac_current": f_cur,
                     "frac_reach": f_reach, "frac_storage": f_sto,
                     "frac_current_storage_dates": f_cur_same,
                     "days": len(df), "days_with_storage": len(df_s),
                     "reach_reservoirs": ";".join(res_series), "nhd_no_storage": ";".join(no_storage),
                     "net_dS_share_pct": net_dS * 100,
                     "qnat2_change_pct": (f_cur_same / f_sto - 1) * 100 if f_sto > 0 else np.nan})

        # record-length test on complete water years (>= 330 overlap days, storage on all of them)
        wy = df_s.index.year + (df_s.index.month >= 10)
        g = df_s.groupby(wy)
        y = g[["A", "I", "O", "dS"]].sum()[g.size() >= 330]
        if len(y) >= 12 and res_series:
            full_c = y.A.sum() / y.O.sum()
            full_s = y.A.sum() / (y.A + y.O - y.I + y.dS).sum()
            for k in KS:
                for i in range(len(y) - k + 1):
                    w = y.iloc[i:i + k]
                    if w.index[-1] - w.index[0] != k - 1:   # consecutive years only
                        continue
                    conv.append({"gage": gage, "k": k,
                                 "err_current": abs(w.A.sum() / w.O.sum() / full_c - 1) * 100,
                                 "err_storage": abs(w.A.sum() / (w.A + w.O - w.I + w.dS).sum() / full_s - 1) * 100})

    res = pd.DataFrame(rows)
    conv = pd.DataFrame(conv)
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "storage_frac_in_sets.csv", index=False)
    conv.to_csv(OUT / "storage_frac_in_sets_convergence.csv", index=False)

    pd.set_option("display.width", 250)
    chk = (res.frac_current / res.pipeline_frac_in - 1).abs().max()
    print(f"reproduces pipeline frac_in to within {chk:.2%}\n")
    show = res[["gage", "name", "water_years_used", "frac_covered", "frac_current", "frac_reach",
                "frac_storage", "net_dS_share_pct", "qnat2_change_pct", "reach_reservoirs", "nhd_no_storage"]]
    print(show.round(3).to_string(index=False))
    if len(conv):
        print("\nmedian |k-year frac_in / full-record frac_in - 1| (%), basins with reach storage:")
        print(conv.groupby("k")[["err_current", "err_storage"]].median().round(1).to_string())
        print("\n90th percentile:")
        print(conv.groupby("k")[["err_current", "err_storage"]].quantile(0.9).round(1).to_string())
        print("\nbasins in the test:", conv.gage.nunique(), sorted(conv.gage.unique()))
    plot(res, conv)


def plot(res, conv):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    ax = axes[0]
    r = res.dropna(subset=["frac_storage"]).copy()
    r["frac_current"] = r["frac_current_storage_dates"]  # same days as the storage version
    has = r.reach_reservoirs != ""
    ax.scatter(r.frac_current[~has], r.frac_storage[~has], s=28, color="#999999",
               label="No reservoir with storage data in the reach")
    ax.scatter(r.frac_current[has], r.frac_storage[has], s=36, color="#0072B2",
               label="Reach reservoir(s) with storage data")
    lim = [min(0.1, r[["frac_current", "frac_storage"]].min().min() - 0.05),
           max(1.25, r[["frac_current", "frac_storage"]].max().max() + 0.05)]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.axvline(0.5, color="#d62728", lw=0.8, ls="--")
    ax.axhline(0.5, color="#d62728", lw=0.8, ls="--")
    big = r[(r.frac_storage - r.frac_current).abs() > 0.04].copy()
    big["d"] = (big.frac_storage - big.frac_current).abs()
    for _, x in big.sort_values("d").drop_duplicates("name", keep="last").iterrows():  # one label per basin
        ax.annotate(x["name"].split(",")[0].title()[:28], (x.frac_current, x.frac_storage), fontsize=7,
                    xytext=(5, -9 if x.frac_storage < x.frac_current else 3), textcoords="offset points")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("frac_in, current method (same days)")
    ax.set_ylabel("frac_in, with reach balance and storage")
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0.0, 1.02, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")

    ax = axes[1]
    if len(conv):
        for col, color, lab in [("err_current", "#E69F00", "Current method"),
                                ("err_storage", "#0072B2", "With storage")]:
            q = conv.groupby("k")[col].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(q.index, q[0.5], marker="o", color=color, label=f"{lab}, median")
            ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.18, lw=0)
        ax.set_xticks(KS)
        ax.set_xlabel("Record length used to fit frac_in (consecutive water years)")
        ax.set_ylabel("|frac_in - full-record frac_in| (%)")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        ax.text(0.99, 0.97, f"{conv.gage.nunique()} basins with reach storage; IQR shaded",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#555555")
    ax.grid(color="#e8e8e8", lw=0.7)
    ax.text(0.0, 1.02, "b", transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"storage_frac_in_sets.{ext}", dpi=200)
    print(f"wrote {OUT / 'storage_frac_in_sets.png'}")


if __name__ == "__main__":
    main()

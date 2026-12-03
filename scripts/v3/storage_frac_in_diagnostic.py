"""
Diagnostic: would a yearly frac_in from a reservoir mass balance ("approach A") differ from the
pipeline's single frac_in per inflow set? No pipeline change; reads pipeline outputs only.

For each test basin (below a reservoir) and water year, with that year's inflow set from frac_in.csv:

    A        = sum of inflow gages' Q_NAT2 (de-regulated natural flow, the numerator now)
    I        = sum of inflow gages' Q_NAT  (observed + CU, still regulated)
    O        = outlet Q_NAT                 (observed + CU incl. reservoir evap, regulated)
    dS       = change in storage Sep 30 -> Sep 30 of the reservoirs in the reach (inside the outlet
               basin, outside every inflow basin), USBR HydroData daily storage
    ungaged  = O + dS - I     (upstream regulation is in both O and I and cancels)
    frac_y   = A / (A + ungaged)          with storage
    frac_y0  = A / (A + O - I)            same, without dS
    current  = the pipeline's frac_in (one value per inflow set, whole overlap record)

Only complete water years (every series present on >= 358 days, gaps interpolated) are used.

    python scripts/v3/storage_frac_in_diagnostic.py

Reads  pipeline/data/naturalized_full/, frac_in.csv, spatial_data basins + NHD reservoirs
Caches USBR storage in pipeline/data/usbr_storage/ (internet on first run)
Writes plots/storage_frac_in_san_juan.png/.pdf, plots/storage_frac_in_diagnostic.csv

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
NAT = DATA / "naturalized_full"
CACHE = DATA / "usbr_storage"
OUT = REPO / "plots"
HYDRODATA = "https://www.usbr.gov/uc/water/hydrodata/reservoir_data"
AF_PER_CFS_DAY = 1.98347

BASINS = {  # outlet: label
    "09109000": "Taylor bl Taylor Park Res.",
    "09147025": "Uncompahgre bl Ridgway Res.",
    "09057500": "Blue bl Green Mountain Res.",
    "09050700": "Blue bl Dillon Res.",
    "09355500": "San Juan nr Archuleta (Navajo Res.)",
    "09168730": "Dolores nr Slick Rock (McPhee Res.)",
    "09211200": "Green bl Fontenelle Res.",
}
PLOT_BASIN = "09355500"
WY0, WY1 = 1981, 2026


def storage_sites():
    """USBR HydroData reservoirs with storage (datatype 17) as points; one row per reservoir."""
    meta_path = CACHE / "meta.csv"
    if not meta_path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{HYDRODATA}/meta.csv", meta_path)
    m = pd.read_csv(meta_path)
    m = m[m["datatype_id"] == 17].drop_duplicates("site_id")
    m = m.rename(columns={"site_metadata.site_name": "res", "site_metadata.lat": "lat",
                          "site_metadata.longi": "lon"})
    m["res"] = m["res"].str.upper().str.replace(r"\s+(NR|NEAR)\s.*", "", regex=True).str.strip()
    # the same reservoir can be listed under two site ids; keep the longer record later
    return gpd.GeoDataFrame(m[["site_id", "res"]], geometry=gpd.points_from_xy(m.lon, m.lat),
                            crs=4326).to_crs(5070)


def storage(site_id):
    """Daily storage (af) for a HydroData site, cached."""
    path = CACHE / f"storage_{site_id}.csv"
    if not path.exists():
        urllib.request.urlretrieve(f"{HYDRODATA}/{site_id}/csv/17.csv", path)
    s = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime").iloc[:, 0]
    return s[~s.index.duplicated()].asfreq("D")


def sep30(s, wy):
    """Storage on Sep 30 of a water year (nearest reading within 5 days)."""
    w = s.loc[pd.Timestamp(wy, 9, 25):pd.Timestamp(wy, 10, 5)].dropna()
    if w.empty:
        return np.nan
    return w.iloc[np.argmin(abs((w.index - pd.Timestamp(wy, 9, 30)).days))]


def read_nat(gage):
    d = pd.read_parquet(NAT / f"{gage}.parquet", columns=["date", "Q_NAT_cfs", "Q_NAT2_cfs"])
    return d.set_index(pd.to_datetime(d["date"])).drop(columns="date")


def wy_sum(s, wy):
    """cfs-days in a water year, or NaN if more than 7 days are missing."""
    y = s.loc[pd.Timestamp(wy - 1, 10, 1):pd.Timestamp(wy, 9, 30)]
    if y.notna().sum() < 358:
        return np.nan
    return y.interpolate(limit_direction="both").sum()


def reach_reservoirs(outlet, inflows, basins, sites, nhd):
    """USBR storage sites and NHD reservoirs > 3 km2 in the outlet basin outside the inflow basins."""
    reach = basins.loc[outlet].geometry.difference(basins.loc[inflows].geometry.union_all())
    usbr = sites[sites.within(reach)]
    big = nhd[nhd.representative_point().within(reach)]
    return usbr, big


def main():
    basins = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_basins.parquet").to_crs(5070)
    nhd = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_reservoirs.parquet").to_crs(5070)
    nhd = nhd[nhd.areasqkm > 3]
    sites = storage_sites()
    frac = pd.read_csv(DATA / "frac_in.csv", dtype={"gage": str})

    rows, stores = [], {}
    for outlet, label in BASINS.items():
        f = frac[frac.gage == outlet].set_index("water_year")
        out = read_nat(outlet)
        for wy in range(WY0, WY1 + 1):
            if wy not in f.index:
                continue
            inflows = f.loc[wy, "inflow_gages"].split(";")
            key = (outlet, tuple(inflows))
            if key not in stores:
                usbr, big = reach_reservoirs(outlet, inflows, basins, sites, nhd)
                series = {}
                for res, grp in usbr.groupby("res"):  # longest record of duplicate site ids
                    cand = [storage(s) for s in grp.site_id]
                    series[res] = max(cand, key=lambda s: s.notna().sum())
                matched = [n for n in big.gnis_name.fillna("(unnamed)")
                           if not any(w in n.upper() for w in [r.split()[0] for r in series])]
                stores[key] = series
                print(f"{outlet} {label} inflows={inflows}\n   storage: {list(series)}"
                      f"\n   NHD > 3 km2 in reach without USBR storage: {matched}")
            series = stores[key]
            infl = {g: read_nat(g) for g in inflows}
            A = sum(wy_sum(infl[g]["Q_NAT2_cfs"], wy) for g in inflows)
            I = sum(wy_sum(infl[g]["Q_NAT_cfs"], wy) for g in inflows)
            O = wy_sum(out["Q_NAT_cfs"], wy)
            dS = {r: (sep30(s, wy) - sep30(s, wy - 1)) / AF_PER_CFS_DAY for r, s in series.items()}
            dS_tot = sum(dS.values()) if series else 0.0
            ung0 = O - I
            ung = ung0 + dS_tot
            rows.append({"gage": outlet, "label": label, "water_year": wy,
                         "inflow_gages": ";".join(inflows), "frac_current": f.loc[wy, "frac_in"],
                         "A_cfsd": A, "I_cfsd": I, "O_cfsd": O, "dS_cfsd": dS_tot,
                         **{f"dS_{r}_af": v * AF_PER_CFS_DAY for r, v in dS.items()},
                         "frac_y0": A / (A + ung0), "frac_y": A / (A + ung)})
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "storage_frac_in_diagnostic.csv", index=False)

    # summary: scatter of yearly frac_in with and without dS, and the change in yearly natural
    # flow volume (A / frac) vs the current single value
    ok = df.dropna(subset=["frac_y", "frac_y0"])
    print(f"\n{'basin':38s} {'n':>3s} {'curr':>5s} {'med0':>5s} {'medS':>5s} {'sd0':>5s} {'sdS':>5s}"
          f" {'|dS|/O':>6s} {'vol chg med|abs| %':>18s} {'r(f0,dS)':>8s}")
    summ = []
    for g, d in ok.groupby("gage", sort=False):
        vol_chg = (d.frac_current / d.frac_y - 1) * 100  # Q_NAT2 volume with yearly vs current frac
        r = np.corrcoef(d.frac_y0, d.dS_cfsd)[0, 1] if d.dS_cfsd.std() > 0 else np.nan
        s = dict(gage=g, label=d.label.iloc[0], n=len(d), current=d.frac_current.median(),
                 med_y0=d.frac_y0.median(), med_y=d.frac_y.median(), sd_y0=d.frac_y0.std(),
                 sd_y=d.frac_y.std(), dS_share=(d.dS_cfsd.abs() / d.O_cfsd).median(),
                 vol_chg_med_abs=vol_chg.abs().median(), r_f0_dS=r)
        summ.append(s)
        print(f"{s['label'][:38]:38s} {s['n']:3d} {s['current']:5.2f} {s['med_y0']:5.2f} "
              f"{s['med_y']:5.2f} {s['sd_y0']:5.2f} {s['sd_y']:5.2f} {s['dS_share']*100:5.1f}% "
              f"{s['vol_chg_med_abs']:17.1f}% {r:8.2f}")
    pd.DataFrame(summ).to_csv(OUT / "storage_frac_in_diagnostic_summary.csv", index=False)

    plot_san_juan(df[df.gage == PLOT_BASIN])


def plot_san_juan(d):
    d = d.set_index("water_year")
    res_cols = [c for c in d.columns if c.startswith("dS_") and c.endswith("_af") and d[c].notna().any()]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, layout="constrained",
                                   gridspec_kw={"height_ratios": [1.25, 1]})
    ax1.plot(d.index, d.frac_current, color="#555555", lw=1.8, ls="--",
             label="Current frac_in (one value, whole record)")
    ax1.plot(d.index, d.frac_y0, color="#E69F00", marker="o", ms=4, lw=1.2,
             label="Yearly frac_in, no storage change")
    ax1.plot(d.index, d.frac_y, color="#0072B2", marker="o", ms=4, lw=1.6,
             label="Yearly frac_in, with storage change")
    ax1.set_ylabel("frac_in")
    ax1.grid(color="#e8e8e8", lw=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9)
    ax1.text(0.005, 1.02, "a", transform=ax1.transAxes, fontsize=13, fontweight="bold", va="bottom")

    colors = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7"]
    bottom_pos = np.zeros(len(d))
    bottom_neg = np.zeros(len(d))
    for c, col in zip(res_cols, colors):
        v = d[c].fillna(0).values / 1000
        b = np.where(v >= 0, bottom_pos, bottom_neg)
        ax2.bar(d.index, v, bottom=b, width=0.8, color=col,
                label=c[3:-3].title().replace("Reservoir", "Res."))
        bottom_pos += np.where(v >= 0, v, 0)
        bottom_neg += np.where(v < 0, v, 0)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("Change in storage,\nSep 30 to Sep 30 (kaf)")
    ax2.set_xlabel("Water year")
    ax2.grid(color="#e8e8e8", lw=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.9)
    ax2.text(0.005, 1.02, "b", transform=ax2.transAxes, fontsize=13, fontweight="bold", va="bottom")
    ax2.set_xlim(d.index.min() - 1, d.index.max() + 1)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"storage_frac_in_san_juan.{ext}", dpi=200)
    print(f"wrote {OUT / 'storage_frac_in_san_juan.png'}")


if __name__ == "__main__":
    main()

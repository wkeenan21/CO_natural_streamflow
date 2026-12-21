"""Evaporation for trigger reservoirs without DRI data, from one donor DRI reservoir chosen by area and
elevation, with a leave-one-out test over the DRI reservoirs.

DRI depth: E_hs (mm/day, gross evaporation, `lem` dataset) and daily surface area area_m2 (`res`), in
C.EVAP_DIR/depth/<RES_NAME>.parquet (E_volume = E_hs x area_m2 exactly). Download them with --download
(needs DRI_EVAP_API_KEY).

Target reservoir (storage_reservoirs.csv, not matched to a DRI point):
  area       largest NHD reservoir polygon (all_UCOL_reservoirs) within 1 km of the point, else the largest
             NHDWaterbody lake/reservoir (HU4 GeoPackages in data/nhd/raw) within 1.5 km, else, or when the
             polygon is < 1/3 of it (wrong match), a log-log area-capacity fit over the trigger reservoirs
  elevation  median SRTM (Earth Engine USGS/SRTMGL1_003, 30 m) over that polygon (200 m around the point
             without one); DRI reservoirs use DRI's ELEV_M and their median area_m2
Donor = the DRI reservoir with the smallest sqrt((dz / Z0)^2 + (dlog10(area) / A0)^2); its daily E_hs x the
target's area = the target's daily evaporation volume.

Leave-one-out: each DRI reservoir is predicted from the other 37, for each (Z0, A0) and elevation-only /
area-only. Scored on daily E_volume (donor depth x the left-out reservoir's own median area; "as applied"
also with its NHD area): daily and monthly NSE, error in mean annual volume, median |error| of single water
years, annual NSE.

Outputs (C.EVAP_DIR): donor_loo.csv (reservoir x strategy), donor_loo_summary.csv, donor_targets.csv
(target, area, elevation, donor), donor_reservoir_evap_cfs.parquet (date x target, cfs, + = loss),
reservoir_elevation.csv (cache; --no-ee reuses it); figure plots/donor_evap_loo.pdf (repo root).
"""
import argparse
import json

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

DEPTH_DIR = C.EVAP_DIR / "depth"
ELEV_PATH = C.EVAP_DIR / "reservoir_elevation.csv"
WB_CACHE = C.EVAP_DIR / "nhd_waterbody_ucrb.parquet"
EE_PROJECT = "ee-wkeenan21"
Z0S = [100, 200, 400]          # m
A0S = [0.25, 0.5, 1.0]         # log10(km2)
M3D_TO_CFS = 35.3146667 / 86400
WY = ("1980-10-01", None)


# ---------------------------------------------------------------- inputs
def download_depth(lookback_days=None):
    """DRI E_hs and area_m2 per reservoir into DEPTH_DIR. With lookback_days and a cached file, only the last
    lookback_days are downloaded and merged in (new values win); a failed reservoir keeps its cache."""
    import requests
    h = {"api-key": C.env_key("DRI_EVAP_API_KEY")}
    url = "https://operevap.dri.edu/timeseries/daily/reservoirs/daterange"
    DEPTH_DIR.mkdir(exist_ok=True)
    today = C.end_date()     # last complete water year
    n_fail = 0
    for n in gpd.read_parquet(C.EVAP_RESERVOIRS_PATH)["RES_NAME"].unique():
        path = DEPTH_DIR / f"{n.replace(' ', '_')}.parquet"
        old = pd.read_parquet(path) if path.exists() and lookback_days else None
        if old is not None:
            windows = [((today - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))]
        else:
            windows = [("1980-01-01", "2002-12-31"), ("2003-01-01", today.strftime("%Y-%m-%d"))]
        try:
            parts = []
            for s, e in windows:
                got = []
                for ds, var in [("lem", "E_hs"), ("res", "area_m2")]:
                    r = requests.get(url, headers=h, timeout=300, params={
                        "RES_NAMES": n, "datasets": ds, "variables": var, "start_date": s, "end_date": e,
                        "units": "metric", "output_format": "json"})
                    r.raise_for_status()
                    got.append(pd.DataFrame(r.json()).set_index("date").iloc[:, -1:])
                parts.append(got[0].join(got[1], how="outer"))
            d = pd.concat(parts)
            d.index = pd.to_datetime(d.index)
            d.columns = ["E_mm", "area_m2"]
            if old is not None:
                d = pd.concat([old[~old.index.isin(d.index)], d])
            d = d[~d.index.duplicated(keep="last")].sort_index()
            d.to_parquet(path)
        except Exception as ex:
            n_fail += 1
            print(f"  evap depth download failed for {n}: {ex}")
    print(f"evap depth: done ({n_fail} failed; failed reservoirs keep their cached data)")


def dri_table():
    ev = gpd.read_parquet(C.EVAP_RESERVOIRS_PATH).drop_duplicates("RES_NAME").set_index("RES_NAME")
    depth, rows = {}, {}
    for p in sorted(DEPTH_DIR.glob("*.parquet")):
        n = p.stem.replace("_", " ")
        d = pd.read_parquet(p).loc[WY[0]:WY[1]]
        depth[n] = d
        rows[n] = dict(elev_m=float(ev.at[n, "ELEV_M"]), area_km2=d["area_m2"].median() / 1e6)
    return depth, pd.DataFrame(rows).T


def trigger_points():
    s = pd.read_csv(C.STORAGE_SITES_PATH)
    return gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.lon, s.lat), crs=4326).to_crs(C.PROJ_CRS)


def dri_match(pts):
    """{trigger name: [DRI RES_NAME]} (nearest trigger to each DRI point, as naturalize.load_storage_evap)."""
    ev = gpd.read_parquet(C.EVAP_RESERVOIRS_PATH).drop_duplicates("RES_NAME").to_crs(C.PROJ_CRS)
    j = gpd.sjoin_nearest(ev[["RES_NAME", "geometry"]], pts[["name", "geometry"]])
    return j.groupby("name")["RES_NAME"].apply(list).to_dict()


def nhd_waterbodies():
    if WB_CACHE.exists():
        return gpd.read_parquet(WB_CACHE)
    parts = []
    for z in sorted((C.DATA_DIR / "nhd" / "raw").glob("NHD_H_*_HU4_GPKG.zip")):
        w = gpd.read_file(f"zip://{z}!{z.stem}.gpkg", layer="NHDWaterbody", columns=["gnis_name", "ftype", "areasqkm"])
        w = w[w.ftype.isin([390, 436]) & (w.areasqkm > 0.05)]
        parts.append(w.to_crs(C.PROJ_CRS))
    wb = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=C.PROJ_CRS)
    wb["geometry"] = wb.geometry.force_2d()
    wb.to_parquet(WB_CACHE)
    return wb


def target_polygons(pts):
    res = gpd.read_parquet(C.RESERVOIRS_PATH).to_crs(C.PROJ_CRS)
    res["area_km2"] = res.area / 1e6
    wb = None
    rows = {}
    for _, p in pts.iterrows():
        near = res[res.distance(p.geometry) < 1000]
        src = "nhd_reservoir"
        if near.empty:
            wb = nhd_waterbodies() if wb is None else wb
            near = wb[wb.distance(p.geometry) < 1500].assign(area_km2=lambda x: x.area / 1e6)
            src = "nhd_waterbody"
        if near.empty:
            rows[p["name"]] = dict(area_km2=np.nan, source="none", geometry=None)
        else:
            b = near.loc[near.area_km2.idxmax()]
            rows[p["name"]] = dict(area_km2=b.area_km2, source=src, polygon=b.get("gnis_name"), geometry=b.geometry)
    out = gpd.GeoDataFrame(pd.DataFrame(rows).T, geometry="geometry", crs=C.PROJ_CRS)
    out["area_km2"] = out["area_km2"].astype(float)
    # area-capacity fit for missing or implausibly small polygons
    cap = pts.set_index("name")["capacity_af"].astype(float).reindex(out.index)
    ok = out.area_km2.notna() & (out.area_km2 > 0)
    b, c = np.polyfit(np.log(cap[ok]), np.log(out.area_km2[ok]), 1)
    fit = np.exp(c + b * np.log(cap))
    bad = out.area_km2.isna() | (out.area_km2 < fit / 3)
    for n in out.index[bad]:
        print(f"  {n}: polygon {out.at[n, 'area_km2']:.2f} km2 -> capacity fit {fit[n]:.2f} km2")
        out.at[n, "area_km2"], out.at[n, "source"] = fit[n], "capacity_fit"
    out.loc[bad, "geometry"] = None
    return out


def srtm_elevation(polys, pts, use_ee=True):
    if not use_ee and ELEV_PATH.exists():
        return pd.read_csv(ELEV_PATH, index_col="name")["elev_m"]
    import ee
    import shapely
    ee.Initialize(project=EE_PROJECT)
    geo = polys.geometry.copy()
    pt = pts.set_index("name").geometry.buffer(200).reindex(geo.index)
    geo = gpd.GeoSeries([g if g is not None else q for g, q in zip(geo, pt)], index=geo.index, crs=C.PROJ_CRS)
    g4326 = geo.simplify(30).to_crs(4326).map(shapely.force_2d)
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(json.loads(shapely.to_geojson(g))), {"name": n})
                               for n, g in g4326.items()])
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    f = dem.reduceRegions(collection=fc, reducer=ee.Reducer.median(), scale=30).getInfo()["features"]
    el = pd.Series({x["properties"]["name"]: x["properties"].get("median") for x in f}, name="elev_m")
    el.rename_axis("name").to_csv(ELEV_PATH)
    return el


# ---------------------------------------------------------------- donors and scoring
def pick(target_elev, target_area, cand, z0, a0):
    dz = (cand.elev_m - target_elev) / z0 if z0 else 0
    da = (np.log10(cand.area_km2) - np.log10(target_area)) / a0 if a0 else 0
    return np.hypot(dz, da).idxmin()


STRATEGIES = {"elevation only": (1, None), "area only": (None, 1)}
STRATEGIES.update({f"Z0={z} m, A0={a}": (z, a) for z in Z0S for a in A0S})


def nse(o, s):
    return 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def scores(obs_m3, pred_m3):
    b = pd.concat([obs_m3, pred_m3], axis=1, keys=["o", "s"]).dropna()
    mo = b.resample("MS").sum()
    wy = b.groupby(b.index.year + (b.index.month >= 10)).sum()
    wy = wy[b.groupby(b.index.year + (b.index.month >= 10)).size() > 360]
    return dict(nse_daily=nse(b.o, b.s), nse_monthly=nse(mo.o, mo.s),
                annual_vol_err_pct=(wy.s.mean() / wy.o.mean() - 1) * 100,
                median_abs_wy_err_pct=((wy.s / wy.o - 1).abs() * 100).median(),
                nse_annual=nse(wy.o, wy.s), obs_af_yr=wy.o.mean() / 1233.48)


def loo(depth, dri, nhd_area):
    rows = []
    for t in dri.index:
        cand = dri.drop(t)
        obs = depth[t]["E_mm"] * depth[t]["area_m2"] / 1000
        for s, (z0, a0) in STRATEGIES.items():
            d = pick(dri.at[t, "elev_m"], dri.at[t, "area_km2"], cand, z0, a0)
            e = depth[d]["E_mm"]
            r = dict(reservoir=t, strategy=s, donor=d, dz_m=dri.at[d, "elev_m"] - dri.at[t, "elev_m"],
                     area_ratio=dri.at[d, "area_km2"] / dri.at[t, "area_km2"])
            r.update(scores(obs, e * dri.at[t, "area_km2"] * 1e3))
            if pd.notna(nhd_area.get(t)):
                r["annual_vol_err_pct_nhd_area"] = scores(obs, e * nhd_area[t] * 1e3)["annual_vol_err_pct"]
            rows.append(r)
    r = pd.DataFrame(rows)
    summ = r.groupby("strategy", sort=False).agg(
        median_nse_daily=("nse_daily", "median"), median_nse_monthly=("nse_monthly", "median"),
        median_abs_annual_vol_err_pct=("annual_vol_err_pct", lambda x: x.abs().median()),
        p90_abs_annual_vol_err_pct=("annual_vol_err_pct", lambda x: x.abs().quantile(0.9)),
        median_abs_wy_err_pct=("median_abs_wy_err_pct", "median"),
        median_abs_err_nhd_area_pct=("annual_vol_err_pct_nhd_area", lambda x: x.abs().median()))
    return r, summ.sort_values("median_nse_monthly", ascending=False)


def figure(r, summ, best, out):
    show = [best, "elevation only", "area only"]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.2]))
    cols = ["#2a6f97", "#9aa5b1", "#c9b28c"]
    for ax, m, lab, lim in [(axs[0], "nse_daily", "Daily NSE", (-1, 1)),
                            (axs[1], "nse_monthly", "Monthly NSE", (-1, 1)),
                            (axs[2], "annual_vol_err_pct", "Error in mean annual volume (%)", (-60, 60))]:
        data = [r.loc[r.strategy == s, m].clip(*lim).values for s in show]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color="k"))
        for b, c in zip(bp["boxes"], cols):
            b.set_facecolor(c)
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(0).uniform(-0.15, 0.15, len(d)), d,
                       s=8, color="k", alpha=0.5, zorder=3)
        ax.set_xticks([1, 2, 3], ["area +\nelevation", "elevation\nonly", "area\nonly"])
        ax.set_title(lab, loc="left")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_ylim(lim)
        ax.grid(axis="y", alpha=0.3)
    ax = axs[3]
    b = r[r.strategy == best]
    pred = b.obs_af_yr * (1 + b.annual_vol_err_pct / 100)
    ax.scatter(b.obs_af_yr, pred, s=22, color=cols[0], edgecolor="k", lw=0.4)
    lo, hi = b.obs_af_yr.min() * 0.7, b.obs_af_yr.max() * 1.4
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("DRI mean annual evaporation (af/yr)"); ax.set_ylabel("Donor estimate (af/yr)")
    ax.set_title("Mean annual volume, area + elevation", loc="left")
    ax.grid(alpha=0.3, which="both")
    fig.suptitle(f"Donor evaporation, leave-one-out over {r.reservoir.nunique()} DRI reservoirs "
                 f"(area + elevation: {best})", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=120, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download DRI E_hs and area_m2 first")
    ap.add_argument("--no-ee", action="store_true", help="reuse reservoir_elevation.csv")
    ap.add_argument("--strategy", default=None, help="donor strategy (default: best monthly NSE)")
    a = ap.parse_args()
    if a.download:
        download_depth()

    depth, dri = dri_table()
    pts = trigger_points()
    match = dri_match(pts)
    polys = target_polygons(pts)
    elev = srtm_elevation(polys, pts, use_ee=not a.no_ee)
    nhd_area = {d: polys.at[t, "area_km2"] for t, ds in match.items() if len(ds) == 1 for d in ds}

    # SRTM vs DRI elevation on DRI reservoirs (targets use SRTM, donors ELEV_M)
    chk = pd.Series({d: elev[t] - dri.at[d, "elev_m"] for t, ds in match.items() for d in ds if t in elev})
    print(f"SRTM - DRI ELEV_M at DRI reservoirs: median {chk.median():.0f} m, IQR "
          f"{chk.quantile(.25):.0f}..{chk.quantile(.75):.0f} m")

    r, summ = loo(depth, dri, nhd_area)
    r.to_csv(C.EVAP_DIR / "donor_loo.csv", index=False)
    summ.to_csv(C.EVAP_DIR / "donor_loo_summary.csv")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    best = a.strategy or [s for s in summ.index if s.startswith("Z0")][0]
    z0, a0 = STRATEGIES[best]
    print(f"using {best}")
    figure(r, summ, best, C.FIGURES_DIR / "donor_evap_loo.pdf")

    rows, out = [], {}
    for t in pts["name"]:
        if t in match:
            continue
        d = pick(elev[t], polys.at[t, "area_km2"], dri, z0, a0)
        e = depth[d]["E_mm"] * polys.at[t, "area_km2"] * 1e3          # m3/day
        out[t] = e * M3D_TO_CFS
        rows.append(dict(name=t, area_km2=polys.at[t, "area_km2"], area_source=polys.at[t, "source"],
                         elev_m=elev[t], donor=d, donor_area_km2=dri.at[d, "area_km2"],
                         donor_elev_m=dri.at[d, "elev_m"], mm_yr=depth[d]["E_mm"].mean() * 365.25,
                         af_yr=e.mean() * 365.25 / 1233.48))
    pd.DataFrame(out).to_parquet(C.EVAP_DIR / "donor_reservoir_evap_cfs.parquet")
    tab = pd.DataFrame(rows).sort_values("af_yr", ascending=False)
    tab.to_csv(C.EVAP_DIR / "donor_targets.csv", index=False)
    print(tab.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

"""
Reservoir storage in each basin from GRanD, independent of our storage records (one-off, 2026-12-21).

    python pipeline/grand_storage.py              # uses the saved dam points
    python pipeline/grand_storage.py --download   # refresh them from Earth Engine first

Dams come from Global Dam Watch v1.0 (Lehner et al. 2024, CC BY 4.0; Earth Engine asset
projects/sat-io/open-datasets/GDW/GDW_BARRIERS_V1_0). GDW is built on GRanD; its GRanD dams carry GRAND_ID > 0.
GRanD storage = sum of CAP_MCM (reservoir capacity, million m3) of GRanD dams whose point lies in the basin.
The other GDW dams (mostly satellite-detected reservoirs with estimated capacity) are reported separately.
Degree of regulation = storage / mean annual flow, flow = mean Q_NAT2 (else mean observed Q_cfs) from timeseries/.
Dam construction year is ignored: storage is today's (YEAR_DAM in the dam file).

Writes spatial_data/grand_dams_ucol.parquet (dam points, EPSG:4326) and spatial_data/basin_grand_storage.csv.
"""
import argparse

import geopandas as gpd
import pandas as pd

import common as C

ASSET = "projects/sat-io/open-datasets/GDW/GDW_BARRIERS_V1_0"
DAMS_PATH = C.SPATIAL_DIR / "grand_dams_ucol.parquet"
OUT_PATH = C.SPATIAL_DIR / "basin_grand_storage.csv"
AF_PER_MCM = 810.7132
AF_PER_CFS_YEAR = 724.4    # 1 cfs for 365.25 days
KEEP = ["GDW_ID", "GRAND_ID", "DAM_NAME", "RES_NAME", "RIVER", "YEAR_DAM", "CAP_MCM", "AREA_SKM",
        "INSTREAM", "ORIG_SRC", "QUALITY", "MAIN_USE"]


def download():
    import ee
    from donor_reservoir_evap import EE_PROJECT
    ee.Initialize(project=EE_PROJECT)
    ucol = gpd.read_parquet(C.UCOL_PATH).to_crs(4326)
    box = ee.Geometry.Rectangle(list(ucol.total_bounds + [-0.1, -0.1, 0.1, 0.1]))
    fc = ee.FeatureCollection(ASSET).filterBounds(box).getInfo()
    d = gpd.GeoDataFrame.from_features(fc["features"], crs=4326)[KEEP + ["geometry"]]
    d = d[d.within(ucol.geometry.iloc[0].buffer(0.01))]
    d.to_parquet(DAMS_PATH)
    print(f"{len(d)} dams in UCOL ({(d.GRAND_ID > 0).sum()} GRanD) -> {DAMS_PATH}")


def mean_flow_af(gage):
    p = C.TIMESERIES_DIR / f"{gage}.parquet"
    if not p.exists():
        return None, None
    d = pd.read_parquet(p, columns=["Q_NAT2_cfs", "Q_cfs"])
    for col in ("Q_NAT2_cfs", "Q_cfs"):
        if d[col].notna().sum() >= 365:
            return d[col].mean() * AF_PER_CFS_YEAR, col
    return None, None


def main():
    dams = gpd.read_parquet(DAMS_PATH).to_crs(5070)
    dams["cap_af"] = dams["CAP_MCM"].clip(lower=0) * AF_PER_MCM
    name = dams["RES_NAME"].where(dams["RES_NAME"] != "", dams["DAM_NAME"])
    dams["label"] = name.where(name != "", "GDW " + dams["GDW_ID"].astype(str))
    basins = gpd.read_parquet(C.BASINS_PATH).to_crs(5070)
    basins.index = basins.index.map(C.fix_gage_id)
    gages = set(gpd.read_parquet(C.GAGES_PATH).index.map(C.fix_gage_id))
    sites = pd.read_csv(C.STORAGE_SITES_PATH)
    sites = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat), crs=4326).to_crs(5070)

    rows = []
    for gage, geom in basins.loc[basins.index.isin(gages), "geometry"].items():
        inside = dams[dams.within(geom)]
        g, other = inside[inside.GRAND_ID > 0], inside[inside.GRAND_ID <= 0]
        trig = sites[sites.within(geom)]
        flow, col = mean_flow_af(gage)
        rows.append({
            "gage": gage, "mean_flow_af": flow, "flow_column": col,
            "grand_n": len(g), "grand_storage_af": g.cap_af.sum(),
            "grand_dor_pct": 100 * g.cap_af.sum() / flow if flow else None,
            "gdw_other_n": len(other), "gdw_other_storage_af": other.cap_af.sum(),
            "gdw_all_dor_pct": 100 * inside.cap_af.sum() / flow if flow else None,
            "trigger_n": len(trig), "trigger_capacity_af": trig.capacity_af.sum(),
            "trigger_dor_pct": 100 * trig.capacity_af.sum() / flow if flow else None,
            "grand_reservoirs": "; ".join(f"{n} ({c:,.0f} af)" for n, c in
                                          g.sort_values("cap_af", ascending=False)[["label", "cap_af"]].values),
        })
    out = pd.DataFrame(rows).sort_values("grand_dor_pct", ascending=False)
    out.to_csv(OUT_PATH, index=False, float_format="%.6g")
    print(f"{len(out)} basins -> {OUT_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--download", action="store_true", help="refresh the dam points from Earth Engine")
    a = p.parse_args()
    if a.download or not DAMS_PATH.exists():
        download()
    main()

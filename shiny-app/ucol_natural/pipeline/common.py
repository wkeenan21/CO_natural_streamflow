"""
Shared paths, settings and helpers for the UCRB natural-flow data pipeline.

The pipeline has two entry points, both run from anywhere (paths are resolved
relative to this file, not the working directory):

    python pipeline/update_inputs.py   # once a year, on or after October 1: refresh streamflow, diversions, evap, storage
    python pipeline/naturalize.py      # build natural-flow timeseries the app reads

API keys are read from environment variables (never hard-code them):
    API_USGS_PAT        USGS Water Data API token (used by `dataretrieval.waterdata`)
    CDSS_API_KEY        Colorado DWR / CDSS REST API token
    DRI_EVAP_API_KEY    DRI OpenET reservoir evaporation API key
"""
from pathlib import Path
import os

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PIPELINE_DIR = Path(__file__).resolve().parent
APP_DIR = PIPELINE_DIR.parent                      # shiny-app/ucol_natural
SPATIAL_DIR = APP_DIR / "spatial_data"             # static spatial inputs (read by app too)
TIMESERIES_DIR = APP_DIR / "timeseries"            # naturalize.py output, read by the app
BASIN_INFO_PATH = TIMESERIES_DIR / "basin_info.csv"  # per-basin parameters for the app panel

INPUT_DIR = PIPELINE_DIR / "inputs"                # static inputs that are not downloaded
DIVERSION_INPUT_DIR = INPUT_DIR / "diversions"     # master table + historical records

DATA_DIR = PIPELINE_DIR / "data"                   # downloaded / intermediate data (not committed)
STREAMFLOW_PATH = DATA_DIR / "streamflow_cms.parquet"
DIVERSION_WORK_DIR = DATA_DIR / "diversions"
DIVERSION_RAW_DIR = DIVERSION_WORK_DIR / "raw"           # per-source, per-site downloads
DIVERSION_PROC_DIR = DIVERSION_WORK_DIR / "processed"    # combined / filtered / filled tables
DIVERSIONS_PATH = DIVERSION_PROC_DIR / "diversions_filtered_filled_cfs.parquet"
EVAP_DIR = DATA_DIR / "evap"
ELEV_CURVE_EVAP_PATH = EVAP_DIR / "elev_curve_evap_cfs.parquet"   # elev_curve_evap.py: trigger reservoirs without DRI
STORAGE_RAW_DIR = DATA_DIR / "storage"                      # storage.py downloads, per source + site
STORAGE_PATH = DATA_DIR / "reservoir_storage_daily_af.parquet"  # daily storage (af), one column per
                                                            # trigger reservoir (storage_reservoirs.csv name)
STORAGE_DS_PATH = DATA_DIR / "reservoir_delta_storage_daily_af.parquet"  # USBR delta storage (af/day)
NATURALIZED_FULL_DIR = DATA_DIR / "naturalized_full"     # every diversion column, for checking
NAT_RESULTS_PATH = DATA_DIR / "nat_results.csv"
NHD_DIR = DATA_DIR / "nhd"                                # download_nhd.py (NHD HR flowlines)
INFLOW_VALIDATION_PATH = DATA_DIR / "inflow_validation.csv"            # last written 2026-12-22 (test removed)
INFLOW_VALIDATION_YEARLY_PATH = DATA_DIR / "inflow_validation_by_year.csv"
FRAC_IN_PATH = DATA_DIR / "frac_in.csv"                                  # naturalize.py
FIGURES_DIR = APP_DIR.parent.parent / "plots"     # paper figures (PDF), repo-level plots/
VALIDATION_PLOT_DIR = DATA_DIR / "plots"                                  # plot_inflow_validation.py

# Static inputs in spatial_data/
BASINS_PATH = SPATIAL_DIR / "all_UCOL_basins.parquet"
GAGES_PATH = SPATIAL_DIR / "all_UCOL_gages.parquet"
UCOL_PATH = SPATIAL_DIR / "UCOL.parquet"
RESERVOIRS_PATH = SPATIAL_DIR / "all_UCOL_reservoirs.parquet"        # NHD polygons
EVAP_RESERVOIRS_PATH = SPATIAL_DIR / "ucol_reservoirs.parquet"       # DRI evap reservoir points
DIVERSION_MASTER_PARQUET = SPATIAL_DIR / "ucrb_diversion_master_table.parquet"  # app copy
DIVERSION_MASTER_CSV = DIVERSION_INPUT_DIR / "ucrb_diversion_master_table.csv"
IRRIGATION_PATH = SPATIAL_DIR / "basin_irrigation_percentages.csv"
DIST2STREAM_PATH = SPATIAL_DIR / "basin_dist2stream_gmia_art-per.csv"   # irr_dist2stream.py
DIST_MATRIX_PATH = SPATIAL_DIR / "dist_matrix.csv"
USBR_NAT_FLOWS_PATH = SPATIAL_DIR / "usbr_nat_flows.csv"
# trigger reservoirs: storage record (USBR HydroData, CDSS, Utah DWRi) and > 1,000 af (storage.py)
STORAGE_SITES_PATH = SPATIAL_DIR / "storage_reservoirs.csv"
UNMONITORED_PATH = SPATIAL_DIR / "unmonitored_reservoirs.csv"   # GRanD reservoirs without a storage record, for the app (naturalize.py)
GRAND_DAMS_PATH = SPATIAL_DIR / "grand_dams_ucol.parquet"   # GRanD / Global Dam Watch dam points (grand_storage.py)
SITE_NAMES_PATH = SPATIAL_DIR / "site_names.csv"      # official site IDs and names for the app popups (site_names.py)
RES_GAGE_DIST_PATH = SPATIAL_DIR / "reservoir_gage_dist.csv"   # km, trigger reservoir -> downstream gage (nhd_dist_matrix.py --reservoirs)

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
START_DATE = pd.Timestamp("1979-10-01")
# Annual update: days before the last cached date that are downloaded again, so USGS approvals and
# diversion records reported a year or more late replace the provisional values.
LOOKBACK_DAYS = 730
PROJ_CRS = 5070                 # projected CRS for areas and spatial joins
CMS_TO_CFS = 35.3147

# Leave-one-out validation (plot_inflow_validation.py; removed from naturalize.py 2026-12-22): only
# score an inflow gage in water years when its share of the basin's estimated natural flow
# is within these bounds. Above 50%, the other gages carry less than half the flow, so the
# basin itself would fail the frac_in > 0.5 rule (0.75 since 2026-12-11; bounds not revisited).
MIN_VALIDATION_SHARE = 0.10
MAX_VALIDATION_SHARE = 0.50


def end_date() -> pd.Timestamp:
    """Last day of data: September 30 of the last complete water year.

    The dataset is updated once a year, on or after October 1 (2026-12-21, Will). Whenever the scripts
    are run, nothing from the current, incomplete water year is downloaded or written.
    """
    today = pd.Timestamp.today().normalize()
    return pd.Timestamp(year=today.year if today.month >= 10 else today.year - 1, month=9, day=30)


def ensure_dirs():
    for d in [DATA_DIR, DIVERSION_RAW_DIR, DIVERSION_PROC_DIR, EVAP_DIR, STORAGE_RAW_DIR,
              NATURALIZED_FULL_DIR, TIMESERIES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def env_key(name: str):
    """Return an API key from the environment, or None (with a warning)."""
    val = os.environ.get(name)
    if not val:
        print(f"WARNING: environment variable {name} is not set")
    return val


# --------------------------------------------------------------------------
# Helpers (from scripts/v2/workflow.py)
# --------------------------------------------------------------------------
def fix_gage_id(id_val):
    # 1. Convert to string base representation without precision loss
    if isinstance(id_val, float):
        id_str = str(int(round(id_val)))
    elif isinstance(id_val, str) and '.' in id_val:
        try:
            id_str = str(int(round(float(id_val))))
        except ValueError:
            id_str = id_val.strip()
    else:
        id_str = str(id_val).strip()

    # 2. Clean prefixes
    if 'USGS-' in id_str:
        id_str = id_str.replace('USGS-', '')

    # 3. Pad 7-digit IDs with a leading zero
    if len(id_str) == 7 and id_str.isdigit():
        return id_str.zfill(8)
    elif id_str == '93710009':
        return id_str.zfill(9)

    return id_str


def add_usgs_prefix(data):
    """Adds 'USGS-' to the beginning of a single string or every string in a list."""
    if isinstance(data, str):
        return f"USGS-{data}"
    elif isinstance(data, list):
        return [f"USGS-{item}" for item in data]
    else:
        raise TypeError("Input must be a string or a list of strings")


def df_to_geodataframe(df, lat_col="lat", lon_col="lon", crs="EPSG:4326", drop_latlon=False):
    """Convert a DataFrame with latitude/longitude columns to a GeoDataFrame of points."""
    import geopandas as gpd

    missing = [c for c in [lat_col, lon_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found in DataFrame: {missing}")
    for col in [lat_col, lon_col]:
        if df[col].isna().all():
            raise ValueError(f"Column '{col}' contains all null values.")

    geometry = gpd.points_from_xy(df[lon_col].astype(float), df[lat_col].astype(float))
    gdf = gpd.GeoDataFrame(df.copy(), geometry=geometry, crs=crs)
    if drop_latlon:
        gdf = gdf.drop(columns=[lat_col, lon_col])
    return gdf


def fill_discharge_data(df: pd.DataFrame, col_names=("Q_cms",), winter_max_days=183,
                        summer_max_days=6, winter_method="linear") -> pd.DataFrame:
    """Fills missing values in a time series between the first and last valid dates:
    - Winter months (Oct-Apr): Filled only if gap size <= winter_max_days (streamflow 183: a full Oct 1 - Mar 31 shutdown, leap years included).
    - Non-winter months (May-Sep): Filled only if gap size <= summer_max_days (streamflow 6).
    Summer days are always linearly interpolated (in time). Winter days are too with
    winter_method="linear"; with "ffill" they hold the last reading before the gap (observed
    streamflow since 2026-12-17: a gage shut off for the winter keeps its last flow until it
    comes back on). Reservoir storage uses 200 / 30 and linear (storage.py).
    Adds a boolean `<col>_filled` flag column for each column processed.
    """
    df = df.copy()
    new_flags = {}
    for col_name in col_names:
        is_valid = df[col_name].notna()
        if not is_valid.any():
            new_flags[f"{col_name}_filled"] = pd.Series(False, index=df.index)
            continue

        first_valid = df[col_name].first_valid_index()
        last_valid = df[col_name].last_valid_index()
        valid_range_mask = (df.index >= first_valid) & (df.index <= last_valid)

        is_winter = df.index.month.isin([10, 11, 12, 1, 2, 3, 4])
        is_summer = ~is_winter
        is_missing = df[col_name].isna() & valid_range_mask

        # Total continuous gap length: missing days only. Each group also holds the valid reading
        # before the gap, so count the missing days, not the rows (until 2026-12-21 rows were counted,
        # which made every limit one day shorter than stated).
        gap_id = (~is_missing).cumsum()
        gap_sizes = is_missing.groupby(gap_id).transform('sum')

        winter_missing = is_missing & is_winter & (gap_sizes <= winter_max_days)
        summer_missing = is_missing & is_summer & (gap_sizes <= summer_max_days)
        to_fill = winter_missing | summer_missing

        linear = df[col_name].interpolate(method='time')
        new_flags[f"{col_name}_filled"] = to_fill
        if winter_method == "ffill":
            held = df[col_name].ffill()
            df.loc[winter_missing, col_name] = held[winter_missing]
            df.loc[summer_missing, col_name] = linear[summer_missing]
        elif winter_method == "linear":
            df.loc[to_fill, col_name] = linear[to_fill]
        else:
            raise ValueError(f"winter_method must be 'linear' or 'ffill', not {winter_method!r}")

    # add flag columns in one step (avoids a fragmented DataFrame with ~300 gages)
    flags = pd.DataFrame(new_flags, index=df.index)
    df = df.drop(columns=[c for c in flags.columns if c in df.columns])
    return pd.concat([df, flags], axis=1)


def merge_window(old: pd.DataFrame, new: pd.DataFrame, start, end) -> pd.DataFrame:
    """Replace `old` with `new` inside [start, end] for the columns in `new`.

    Used for incremental downloads: the re-downloaded window overwrites the cached
    values (so provisional data that was revised or removed is updated), while
    data outside the window, and columns that failed to download, are kept.
    """
    if old is None or old.empty:
        return new.sort_index()
    out = old.copy()
    idx = out.index.union(new.index)
    out = out.reindex(idx)
    in_window = (idx >= start) & (idx <= end)
    for col in new.columns:
        if col not in out.columns:
            out[col] = np.nan
        out.loc[in_window, col] = new[col].reindex(idx[in_window])
    return out.sort_index()

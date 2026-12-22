"""
Estimate daily natural streamflow for every UCOL gage and write the files the app reads.

Port of the "MERGE DIVERSIONS WITH STREAMFLOW" section of scripts/v2/workflow.py.
Run pipeline/update_inputs.py first.

    python pipeline/naturalize.py
    python pipeline/naturalize.py --gages 09010500 09019500   # only these (plus nothing else)

For each basin, smallest to largest. Trigger reservoirs = storage_reservoirs.csv points (storage
record from USBR HydroData, CDSS or Utah DWRi, > 1,000 af) inside the basin.
  Water balance (every basin):
  Q_NAT_cfs   = Q_cfs - evap_cfs - Q_CU_cfs   (add back consumptive use and reservoir evap)
  Q_NAT2_cfs  = Q_NAT_cfs with irrigation diversions removed and Glover-lagged return flows added
                back, plus storage_change_cfs (the trigger reservoirs' daily storage change, 0 where
                a record is missing, each Muskingum-routed to this gage over its NHD flow path with a
                low-flow and a high-flow K (route_storage_change, since 2026-12-17); same-day sum in
                storage_change_raw_cfs); not floored at 0 (since 2026-12-14). Since 2026-12-17
                (EVAP_IN_STORAGE) each trigger reservoir's daily DRI evaporation is part of its storage
                change (routed with it; same-day sum in evap_in_storage_cfs) and there is no evap_cfs.
                Before, evap_cfs (DRI, basins with a trigger reservoir only) was each water year's
                total spread over the days in proportion to the day's share of that year's natural flow.
  Routing (reservoir basins: trigger median annual storage swing >= STORAGE_MISSING_MAX_PCT of mean
  annual natural flow, or 'below' + 'reservoir' in the name), per water year when an inflow set exists:
                Q_NAT2_cfs = Muskingum-routed naturalized inflow gages / frac_in, with
                frac_in = sum inflow Q_NAT2 / sum outlet water-balance Q_NAT2 over >= MIN_INFLOW_YEARS
                water years of overlap, used when frac_in > FRAC_IN_MIN (see reservoir_naturalize).
                The routed years then use hybrid routing: routed inflows (unscaled) + the filtered
                leftover water balance; the scaled value is kept in Q_NAT2_scaled_cfs.
                Other years use the water balance.
                Any year (routed or not) is NaN when unmonitored reservoir capacity that year (trigger
                reservoirs without storage that year + GRanD reservoirs with no storage record, built
                before the year) is >= UNMONITORED_MAX_PCT of mean annual natural flow (since 2026-12-21).
  nat_method   per day: routing / water_balance / none (full outputs only).
  Q_NATUSBR_cfs  USBR monthly natural flow spread to daily, for comparison.

Outputs
  shiny-app/ucol_natural/timeseries/<gage>.parquet        app file ('Q' columns + CU by type)
  shiny-app/ucol_natural/timeseries/basin_info.csv        per-basin parameters for the app panel
                                                          (CU factor, Glover distance, inflow gages)
  pipeline/data/naturalized_full/<gage>.parquet           every diversion column
  pipeline/data/nat_results.csv                           per-gage diagnostics (NSE, PBIAS, ...)
  pipeline/data/inflow_validation.csv                     leave-one-out test of the below-reservoir
                                                          scaling: NSE/PBIAS per (basin, inflow gage)
  pipeline/data/inflow_validation_by_year.csv             the same per water year
  pipeline/data/frac_in.csv                               below-reservoir frac_in per (basin, water
                                                          year), with its inflow set and overlap
  spatial_data/ucrb_diversion_master_table.parquet        diversion points for the app map
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

# Consumptive-use multipliers by diversion type. 'irrigation' is replaced per
# basin with -1 * irrigation efficiency.
#   INTERBASIN = all water leaves UCOL
#   INTRABASIN = water may or may not leave sub-basin. Does not leave UCOL.
#   TRANSBASIN = water imported from a different sub-basin within UCOL.
USE_DICT = {
    'irrigation': -0.6, 'municipal': -0.3, 'interbasin': -1,
    'industrial': -1, 'hydropower': 0, 'intrabasin': -1, 'transbasin': 1,
}

# Irrigation efficiency by method (from scripts/v2/irrigation_data.py)
FLOOD_EFF, SPRINK_EFF, DRIP_EFF = 0.5, 0.8, 0.9

# Glover return-flow aquifer parameters. Distance to stream (a) is per basin: the mean
# distance from irrigated land to perennial streams (C.DIST2STREAM_PATH, irr_dist2stream.py).
GLOVER_T = 5000.0         # transmissivity (ft^2/day)
GLOVER_S = 0.20           # specific yield
GLOVER_MAX_LAG_DAYS = 365 * 5
# Share of irrigation return flow that comes back over the surface (tailwater, ditch spills) on
# the day of diversion; the rest goes through the Glover aquifer response (2026-12-14; was all
# Glover).
SURFACE_RETURN_FRAC = 0.5

# Below reservoirs, frac_in is fitted on the days when the whole inflow set and the outlet have
# natural flow. That overlap must cover at least MIN_INFLOW_YEARS good water years (< 37 missing
# days). Was 10 until 2026-12-11; with storage change in the outlet water balance (78 trigger
# reservoirs) 3 years give a stable mass balance. If it is shorter, the inflow gage with the
# shortest record is dropped and the set is reselected.
# frac_in > 1 (gaged inflow exceeds the outlet's natural flow) is kept: riparian ET, channel
# losses and unaccounted consumptive use can make natural flow decrease downstream. Routing is
# used only when frac_in > FRAC_IN_MIN (0.5 until 2026-12-11); otherwise the water balance.
MIN_INFLOW_YEARS = 3
FRAC_IN_MIN = 0.75
# Hybrid routing (2026-12-18, Will; prototype scripts/v3/hybrid_local_inflow.py). On routed water years,
# Q_NAT2 = G + local inflow instead of G / frac_in, with G = sum of the Muskingum-routed inflow Q_NAT2
# (unscaled) and local inflow = the leftover water balance (nat2_water_balance_unclipped_cfs - G),
# filtered (hybrid_local_filter): days rising >= HYBRID_K sigma above its HYBRID_WIN-day running median
# for >= HYBRID_MIN_RUN days are events, kept daily (extended to where they meet the median again);
# the rest, dips included, is a HYBRID_WIN-day running mean (volume conserving). sigma = robust SD
# (1.4826 MAD / sqrt 2) of the leftover's day-to-day changes per calendar month, over the gage's routed
# days. Where the water balance is missing (no flow at the outlet gage, unreported diversion) natural flow is
# NaN (2026-12-22, Will; was the scaled value). Basins are processed smallest first, so routed inflows are
# themselves hybrid. The scaled series is kept for comparison only (Q_NAT2_scaled_cfs, same days).
# Why: routing gave the ungaged area the gaged headwaters' seasonal shape (frac_in scaling) and missed
# storms / early low-elevation melt below the inflow gages (Lees Ferry Oct 2010, Blacks Fork Apr 2019).
# Known cost: where the leftover is negative for months (Uncompahgre at Delta dry years: import + lagged
# return flow > diversions added back), natural flow is negative.
HYBRID_WIN = 31
HYBRID_K = 3.0
HYBRID_MIN_RUN = 2
# Reservoir basin (tries routing) = trigger reservoirs' median annual storage swing (water-year
# max - min, storage.median_annual_swing; capacity when a reservoir has no full water year) >= this
# % of mean annual natural flow. Was capacity at 10% until 2026-12-14: swing measures how much a
# reservoir actually shifts flow (median 50% of capacity). Until 2026-12-21 it was also the NaN-year rule
# (trigger reservoirs lacking storage in a non-routed year swinging >= 5% -> NaN).
STORAGE_MISSING_MAX_PCT = 5.0
# NaN-year rule (2026-12-21, Will): a water year, routed or not, is NaN when the capacity of the reservoirs
# without storage data that year is >= this % of the basin's mean annual natural flow (record mean, before
# any NaN). Unmonitored = trigger reservoirs without storage that year (STORAGE_YEAR_MIN_FRAC; FIRST_FILL
# years count as present) + GRanD reservoirs with no storage record in any source (GRanD dams > PAIR_DIST_M
# from every trigger reservoir; 13: Stagecoach, Narraguinnep, Elkhead Creek, Johnson, ...), from the water
# year after GRanD's YEAR_DAM, at GRanD capacity. Routed years too: the hybrid leftover carries their storage
# change. Capacities: storage_reservoirs.csv capacity_af (record-based) / GRanD CAP_MCM for the 13 (GRanD is
# below the records at Morrow Point, Fontenelle, McPhee, Navajo, so it is not used for tracked reservoirs).
# A reservoir counts only from the water year after its dam was built (GRanD YEAR_DAM of the nearest GRanD dam
# within PAIR_DIST_M, else DAM_YEAR_MANUAL; unknown = always counts). The natural lakes (EVAP_CURVE_SKIP) never
# count: most of their storage change would happen without the outlet dam.
UNMONITORED_MAX_PCT = 10.0
DAM_YEAR_MANUAL = {'Wolford Mtn Reservoir': 1995}   # not in GRanD
# a reservoir has storage in a water year when >= this share of its days have a storage change
STORAGE_YEAR_MIN_FRAC = 0.8
# Trigger-reservoir storage change (storage.py: QC'd, interpolated, daily difference) is used as is,
# except at each reservoir's nearest downstream gage (storage_qc_gages): where the water-balance
# natural flow there is <= 0, each run of such days starts a block from its first day to
# NEG_SMOOTH_DAYS - 1 days after its last (overlapping blocks merge), and the reservoir's storage change
# on every day of the block is set to the block mean, so its volume is unchanged (negative_blocks,
# block_mean). The smoothed series is then used unchanged by every larger basin. Since 2026-12-15. History: 30-day centered storage mean
# everywhere until 2026-12-14; then 15-day storage + transfers in transfer basins; then 15-day storage
# everywhere with transfers (TRANSFER_USES) smoothed alike in basins with storage. Transfers are no
# longer smoothed: the 15-day transfer mean existed to keep transfers on the storage timescale.
NEG_SMOOTH_DAYS = 7
# Block-smoothing switch (storage change and the transfers paired with it): off since 2026-12-16
# (Will, to troubleshoot with the actual dS in the app). Storage change is then raw daily.
NEG_SMOOTHING = False
# Winter (Oct-Apr) gaps in observed flow (<= 183 days) hold the last reading until the gage comes
# back on ('ffill', 2026-12-17, Will; was 'linear'). Summer gaps (<= 6 days) stay linear.
FLOW_WINTER_FILL = 'ffill'
# Gages whose observed flow gaps are never filled (2026-12-17, Will): Chaco Wash is ephemeral, so a
# held or interpolated storm reading isn't a credible estimate of the missing days (ffill held 56 cfs
# for 130 days in WY1982).
NO_FILL_GAGES = {'09367680'}  # Chaco Wash at Chaco Canyon National Monument
# Reservoir evaporation in storage change (2026-12-17, Will): each DRI reservoir's daily evaporation is
# added to its trigger reservoir's storage change (load_storage_evap), so it is routed with it and
# offsets drawdowns that are only evaporation. storage_change_cfs then includes evaporation and there
# is no evap_cfs term (was: each water year's DRI total spread over the days by natural-flow share).
EVAP_IN_STORAGE = True
# Trigger reservoirs without DRI evaporation (2026-12-17, Will; elev_curve_evap.py, C.ELEV_CURVE_EVAP_PATH): a
# day-of-water-year curve of DRI gross depth whose harmonic coefficients are linear in elevation + the nearest
# DRI reservoir's daily anomaly, x the NHD polygon area; added to storage change like DRI. Leave-one-out over the
# 38 DRI reservoirs: daily NSE 0.72, monthly 0.70, mean annual volume error 5.2% (~18-20% with NHD area).
# EVAP_CURVE_SKIP: natural lakes with small dams, whose evaporation would happen without the dam.
EVAP_CURVE = True
EVAP_CURVE_SKIP = {'Fremont Lake', 'Willow Lake', 'Boulder Lake', 'New Fork Lake'}
# Storage change routing (2026-12-17, Will): each trigger reservoir's daily storage change is
# Muskingum-routed to the gage over its NHD flow path (spatial_data/reservoir_gage_dist.csv,
# nhd_dist_matrix.py --reservoirs; straight line if missing), hourly steps, x = DS_MUSK_X, with two
# K = L / v, v = 0.5 * Q^0.4 (m/s, Q in cms, as route_streamflow_muskingum_cfs): high-flow days
# (DS_FLOW_SMOOTH_DAYS-day mean observed flow at the gage >= its record median) use the mean flow of
# those days, low-flow days the mean of the rest, so travel is slower in winter and late summer.
ROUTE_STORAGE = True
DS_ROUTE_MIN_KM = 5.0        # reservoirs closer than this to the gage are not routed (Willow Creek, 0.3 km)
# Resolution filter (2026-12-18, Will; ds_resolution_filter; replaced the 2026-12-17 small-change
# block smoothing):
# storage records move in fixed level steps (Granby ~70 af = 36 cfs, Stateline ~3 af = 1.5 cfs), so
# day-to-day dS within a few steps is measurement noise. Resolution q = DS_RES_QUANTILE quantile of the
# reservoir's non-zero |daily storage change| (af, since 2010 when > 365 such days). Deviations of dS from
# its DS_RES_WIN-day running median beyond DS_RES_K x q (rises and drops) lasting >= DS_RES_MIN_RUN days
# are kept daily (extended while the deviation keeps its sign); the rest is a DS_RES_WIN-day running
# mean (volume conserving). Runs after qc_storage (gross errors) and interpolation, before evaporation
# and routing. Prototype: scripts/v3/ds_resolution_filter.py.
DS_RES_QUANTILE = 0.05
DS_RES_WIN = 15
DS_RES_K = 3.0
DS_RES_MIN_RUN = 2
DS_MUSK_X = 0.2
DS_FLOW_SMOOTH_DAYS = 7
DS_MIN_Q_CMS = 0.01          # velocity floor for nearly dry gages (v = 0.08 m/s)
TRANSFER_USES = ('interbasin', 'intrabasin', 'transbasin')
# Manual change 9 (2026-12-15, CLAUDE.md): transfers taken out of reservoirs. Day-to-day swings in a
# tunnel record don't cancel the storage change of the reservoir feeding it (Adams Tunnel at Windy Gap,
# Hoosier at Upper Blue). Each interbasin/intrabasin intake within PAIR_DIST_M of a trigger reservoir
# (its NHD polygon when the trigger point is within 500 m of one, else the point) is paired with it
# (transfer_reservoir_pairs) and gets the same NEG_SMOOTH_DAYS block mean on the same days as that
# reservoir's storage change, at the reservoir's nearest downstream gage; the smoothed record is used
# by every later basin. Intakes at reservoirs with no storage record get a fixed centered rolling mean
# in every basin (SMOOTH_DIVERSIONS). Volume unchanged either way.
PAIR_DIST_M = 3000
SMOOTH_DIVERSIONS = {
    'div_0308_interbasin': 7,   # Independence Pass tunnel (Twin Lakes), from Grizzly Reservoir
    'div_0709_intrabasin': 7,   # Windy Gap pump pipeline, from Windy Gap Reservoir
    'div_0356_intrabasin': 7,   # Leon tunnel canal, at Leon Park Reservoir
    'div_0902_intrabasin': 7,   # Rich ditch, at Chapman Reservoir
}
# before these reservoirs existed or first filled, storage change is 0 (not missing)
FIRST_FILL = ('Mcphee Reservoir', 'Ridgway Reservoir', 'Lake Nighthorse')
AF_PER_CFS_DAY = 1.98347
AF_PER_CFS_YEAR = 724.0

# basins dropped from the analysis ("chipmunk outlet thing" etc.)
EXCLUDED_BASINS = ['09014050', '09060799', '09019000']
# gages kept (observed flow, CU columns) but given no natural flow (Q_NAT*, Q_NAT2 all NaN, method
# 'none') and never used as routing inflows, so basins downstream fall back to the water balance
NO_NATURAL_FLOW = {
    # below Shadow Mountain: Adams Tunnel (div_0078) is added back in full, but most of it is Lake
    # Granby water lifted by the Farr Pumping Plant, which has no CDSS record. Winter "natural"
    # flow came out 250-575 cfs and frac_in at Granby (09019500) 1.17 from 58% of its area.
    '09015000': 'Adams Tunnel export fed by unrecorded Farr Pumping Plant imports from Lake Granby',
    # 2026-12-17, Will: natural flow is a small residual of large transfers and reservoir releases
    '09285900': 'Strawberry River at Pinnacles: just below Soldier Creek Dam; ~60 cfs observed vs ~350 cfs '
                'each of Syar export, aqueduct imports and storage change; ~2,100 negative days',
    '09216050': 'Big Sandy River at Gasson Bridge: summer Big Sandy Reservoir releases exceed observed '
                'flow + recorded diversions; 16% of mean flow negative (10,100 af/yr)',
}
# Diversion records whose unreported days (no value in the raw download, from WY1980 to today) make
# natural flow unknown in every basin that holds them, instead of the gap fill's 0 (2026-12-17, Will).
# Adams Tunnel (gaps filled from its flow stations since 2026-12-22, diversions.GAP_FILL_STATIONS; this
# still applies to any day they lack): CDSS has no diversion record 2002-11-01..2003-10-31, 1987-09-13..10-12, Mar-Apr 1990, Nov 2019
# and after 2025-10-31; read as 0 export it gave Granby / Windy Gap Q_NAT2 down to -455 cfs for 135 days
# (Nov 2002 - Mar 2003; Granby drew down ~90,000 af) and propagated to Kremmling and Dotsero.
GAP_MISSING_DIVERSIONS = ['div_0078_interbasin']


# --------------------------------------------------------------------------
# Hydrology helpers (from workflow.py)
# --------------------------------------------------------------------------
def glover_unit_response(t_days, a_ft, T_sqft_day, S):
    """Fraction of a recharge pulse returning to the stream on day t (Glover).

    Day t's weight is the volume returned between t - 0.5 and t + 0.5 days (day 0: 0 to 0.5),
    from the cumulative Glover return erfc(a / (2 sqrt(D t))), D = T/S. Until 2026-12-14 this
    sampled the return-rate curve once per day: at short timescales (a^2 S/T of a few days or
    less) most of the return falls between samples, and normalizing the kernel moved that water
    into the long t^-1.5 tail. At production timescales (tens to hundreds of days) the two agree
    closely."""
    t = np.asarray(t_days, dtype=float)
    D = T_sqft_day / S

    def returned_by(x):   # cumulative fraction returned by time x (days)
        x = np.maximum(np.asarray(x, dtype=float), 0.0)
        out = np.zeros_like(x)
        pos = x > 0
        out[pos] = [math.erfc(v) for v in a_ft / (2 * np.sqrt(D * x[pos]))]
        return out

    return np.where(t >= 0, returned_by(t + 0.5) - returned_by(t - 0.5), 0.0)


def lag_return_flow(rf_series, kernel):
    """Return flow reaching the stream: SURFACE_RETURN_FRAC on the same day, the rest
    convolved with the (normalized) Glover kernel."""
    rf = np.asarray(rf_series, dtype=float)
    return (SURFACE_RETURN_FRAC * rf
            + (1 - SURFACE_RETURN_FRAC) * apply_glover_warmup(rf, kernel, warmup_years=3, cycle_days=365))


def apply_glover_warmup(rf_series, kernel, warmup_years=3, cycle_days=365):
    """Convolve return flows with the kernel, prepending repeated first-year cycles as warm-up."""
    cycle_length = min(cycle_days, len(rf_series))
    warmup_prefix = np.tile(rf_series[:cycle_length], warmup_years)
    extended = np.concatenate([warmup_prefix, rf_series])
    lagged = np.convolve(extended, kernel, mode='full')
    off = len(warmup_prefix)
    return lagged[off: off + len(rf_series)]


def recompute_irrigation(df, cu_old, cu_new, a_ft):
    """Redo the standard method's irrigation step with a new CU factor and Glover distance.

    Used by the app (user-adjusted parameters) on a timeseries/<gage>.parquet table. Needs only
    the app columns: irrigation_cfs (= -cu_old * diversion), Q_NAT_cfs, Q_CU_cfs and, where the
    basin has trigger reservoirs, storage_change_cfs. Same algebra as naturalize_gage:
    Q_NAT2 = (Q_NAT - irrigation CU) + diversion - Glover-lagged return flow + storage change
    (not floored at 0). Returns a copy with irrigation_cfs, Q_CU_cfs, Q_NAT_cfs, Q_NAT2_cfs replaced.
    Only valid for standard-method basins (not below reservoirs).
    """
    df = df.copy()
    if 'irrigation_cfs' not in df.columns or not cu_old:
        return df
    irr_old = df['irrigation_cfs']
    diversion = -irr_old / cu_old                     # raw irrigation diversion (positive)
    q_noag = df['Q_NAT_cfs'] + irr_old                # natural flow without the irrigation terms
    irr_new = -cu_new * diversion
    kernel = glover_unit_response(np.arange(GLOVER_MAX_LAG_DAYS), a_ft, GLOVER_T, GLOVER_S)
    if np.sum(kernel) > 0:
        kernel = kernel / np.sum(kernel)
    rf = (diversion * (1 - cu_new)).fillna(0).values
    lagged = lag_return_flow(rf, kernel)
    df['irrigation_cfs'] = irr_new
    df['Q_CU_cfs'] = df['Q_CU_cfs'] - irr_old + irr_new
    df['Q_NAT_cfs'] = q_noag - irr_new
    dS = df['storage_change_cfs'] if 'storage_change_cfs' in df.columns else 0
    df['Q_NAT2_cfs'] = q_noag + diversion - lagged + dS
    return df


def mass_balance_compare(s1, s2):
    """sum(s1) / sum(s2) over dates where both are non-null."""
    combined = pd.concat([s1, s2], axis=1, join="inner").dropna()
    sum_s2 = combined.iloc[:, 1].sum()
    if sum_s2 == 0:
        return 'division by zero'
    return combined.iloc[:, 0].sum() / sum_s2


def route_streamflow_muskingum_cfs(s_cfs, upstream_gage, downstream_gage, dm, a=0.5, b=0.4, x=0.2):
    """Route a daily cfs series from an upstream to a downstream gage (hourly Muskingum).

    Velocity v = a * Q**b (m/s) uses the series mean; distances come from the
    in-stream distance matrix `dm` (km; rows upstream, columns downstream).
    """
    CFS_TO_CMS = 0.028316847
    CMS_TO_CFS = 1.0 / CFS_TO_CMS

    if upstream_gage == downstream_gage:
        return s_cfs.copy()
    try:
        distance_km = dm.loc[upstream_gage, downstream_gage]
    except KeyError:
        raise KeyError(f"Upstream gage '{upstream_gage}' and downstream gage '{downstream_gage}' "
                       f"not found in distance matrix.")
    if pd.isna(distance_km) or distance_km <= 0:
        raise ValueError(f"Invalid distance ({distance_km} km) between {upstream_gage} and {downstream_gage}.")

    distance_m = distance_km * 1000.0
    dt_sec = 3600.0

    hourly_s = s_cfs.resample('h').ffill(limit=24)
    routed_hourly = pd.Series(index=hourly_s.index, dtype=float)
    block_groups = hourly_s.groupby((hourly_s.isna() != hourly_s.isna().shift()).cumsum())

    for _, sub_series in block_groups:
        if sub_series.isna().any():
            continue
        inflow = (sub_series * CFS_TO_CMS).values
        n = len(inflow)
        outflow = np.zeros(n)
        if n > 0:
            outflow[0] = inflow[0]   # signed: natural flow may be negative (no floor since 2026-12-14)

        # v = a*Q**b expects Q in cms. workflow.py used the cfs mean (v ~4.2x too fast);
        # fixed 2026-12-08.
        q_mean = s_cfs.mean() * CFS_TO_CMS
        v = a * (q_mean ** b)
        K = distance_m / v
        for i in range(1, n):
            denom = 2 * K * (1 - x) + dt_sec
            if denom <= 0:
                C0, C1, C2 = 0.0, 1.0, 0.0
            else:
                C0 = (-2 * K * x + dt_sec) / denom
                C1 = (2 * K * x + dt_sec) / denom
                C2 = (2 * K * (1 - x) - dt_sec) / denom
            outflow[i] = C0 * inflow[i] + C1 * inflow[i - 1] + C2 * outflow[i - 1]
        routed_hourly.loc[sub_series.index] = outflow * CMS_TO_CFS

    return routed_hourly.resample('D').mean().reindex(s_cfs.index)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_diversion_sites(basins_crs):
    """Diversion points, with intrabasin deliveries duplicated as 'transbasin' imports.

    If an intrabasin transfer delivers to another sub-basin within UCOL, it is a
    transbasin import for that sub-basin. For a large basin containing both ends,
    the intrabasin consumptive use cancels out with the transbasin import.
    """
    import geopandas as gpd
    if C.DIVERSION_MASTER_CSV.exists():
        dvrs = pd.read_csv(C.DIVERSION_MASTER_CSV, dtype=str)   # all text, as gpd.read_file gave
        dvrs_intra = dvrs[dvrs['siteUse'] == 'intrabasin'].copy()
        dvrs_intra['siteUse'] = 'transbasin'
        dvrs_intra['origin_decLat'] = dvrs_intra['decLat']
        dvrs_intra['origin_decLong'] = dvrs_intra['decLong']
        dvrs_intra['decLat'] = dvrs_intra['dest_decLat']
        dvrs_intra['decLong'] = dvrs_intra['dest_decLong']
        dvrs_intra['siteID'] = dvrs_intra['siteID'].str.replace('intrabasin', 'transbasin')
        dvrs_intra['siteName'] = dvrs_intra['siteName'] + '_delivery_point'
        dvrs = pd.concat([dvrs, dvrs_intra])
        dvrs = C.df_to_geodataframe(dvrs, lat_col='decLat', lon_col='decLong').to_crs(epsg=C.PROJ_CRS)
        dvrs.to_parquet(C.DIVERSION_MASTER_PARQUET)      # app map layer
    else:
        print(f"note: {C.DIVERSION_MASTER_CSV} not found; using existing {C.DIVERSION_MASTER_PARQUET.name}")
        dvrs = gpd.read_parquet(C.DIVERSION_MASTER_PARQUET)
    return dvrs.to_crs(basins_crs)


def load_irrigation_efficiency(basin_ids):
    """Area-weighted irrigation efficiency per basin; basins without data get the median."""
    irr = pd.read_csv(C.IRRIGATION_PATH, dtype={'basin_id': str}).set_index('basin_id')
    irr['ie'] = ((irr['pct_flood'] / 100) * FLOOD_EFF + (irr['pct_sprinkler'] / 100) * SPRINK_EFF
                 + (irr['pct_drip'] / 100) * DRIP_EFF)
    med_ie = irr['ie'].median()
    return irr['ie'].reindex(basin_ids).fillna(med_ie)


def load_glover_distance(basin_ids):
    """Glover distance to stream (ft) per basin; basins with no mapped irrigation get the median.

    Also returns the mapped irrigated area (km2, NaN where the median was used)."""
    d = pd.read_csv(C.DIST2STREAM_PATH, dtype={'gage': str})
    d['gage'] = d['gage'].apply(C.fix_gage_id)
    d = d.set_index('gage').reindex(basin_ids)
    a_ft = d['mean_dist_ft']
    return a_ft.fillna(a_ft.median()), d['irrigated_km2'].where(a_ft.notna())


def load_usbr_natural_flows():
    """USBR monthly natural flows (acre-feet/month) as mean cfs, WY1980-2020."""
    brdf = pd.read_csv(C.USBR_NAT_FLOWS_PATH, encoding='utf-8-sig')
    brdf = brdf.rename(columns={col: C.fix_gage_id(col) for col in brdf.columns})
    brdf["date"] = pd.to_datetime(brdf["date"], format="%m/%y")
    days_in_month = brdf['date'].dt.days_in_month
    water_cols = [col for col in brdf.columns if col != "date"]
    # (acre-feet * 43,560 sq ft/acre) / (days in month * 86,400 sec/day)
    brdf[water_cols] = brdf[water_cols].apply(lambda col: (col * 43560.0) / (days_in_month * 86400.0))
    brdf = brdf.drop_duplicates(subset='date', keep='last')
    brdf = brdf[(brdf.date.dt.year > 1979) & (brdf.date.dt.year < 2021)]
    return brdf.set_index('date')


def load_storage():
    """Trigger reservoirs and their storage change.

    Returns (sites, dS, has): sites = storage_reservoirs.csv as points (EPSG:5070) with swing_af
    (storage.median_annual_swing); dS = daily storage change (cfs, + = filling) per site name
    (storage.storage_change_cfs: QC, USBR delta storage, every gap interpolated, daily difference;
    NaN outside the record); has = water year x site, True when the site has storage on
    >= STORAGE_YEAR_MIN_FRAC of the days (storage.storage_present: gaps count only up to the old
    200 / 30-day fill limits), or the year is before a FIRST_FILL reservoir's record."""
    import geopandas as gpd
    import storage as ST   # imported here: the app imports this module without requests
    sites = pd.read_csv(C.STORAGE_SITES_PATH)
    sites = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat),
                             crs=4326).to_crs(C.PROJ_CRS)
    if not C.STORAGE_PATH.exists():
        raise FileNotFoundError(f"{C.STORAGE_PATH} not found; run update_inputs.py --only storage")
    raw = pd.read_parquet(C.STORAGE_PATH)
    raw.index = pd.to_datetime(raw.index)
    missing = sorted(set(sites['name']) - set(raw.columns))
    if missing:
        print(f"WARNING: no storage record for {missing}; their storage change is missing")
    dsr = pd.read_parquet(C.STORAGE_DS_PATH) if C.STORAGE_DS_PATH.exists() else pd.DataFrame()
    dsr.index = pd.to_datetime(dsr.index)
    days = pd.date_range(C.START_DATE, C.end_date())
    dS, present, swing = {}, {}, {}
    for _, r in sites.iterrows():
        n = r['name']
        if n not in raw.columns:
            dS[n], present[n], swing[n] = pd.Series(dtype=float), pd.Series(dtype=bool), np.nan
            continue
        t = ST.qc_storage(raw[n], r['capacity_af'], dsr[n] if n in dsr.columns else None)
        dS[n] = ds_resolution_filter(ST.storage_change_cfs(None, t=t), storage_resolution_cfs(raw[n]))
        present[n] = ST.storage_present(None, t=t)
        swing[n] = ST.median_annual_swing(None, min_frac=STORAGE_YEAR_MIN_FRAC, t=t)
    dS = pd.DataFrame(dS).reindex(days)
    present = pd.DataFrame(present).reindex(days).fillna(False).astype(bool)
    sites['swing_af'] = sites['name'].map(swing)
    wyi = dS.index.year + (dS.index.month >= 10)
    has = present.groupby(wyi).mean() >= STORAGE_YEAR_MIN_FRAC
    for n in FIRST_FILL:
        first = dS[n].first_valid_index() if n in dS.columns else None
        if first is not None:
            has.loc[has.index < first.year + (first.month >= 10), n] = True
    return sites, dS, has


def load_unmonitored_reservoirs(sites):
    """GRanD reservoirs with no storage record (no trigger reservoir within PAIR_DIST_M), EPSG:5070:
    name, cap_af (GRanD CAP_MCM), year_dam."""
    import geopandas as gpd
    g = gpd.read_parquet(C.GRAND_DAMS_PATH).to_crs(C.PROJ_CRS)
    g = g[g['GRAND_ID'] > 0]
    near = g.geometry.apply(lambda p: sites.distance(p).min())
    g = g[near > PAIR_DIST_M]
    name = g['RES_NAME'].where(g['RES_NAME'] != '', g['DAM_NAME'])
    return gpd.GeoDataFrame({'name': name.values, 'cap_af': g['CAP_MCM'].clip(lower=0).values * 810.7132,
                             'year_dam': g['YEAR_DAM'].values}, geometry=g.geometry.values, crs=C.PROJ_CRS)


def trigger_dam_years(sites):
    """{trigger reservoir: year its dam was built}: GRanD YEAR_DAM of the nearest GRanD dam within
    PAIR_DIST_M, else DAM_YEAR_MANUAL; reservoirs with neither are left out (always count)."""
    import geopandas as gpd
    g = gpd.read_parquet(C.GRAND_DAMS_PATH).to_crs(C.PROJ_CRS)
    g = g[(g['GRAND_ID'] > 0) & (g['YEAR_DAM'] > 0)]
    j = gpd.sjoin_nearest(sites[['name', 'geometry']], g[['YEAR_DAM', 'geometry']], distance_col='m')
    j = j[j['m'] <= PAIR_DIST_M].sort_values('m').drop_duplicates('name')
    return {**dict(zip(j['name'], j['YEAR_DAM'].astype(int))), **DAM_YEAR_MANUAL}


def storage_resolution_cfs(s):
    """Measurement resolution of a raw storage record (cfs): DS_RES_QUANTILE quantile of its non-zero
    |daily change| (af), from 2010 on when that has > 365 such days, else the whole record."""
    d = s.diff().abs()
    nz = d[(d > 0) & d.notna()]
    recent = nz.loc['2010':]
    nz = recent if len(recent) > 365 else nz
    return float(nz.quantile(DS_RES_QUANTILE)) / 1.98347 if len(nz) else np.nan


def ds_resolution_filter(ds, q_cfs, win=DS_RES_WIN, k=DS_RES_K, min_run=DS_RES_MIN_RUN):
    """Volume-conserving, edge-preserving filter of daily storage change (cfs; see DS_RES_QUANTILE).
    base = win-day centered running median; r = ds - base; runs >= min_run days with |r| > k x q_cfs
    (one sign) are events, extended while r keeps that sign; out = base + r on event days + win-day
    running mean of r elsewhere. NaN where ds is NaN."""
    if not np.isfinite(q_cfs) or ds.notna().sum() < win:
        return ds
    base = ds.rolling(win, center=True, min_periods=1).median()
    r = (ds - base).values
    big = np.nan_to_num(np.abs(r) > k * q_cfs, nan=False).astype(bool)
    sgn = np.sign(np.nan_to_num(r))
    ev = np.zeros(len(ds), bool)
    i, n = 0, len(ds)
    while i < n:
        if big[i]:
            j = i
            while j + 1 < n and big[j + 1] and sgn[j + 1] == sgn[i]:
                j += 1
            if j - i + 1 >= min_run:
                a, b = i, j
                while a - 1 >= 0 and sgn[a - 1] == sgn[i]:
                    a -= 1
                while b + 1 < n and sgn[b + 1] == sgn[i]:
                    b += 1
                ev[a:b + 1] = True
            i = j + 1
        else:
            i += 1
    rr = pd.Series(r, index=ds.index)
    out = base + rr.where(ev, 0.0) + rr.where(~ev, 0.0).rolling(win, center=True, min_periods=1).mean()
    return out.where(ds.notna())


def ds_muskingum_coefs(K_s, dt=3600.0, x=DS_MUSK_X):
    den = 2 * K_s * (1 - x) + dt
    return (-2 * K_s * x + dt) / den, (2 * K_s * x + dt) / den, (2 * K_s * (1 - x) - dt) / den


def route_storage_change(ds_cfs, dist_km, q_cfs, a=0.5, b=0.4):
    """Route one reservoir's daily storage change (cfs, no NaN) dist_km to a gage (see ROUTE_STORAGE).

    Hourly linear Muskingum; K switches between the low-flow and high-flow value at day boundaries,
    carrying the routing state across. Returns (routed daily series, K_low days, K_high days)."""
    from scipy.signal import lfilter
    qs = q_cfs.rolling(DS_FLOW_SMOOTH_DAYS, center=True, min_periods=1).mean().ffill().bfill()
    high = (qs >= qs.median()).values
    K = {}
    for k, sel in (('low', ~high), ('high', high)):
        q = max((qs[sel].mean() if sel.any() else qs.mean()) / C.CMS_TO_CFS, DS_MIN_Q_CMS)
        K[k] = dist_km * 1000.0 / (a * q ** b)          # seconds
    if dist_km <= 0:
        return ds_cfs.copy(), 0.0, 0.0
    h = np.repeat(ds_cfs.values.astype(float), 24)
    hh = np.repeat(high, 24)
    out = np.empty_like(h)
    edges = np.r_[0, np.flatnonzero(np.diff(hh.astype(int))) + 1, len(h)]
    x = DS_MUSK_X
    xprev = yprev = h[0]                                # steady start
    kprev = None
    for i0, i1 in zip(edges[:-1], edges[1:]):
        k = K['high' if hh[i0] else 'low']
        if kprev is not None:
            # keep reach storage S = K (x I + (1 - x) O) unchanged when K switches (volume conserving)
            yprev = (kprev / k * (x * xprev + (1 - x) * yprev) - x * xprev) / (1 - x)
        c0, c1, c2 = ds_muskingum_coefs(k)
        out[i0:i1], _ = lfilter([c0, c1], [1.0, -c2], h[i0:i1], zi=[c1 * xprev + c2 * yprev])
        xprev, yprev, kprev = h[i1 - 1], out[i1 - 1], k
    return (pd.Series(out.reshape(-1, 24).mean(axis=1), index=ds_cfs.index),
            K['low'] / 86400, K['high'] / 86400)


def basin_storage_change(res_names, gage, df, inp):
    """(routed sum, same-day sum, routing info) of the trigger reservoirs' storage change at gage."""
    same = inp['storage_dS'][res_names].reindex(df.index).fillna(0)
    if not ROUTE_STORAGE:
        return same.sum(axis=1), same.sum(axis=1), ''
    dist, sites, gpts = inp['res_dist'], inp['storage_sites'].set_index('name'), inp['gage_points']
    total, info = pd.Series(0.0, index=df.index), []
    for r in res_names:
        L = dist.at[r, gage] if (r in dist.index and gage in dist.columns) else np.nan
        how = 'nhd'
        if pd.isna(L):
            L, how = sites.geometry[r].distance(gpts[gage]) / 1000.0, 'line'
        if L < DS_ROUTE_MIN_KM:
            total = total + same[r]
            info.append(f'{r}:{L:.1f}km:not routed')
            continue
        routed, klo, khi = route_storage_change(same[r], L, df['Q_cfs'])
        total = total + routed
        info.append(f'{r}:{L:.1f}km{"(line)" if how == "line" else ""}:K{klo:.2f}/{khi:.2f}d')
    return total, same.sum(axis=1), ';'.join(info)


def negative_blocks(neg, x=NEG_SMOOTH_DAYS):
    """(start, end) positions: each run of `neg` days from its first day to its last + x - 1,
    overlapping blocks merged."""
    idx = np.flatnonzero(neg.fillna(False).values)
    n = len(neg)
    blocks, start, end = [], None, None
    for i in idx:
        if start is None or i > end:
            if start is not None:
                blocks.append((start, end))
            start, end = i, i
        end = max(end, min(i + x - 1, n - 1))
    if start is not None:
        blocks.append((start, end))
    return blocks


def block_mean(s, blocks):
    """s with each block set to its mean (volume kept); blocks with a missing value are left alone."""
    out, v = s.copy(), s.values
    for a, b in blocks:
        seg = v[a:b + 1]
        if np.isfinite(seg).all():
            out.iloc[a:b + 1] = seg.mean()
    return out


def load_evap(res_name):
    path = C.EVAP_DIR / f"{res_name}.parquet"
    evap = pd.read_parquet(path)
    evap['date'] = pd.to_datetime(evap['date'])
    evap_col = f'evap_{res_name}'
    return evap.set_index('date').rename(columns={'E_volume (m3)': evap_col})[[evap_col]]


def load_diversion_gap_days(cols):
    """{column: DatetimeIndex of days with no value in the site's raw download} (GAP_MISSING_DIVERSIONS)."""
    sites = pd.read_csv(C.DIVERSION_PROC_DIR / "combined_diversion_sites.csv")
    sites['col'] = [f"div_{int(s):04d}_{u}" for s, u in zip(sites['shortID'], sites['siteUse'])]
    sites = sites.set_index('col')
    days = pd.date_range(C.START_DATE, C.end_date())
    out = {}
    for c in cols:
        if c not in sites.index:
            print(f"WARNING: {c} not in combined_diversion_sites.csv; its gaps are not marked")
            continue
        r = pd.read_csv(C.DIVERSION_RAW_DIR / sites.at[c, 'siteFolder'] / sites.at[c, 'siteFile'])
        r['date'] = pd.to_datetime(r['date'])
        v = pd.to_numeric(r['discharge_cfs'], errors='coerce').groupby(r['date']).max()
        out[c] = days[v.reindex(days).isna().values]
        print(f"  {c}: {len(out[c])} unreported days marked missing")
    return out


def load_storage_evap(sites, days):
    """Daily evaporation (cfs, + = loss) per trigger reservoir (DRI, else EVAP_CURVE): each DRI reservoir point goes to
    its nearest trigger reservoir (all 38 match by name, 0.1-60 km apart: long reservoirs such as
    Powell, Flaming Gorge and Navajo have distant points). Returns (DataFrame on days, {DRI: trigger})."""
    import geopandas as gpd
    ev = gpd.read_parquet(C.EVAP_RESERVOIRS_PATH).to_crs(C.PROJ_CRS)
    ev['RES_NAME'] = ev['RES_NAME'].str.replace(' ', '_')
    j = gpd.sjoin_nearest(ev[['RES_NAME', 'geometry']], sites[['name', 'geometry']])
    j = j.drop_duplicates('RES_NAME')
    out, match = {}, {}
    for _, r in j.iterrows():
        try:
            e = load_evap(r['RES_NAME']).iloc[:, 0]
        except FileNotFoundError:
            print(f"  no evap file for {r['RES_NAME']}")
            continue
        e = e.groupby(level=0).sum().reindex(days) * (35.3146667 / 86400)   # m3/day -> cfs
        out[r['name']] = e if r['name'] not in out else out[r['name']].add(e, fill_value=0)
        match[r['RES_NAME']] = r['name']
    if EVAP_CURVE:
        if C.ELEV_CURVE_EVAP_PATH.exists():
            cur = pd.read_parquet(C.ELEV_CURVE_EVAP_PATH)
            cur.index = pd.to_datetime(cur.index)
            add = [c for c in cur.columns if c not in out and c not in EVAP_CURVE_SKIP]
            for c in add:
                out[c] = cur[c].reindex(days)
            print(f"  elevation-curve evaporation for {len(add)} trigger reservoirs without DRI "
                  f"(skipped natural lakes: {sorted(EVAP_CURVE_SKIP & set(cur.columns))})")
        else:
            print(f"WARNING: {C.ELEV_CURVE_EVAP_PATH} not found (run elev_curve_evap.py); "
                  f"reservoirs without DRI get no evaporation")
    return pd.DataFrame(out, index=days), match


def load_inputs():
    import geopandas as gpd
    for p in [C.STREAMFLOW_PATH, C.DIVERSIONS_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run pipeline/update_inputs.py first")

    inp = {}

    basins = gpd.read_parquet(C.BASINS_PATH)
    basins.geometry = basins.geometry.to_crs(C.PROJ_CRS)
    basins['area_m2'] = basins.area
    basins['area_km2'] = basins['area_m2'] / 1E6
    gages = gpd.read_parquet(C.GAGES_PATH)
    inp['name_dict'] = gages['name'].to_dict()

    # streamflow (cms), gap-filled the same way as the per-gage loop
    flow = pd.read_parquet(C.STREAMFLOW_PATH)
    flow.index = pd.to_datetime(flow.index).normalize()
    flow = flow.loc[:C.end_date()]      # complete water years only
    flow = flow.rename(columns={c: C.fix_gage_id(c) for c in flow.columns})
    inp['flow'] = C.fill_discharge_data(flow, col_names=flow.columns, winter_method=FLOW_WINTER_FILL)
    for g in NO_FILL_GAGES & set(flow.columns):
        inp['flow'][g] = flow[g]
        inp['flow'][f'{g}_filled'] = False

    dvrs = load_diversion_sites(basins.crs)
    inp['joined'] = gpd.sjoin(dvrs, basins, how="inner", predicate="within")

    evap = gpd.read_parquet(C.EVAP_RESERVOIRS_PATH).to_crs(epsg=C.PROJ_CRS)
    evap['RES_NAME'] = evap['RES_NAME'].str.replace(' ', '_')
    inp['evap_joined'] = gpd.sjoin(evap, basins, how="inner", predicate="within")

    inp['ie'] = load_irrigation_efficiency(basins.index)
    inp['glover_a_ft'], inp['irrigated_km2'] = load_glover_distance(basins.index)

    dm = pd.read_csv(C.DIST_MATRIX_PATH, dtype={'gage': str})
    dm['gage'] = dm['gage'].apply(C.fix_gage_id)
    inp['dm'] = dm.set_index('gage')

    dvrsFlow = pd.read_parquet(C.DIVERSIONS_PATH)
    dvrsFlow.index = pd.to_datetime(dvrsFlow.index)
    for col, days in SMOOTH_DIVERSIONS.items():   # manual change 9 (CLAUDE.md)
        if col in dvrsFlow.columns:
            dvrsFlow[col] = dvrsFlow[col].rolling(days, center=True, min_periods=1).mean().where(
                dvrsFlow[col].notna())
        else:
            print(f"note: SMOOTH_DIVERSIONS column {col} has no record")
    # dvrsFlow has no "transbasin" columns since we made them up: duplicate intrabasin ones
    trans = {col.replace('intrabasin', 'transbasin'): dvrsFlow[col]
             for col in dvrsFlow.columns if 'intrabasin' in col}
    inp['dvrsFlow'] = pd.concat([dvrsFlow, pd.DataFrame(trans)], axis=1)

    inp['brdf'] = load_usbr_natural_flows()
    inp['div_gap_days'] = load_diversion_gap_days(GAP_MISSING_DIVERSIONS)
    inp['storage_sites'], inp['storage_dS'], inp['storage_has'] = load_storage()
    inp['unmonitored'] = load_unmonitored_reservoirs(inp['storage_sites'])
    inp['dam_year'] = trigger_dam_years(inp['storage_sites'])
    print(f"unmonitored GRanD reservoirs: {len(inp['unmonitored'])} ({', '.join(inp['unmonitored']['name'])})")
    if EVAP_IN_STORAGE:
        # reservoir evaporation joins its trigger reservoir's storage change (after the noise smoothing,
        # before routing): a storage drop that is only evaporation then nets to ~0 in natural flow
        inp['storage_evap'], _ = load_storage_evap(inp['storage_sites'], inp['storage_dS'].index)
        inp['storage_dS'] = inp['storage_dS'].add(inp['storage_evap'], fill_value=0)

    inp['basins'] = basins[~basins.index.isin(EXCLUDED_BASINS)]
    inp['storage_dS_raw'] = inp['storage_dS'].copy()
    inp['res_dist'] = (pd.read_csv(C.RES_GAGE_DIST_PATH, index_col=0, dtype={'reservoir': str})
                       if C.RES_GAGE_DIST_PATH.exists() else pd.DataFrame())
    inp['res_dist'].columns = [C.fix_gage_id(c) for c in inp['res_dist'].columns]
    gp = gpd.read_parquet(C.GAGES_PATH).to_crs(C.PROJ_CRS)
    inp['gage_points'] = pd.Series(gp.geometry.values, index=[C.fix_gage_id(i) for i in gp.index])
    inp['res_qc_gage'] = storage_qc_gages(inp['storage_sites'], inp['basins'], inp['flow'].columns)
    inp['res_transfers'] = transfer_reservoir_pairs(inp['storage_sites'], inp['dvrsFlow'].columns)
    return inp


def transfer_reservoir_pairs(sites, div_cols):
    """{reservoir: [diversion columns]}: interbasin/intrabasin intakes within PAIR_DIST_M of a trigger
    reservoir (nearest one; its NHD polygon when the trigger point is within 500 m of one, else the
    point). Intrabasin columns bring their transbasin (delivery) twin. Manual change 9, CLAUDE.md."""
    import geopandas as gpd
    m = pd.read_csv(C.DIVERSION_MASTER_CSV, dtype=str) if C.DIVERSION_MASTER_CSV.exists() else \
        gpd.read_parquet(C.DIVERSION_MASTER_PARQUET).drop(columns='geometry')
    m = m[m['siteUse'].isin(['interbasin', 'intrabasin'])].drop_duplicates('shortID')
    pts = gpd.GeoSeries(gpd.points_from_xy(m.decLong.astype(float), m.decLat.astype(float)),
                        crs=4326).to_crs(C.PROJ_CRS)
    s = sites.to_crs(C.PROJ_CRS).reset_index(drop=True)
    poly = gpd.read_parquet(C.RESERVOIRS_PATH).to_crs(C.PROJ_CRS).reset_index(drop=True)
    near = gpd.sjoin_nearest(s[['geometry']], poly[['geometry']], distance_col='d')
    near = near[~near.index.duplicated()]
    shape = [poly.geometry[near.loc[i, 'index_right']] if near.loc[i, 'd'] < 500 else s.geometry[i]
             for i in s.index]
    shape = gpd.GeoSeries(shape, crs=C.PROJ_CRS)
    pairs = {}
    for (_, r), p in zip(m.iterrows(), pts):
        d = shape.distance(p)
        if d.min() > PAIR_DIST_M:
            continue
        col = f"div_{int(r['shortID']):04d}_{r['siteUse']}"
        if col not in div_cols or col in SMOOTH_DIVERSIONS:
            continue
        cols = [col] + ([col.replace('intrabasin', 'transbasin')] if r['siteUse'] == 'intrabasin' else [])
        pairs.setdefault(s.loc[d.idxmin(), 'name'], []).extend(c for c in cols if c in div_cols)
    print(f"transfers paired with trigger reservoirs (<= {PAIR_DIST_M} m): "
          + "; ".join(f"{k}: {','.join(c for c in v if 'transbasin' not in c)}" for k, v in pairs.items()))
    return pairs


def storage_qc_gages(sites, basins, flow_gages):
    """Each trigger reservoir's nearest downstream gage: the smallest basin containing it among gages
    with streamflow, not NO_NATURAL_FLOW. Its storage change is smoothed only there (NEG_SMOOTH_DAYS);
    larger basins use that series as is. Basins run smallest first, so it is ready for them."""
    b = basins[basins.index.isin(flow_gages) & ~basins.index.isin(list(NO_NATURAL_FLOW))]
    out = {}
    for _, r in sites.iterrows():
        inside = b[b.contains(r.geometry)]
        if len(inside):
            out[r['name']] = inside['area_m2'].idxmin()
    return out


# --------------------------------------------------------------------------
# Per-gage naturalization
# --------------------------------------------------------------------------
def naturalize_gage(gage, inp, nat_store):
    """Naturalize one gage. `nat_store` holds final Q_NAT2_cfs of basins already done."""
    basins, flow, joined, dvrsFlow = inp['basins'], inp['flow'], inp['joined'], inp['dvrsFlow']
    evap_joined, brdf, dm, name_dict = inp['evap_joined'], inp['brdf'], inp['dm'], inp['name_dict']
    useDict = dict(USE_DICT)
    cu_types = useDict.keys()

    rd = {'gage': gage, 'name': name_dict[gage]}

    df = flow[[gage, f'{gage}_filled']].copy()
    df = df.rename(columns={gage: 'Q_cms', f'{gage}_filled': 'Q_filled_cfs'})
    # make another column that you won't fill
    df['Q_unfilled_cfs'] = np.where(df['Q_filled_cfs'], np.nan, df['Q_cms']) * C.CMS_TO_CFS
    # gaps were filled once in load_inputs. Until 2026-12-21 they were filled again here, which could
    # fill the May-Sep rest of a gap over the summer limit once its Oct-Apr part was filled.
    df['Q_cms_filled'] = False
    df['Q_cfs'] = df['Q_cms'] * C.CMS_TO_CFS

    # irrigation efficiency for this basin
    useDict['irrigation'] = inp['ie'].loc[gage] * -1
    rd['irr_cu_factor'] = inp['ie'].loc[gage]
    rd['glover_a_ft'] = inp['glover_a_ft'].loc[gage]
    rd['irrigated_km2'] = inp['irrigated_km2'].loc[gage]

    area = basins.loc[gage, 'area_m2']
    df['Q_mmd'] = (df['Q_cms'] * 86400000) / area
    df['area_m2'] = area

    df = df.asfreq('D')
    df['name'] = name_dict[gage]
    df['gage'] = gage
    df = df[df.index.year > 1980].copy()

    # USBR natural flows, if they exist
    if gage in brdf.columns:
        last_valid = brdf[gage].last_valid_index() + pd.offsets.MonthEnd(1)
        df_br = brdf[[gage]].reindex(df.index, method='ffill')
        df_br = df_br.rename(columns={gage: 'Q_NATUSBR_cfs'})
        df_br['Q_NATUSBR_cfs'] = np.where(df_br.index > last_valid, np.nan, df_br['Q_NATUSBR_cfs'])
        df = df.join(df_br)
    else:
        df['Q_NATUSBR_cfs'] = np.nan

    target_diversions = joined[joined['gage'] == gage]['siteID'].unique()
    target_evaps = evap_joined[evap_joined['gage'] == gage]['RES_NAME'].unique()

    # trigger reservoirs
    bgeom = basins.loc[gage, 'geometry']
    sites = inp['storage_sites']
    res_names = sites[sites.within(bgeom)]['name'].tolist()
    capacity = sites.set_index('name')['capacity_af']
    swing = sites.set_index('name')['swing_af'].fillna(capacity)
    rd['trigger_reservoirs'] = ';'.join(res_names)
    dS = inp['storage_dS'][res_names].reindex(df.index).fillna(0).sum(axis=1) if res_names else None

    # ---- diversions -> consumptive use ----
    if len(target_diversions) > 0:
        # drop diversions with BOTH intrabasin and transbasin points in this basin (they cancel)
        id_groups = defaultdict(list)
        for col in target_diversions:
            id_groups["_".join(col.split("_")[:2])].append(col)
        ids_to_remove = {bid for bid, cols in id_groups.items()
                         if any('intrabasin' in c for c in cols) and any('transbasin' in c for c in cols)}
        valid_cols = [col for col in target_diversions
                      if "_".join(col.split("_")[:2]) not in ids_to_remove]
        missing = [c for c in valid_cols if c not in dvrsFlow.columns]
        if missing:
            print(f"  {gage}: {len(missing)} diversion sites have no records: {missing}")
            valid_cols = [c for c in valid_cols if c in dvrsFlow.columns]

        if valid_cols:
            subset_dvrs = dvrsFlow[valid_cols].copy()
            cu_cols = []
            for col in valid_cols:
                multiplier = 0
                for usage, val in useDict.items():
                    if col.lower().endswith(usage):
                        multiplier = val
                        break
                cu_col_name = f"{col}_CU_cfs"
                subset_dvrs[cu_col_name] = subset_dvrs[col] * multiplier
                cu_cols.append(cu_col_name)

            for cu_type in cu_types:
                matched = [col for col in cu_cols if f'_{cu_type}_CU_cfs' in col]
                subset_dvrs[f'{cu_type}_cfs'] = subset_dvrs[matched].sum(axis=1) if matched else 0.0

            subset_dvrs['Q_CU_cfs'] = subset_dvrs[cu_cols].sum(axis=1)
            df = pd.merge(df, subset_dvrs, right_index=True, left_index=True, how='inner')

            # return flow
            if 'irrigation_cfs' in df.columns:
                df['irrigation_diversion_cfs'] = df['irrigation_cfs'] / useDict['irrigation'] * -1  # CU -> diversion
                df['irrigation_rf_cfs'] = df['irrigation_diversion_cfs'] * (1 - useDict['irrigation'] * -1)  # -> return flow
                kernel = glover_unit_response(np.arange(GLOVER_MAX_LAG_DAYS), rd['glover_a_ft'], GLOVER_T, GLOVER_S)
                if np.sum(kernel) > 0:
                    kernel = kernel / np.sum(kernel)
                rf_series = df['irrigation_rf_cfs'].fillna(0).values
                df['lagged_rf_cfs'] = lag_return_flow(rf_series, kernel)

    # ---- trigger reservoirs: storage change and evaporation ----
    if res_names:
        # routed to this gage (ROUTE_STORAGE); same-day sum kept in storage_change_raw_cfs
        df['storage_change_cfs'], df['storage_change_raw_cfs'], rd['storage_routing'] = \
            basin_storage_change(res_names, gage, df, inp)

    # natural flow before reservoir evaporation (weights for spreading it)
    q = df['Q_cfs'] - (df['Q_CU_cfs'] if 'Q_CU_cfs' in df.columns else 0)
    if 'irrigation_cfs' in df.columns:
        q = q + df['irrigation_cfs'] - df['irrigation_diversion_cfs'] + df['lagged_rf_cfs']
    if res_names:
        q = q + df['storage_change_cfs']

    # DRI evaporation only where the basin has a trigger reservoir; each water year's total is
    # spread over its days in proportion to the day's share of the year's natural flow
    if EVAP_IN_STORAGE:
        if res_names:
            ev = inp['storage_evap'].reindex(columns=res_names).reindex(df.index)
            df['evap_in_storage_cfs'] = ev.sum(axis=1, min_count=1)   # same day, + = loss (info only)
            rd['evap_reservoirs'] = ';'.join(ev.columns[ev.notna().any()])
    elif res_names and len(target_evaps) > 0:
        dfs = []
        for r in target_evaps:
            try:
                dfs.append(load_evap(r))
            except FileNotFoundError:
                print(f"  {gage}: no evap file for {r}")
        if dfs:
            evap_df = pd.concat(dfs, axis=1) * (-35.3146667 / 86400)   # m3/day -> negative cfs
            evap_daily = evap_df.sum(axis=1).reindex(df.index).fillna(0)
            df = df.join(evap_df.reindex(df.index))                       # per reservoir, DRI daily
            wyi = df.index.year + (df.index.month >= 10)
            w = q.clip(lower=0)
            w = w.where(w.groupby(wyi).transform('sum') > 0, 1.0)        # no flow: spread evenly
            w = w.where(q.notna(), 0.0)
            share = w / w.groupby(wyi).transform('sum')
            df['evap_cfs'] = evap_daily.groupby(wyi).transform('sum') * share.fillna(0)

    # ---- Q + CU ----
    cols = df.columns
    if 'evap_cfs' in cols and 'Q_CU_cfs' in cols:
        df['Q_NAT_cfs'] = df['Q_cfs'] - df['evap_cfs'] - df['Q_CU_cfs']
    elif 'evap_cfs' in cols:
        df['Q_NAT_cfs'] = df['Q_cfs'] - df['evap_cfs']
    elif 'Q_CU_cfs' in cols:
        df['Q_NAT_cfs'] = df['Q_cfs'] - df['Q_CU_cfs']
    else:
        df['Q_NAT_cfs'] = df['Q_cfs']

    # lagged return flows, storage change
    if 'irrigation_cfs' in cols:
        df['Q_NAT_noag'] = df['Q_NAT_cfs'] + df['irrigation_cfs']
        df['Q_NAT2_cfs'] = df['Q_NAT_noag'] - df['irrigation_diversion_cfs'] + df['lagged_rf_cfs']
    else:
        df['Q_NAT2_cfs'] = df['Q_NAT_cfs']
    if res_names:
        df['Q_NAT2_cfs'] = df['Q_NAT2_cfs'] + df['storage_change_cfs']
        # storage change QC at the reservoirs' nearest downstream gage (this one): volume-conserving
        # NEG_SMOOTH_DAYS block mean of each such reservoir's storage change where natural flow here is
        # <= 0, stored back for every larger basin; reservoirs QC'd upstream arrive already smoothed
        own = [r for r in res_names if inp['res_qc_gage'].get(r) == gage] if NEG_SMOOTHING else []
        rd['storage_qc_reservoirs'] = ';'.join(own)
        if own:
            neg = df['Q_NAT2_cfs'] <= 0
            blocks = negative_blocks(neg, NEG_SMOOTH_DAYS)
            for r in own:
                v = inp['storage_dS'][r].reindex(df.index)
                inp['storage_dS'].loc[df.index, r] = block_mean(v, blocks).values
            sm = basin_storage_change(res_names, gage, df, inp)[0]
            df['Q_NAT2_cfs'] = df['Q_NAT2_cfs'] + sm - df['storage_change_cfs']
            df['storage_change_cfs'] = sm
            # transfers taken out of these reservoirs: same blocks, same days (manual change 9)
            tcols = [c for r in own for c in inp['res_transfers'].get(r, [])]
            rd['transfers_smoothed'] = ';'.join(c for c in tcols if 'transbasin' not in c)
            dv = inp['dvrsFlow']
            days = df.index.intersection(dv.index)
            for c in tcols:
                old = dv[c].reindex(df.index)
                new = block_mean(old, blocks)
                dv.loc[days, c] = new.reindex(days).values
                if c in df.columns:                  # the transfer is in this basin: update its terms
                    use = next(u for u in useDict if c.lower().endswith(u))
                    dcu = ((new - old) * useDict[use]).fillna(0)
                    df[c] = new
                    for k in (f'{c}_CU_cfs', f'{use}_cfs', 'Q_CU_cfs'):
                        df[k] = df[k] + dcu
                    df['Q_NAT_cfs'] = df['Q_NAT_cfs'] - dcu
                    df['Q_NAT2_cfs'] = df['Q_NAT2_cfs'] - dcu
            rd['storage_neg_days_smoothed'] = int(neg.sum())
            rd['storage_days_changed'] = int(sum(b - a + 1 for a, b in blocks))
            rd['neg_days_after_smoothing'] = int((df['Q_NAT2_cfs'] <= 0).sum())
    # Not floored at 0 (since 2026-12-14): negative values show where the terms don't balance (lagged
    # return flow above winter flow, storage noise) instead of adding water. Both columns are kept
    # for the outputs that read them; they are now equal.
    # days a GAP_MISSING_DIVERSIONS record was not reported (filled as 0 by the gap fill): unknown
    gap_days = [inp['div_gap_days'][c] for c in inp['div_gap_days'] if c in df.columns]
    if gap_days:
        miss = df.index.isin(pd.DatetimeIndex(np.concatenate([d.values for d in gap_days])))
        df.loc[miss, ['Q_NAT_cfs', 'Q_NAT2_cfs']] = np.nan
        rd['diversion_gap_days'] = int(miss.sum())
    df['nat2_water_balance_unclipped_cfs'] = df['Q_NAT2_cfs']
    df['nat2_water_balance_cfs'] = df['Q_NAT2_cfs']
    df['nat_method'] = 'water_balance'

    # ---- reservoir basins: routing where the inflow gages allow it ----
    flow_af = df['Q_NAT2_cfs'].mean() * AF_PER_CFS_YEAR
    cap_pct = 100 * capacity[res_names].sum() / flow_af if flow_af > 0 else np.inf
    rd['storage_capacity_pct'] = cap_pct
    swing_pct = 100 * swing[res_names].sum() / flow_af if flow_af > 0 else np.inf
    rd['storage_swing_pct'] = swing_pct
    name = name_dict[gage].lower()
    routed = set()
    if swing_pct >= STORAGE_MISSING_MAX_PCT or ('below' in name and 'reservoir' in name):
        routed = reservoir_naturalize(gage, df, rd, basins.loc[[gage]], area, inp, nat_store)

    # ---- years with too much unmonitored reservoir capacity -> NaN (routed years too) ----
    wyi = df.index.year + (df.index.month >= 10)
    has = inp['storage_has']
    unmon = inp['unmonitored']
    unmon = unmon[unmon.within(bgeom)]
    rd['unmonitored_reservoirs'] = ';'.join(f"{n}:{int(y)}" for n, y in zip(unmon['name'], unmon['year_dam']))
    nan_years = []
    for y in sorted(set(wyi[df['Q_cfs'].notna().values]) | routed):
        miss = [n for n in res_names if not bool(has[n].get(y, False)) and n not in EVAP_CURVE_SKIP
                and inp['dam_year'].get(n, 0) < y]
        cap_missing = capacity[miss].sum() + unmon.loc[unmon['year_dam'] < y, 'cap_af'].sum()
        # mean natural flow <= 0: any unmonitored capacity is too much (it used to skip the test, so
        # McElmo Creek, negative at low irrigation efficiency, was estimated and routed downstream)
        if cap_missing > 0 and (flow_af <= 0 or 100 * cap_missing / flow_af >= UNMONITORED_MAX_PCT):
            nan_years.append(y)
    rd['wy_nan_routed'] = len(set(nan_years) & routed)
    if nan_years:
        sel = np.isin(wyi, nan_years)
        df.loc[sel, 'Q_NAT2_cfs'] = np.nan
        df.loc[sel, 'nat_method'] = 'none'
        print(f'  {gage}: {len(nan_years)} water years without enough storage data -> NaN')
    if gage in NO_NATURAL_FLOW:
        print(f'  {gage}: no natural flow ({NO_NATURAL_FLOW[gage]})')
        nat_cols = [c for c in df.columns if c.startswith(('Q_NAT_', 'Q_NAT2_', 'nat2_'))
                    and c != 'Q_NATUSBR_cfs']
        df[nat_cols] = np.nan
        rd['no_natural_flow'] = NO_NATURAL_FLOW[gage]
    df.loc[df['Q_NAT2_cfs'].isna(), 'nat_method'] = 'none'
    full = df.groupby(wyi)['nat_method'].agg(lambda m: m.mode().iloc[0])
    rd['wy_routing'] = int((full == 'routing').sum())
    rd['wy_water_balance'] = int((full == 'water_balance').sum())
    rd['wy_nan_storage'] = len(nan_years)

    # ---- comparison with USBR ----
    monthly_df = df[['Q_NAT2_cfs', 'Q_NATUSBR_cfs']].dropna().resample('MS').mean()
    obs, sim = monthly_df['Q_NATUSBR_cfs'], monthly_df['Q_NAT2_cfs']
    with np.errstate(divide='ignore', invalid='ignore'):
        rd['nse'] = 1 - (np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2))
        rd['pbias'] = 100 * (np.sum(sim - obs) / np.sum(obs))
    rd['obs/nat'] = mass_balance_compare(df['Q_cfs'], df['Q_NAT_cfs'])
    rd['obs/nat2'] = mass_balance_compare(df['Q_cfs'], df['Q_NAT2_cfs'])
    rd['nat2/natusbr'] = mass_balance_compare(df['Q_cfs'], df['Q_NATUSBR_cfs'])
    rd['n_diversions'] = len(target_diversions)

    return df.asfreq('D'), rd


def hybrid_noise_sigma(L):
    """Robust SD (1.4826 MAD / sqrt 2) of L's day-to-day changes per calendar month, mapped to each day."""
    d = L.diff()
    sig = d.groupby(L.index.month).apply(
        lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) / np.sqrt(2) if x.notna().any() else np.nan)
    return pd.Series(L.index.month.map(sig).values.astype(float), index=L.index)


def hybrid_local_filter(L, win=HYBRID_WIN, k=HYBRID_K, min_run=HYBRID_MIN_RUN):
    """Filtered leftover water balance (see HYBRID_WIN). Returns a DataFrame: base (running median),
    sigma, event (bool), E (event excess, kept daily), rest (running mean of L - E), out (rest + E).
    NaN in L stays NaN in out."""
    sig = hybrid_noise_sigma(L)
    base = L.rolling(win, center=True, min_periods=win // 3).median()
    ex = (L - base).values
    hit = np.nan_to_num(ex > k * sig.values, nan=False).astype(bool)
    pos = np.nan_to_num(ex > 0, nan=False).astype(bool)
    ev = np.zeros(len(L), bool)
    i, n = 0, len(L)
    while i < n:
        if hit[i]:
            j = i
            while j + 1 < n and hit[j + 1]:
                j += 1
            if j - i + 1 >= min_run:
                a, b = i, j
                while a - 1 >= 0 and pos[a - 1]:
                    a -= 1
                while b + 1 < n and pos[b + 1]:
                    b += 1
                ev[a:b + 1] = True
            i = j + 1
        else:
            i += 1
    E = pd.Series(np.where(ev, ex, 0.0), index=L.index).fillna(0.0)
    rest = (L - E).rolling(win, center=True, min_periods=1).mean()
    return pd.DataFrame({'base': base, 'sigma': sig, 'event': ev & L.notna().values,
                         'E': E.where(L.notna(), 0.0), 'rest': rest.where(L.notna()),
                         'out': (rest + E).where(L.notna())})


def reservoir_naturalize(gage, df, rd, basin, area, inp, nat_store):
    """Rebuild natural flow in reservoir basins from naturalized inflow gages (in place on df).

    frac_in = sum inflow Q_NAT2 / sum outlet water balance (standard method + storage change of
    every trigger reservoir in the basin + spread evap, before the floor at 0) over
    the days the inflow set and the outlet overlap. Including reservoirs above the inflow gages
    makes the denominator the outlet's own de-regulated volume, independent of the upstream
    estimates (errors upstream still self-correct at each outlet). Only years with an inflow set
    and frac_in > FRAC_IN_MIN are overwritten (nat_method = 'routing'); returns those water years."""
    basins, dm = inp['basins'], inp['dm']
    print(f'  {gage}: processing inflows')
    rd['below_res'] = True

    # largest non-overlapping sub-basins within this basin
    target_geom = basin.geometry.iloc[0]
    contained = basins[(basins.index != gage) & (basins.centroid.within(target_geom))].copy()
    contained = contained[contained['area_m2'] < area]  # centroid can put big basins inside small ones
    contained = contained[contained.index.isin(list(nat_store))]

    if contained.empty:
        print(f'  {gage}: no gaged basins inside, water balance only')
        rd['contained_basins'] = False
        return set()

    rd['contained_basins'] = True
    contained = contained.sort_values(by='area_m2', ascending=False)
    contained_gages = contained.index.unique().to_list()
    # Q_NAT2 of contained basins (already processed, smallest first) + this gage's Q_NAT
    wb = df['nat2_water_balance_unclipped_cfs'].copy()
    flow_subset = pd.concat([nat_store[c].rename(c) for c in contained_gages]
                            + [wb.rename(gage)], axis=1, join='outer')

    # good water years (< 37 missing days) of a set of columns, all present on the same days
    fwy = flow_subset.index.year + (flow_subset.index.month >= 10)

    def n_good_years(cols):
        return int((flow_subset[cols].isna().any(axis=1).groupby(fwy).sum() < 37).sum())

    # drop inflow gages that alone have too short a natural-flow record (MIN_INFLOW_YEARS)
    good_years = pd.Series({g: n_good_years([g]) for g in contained_gages}, dtype=int)
    short = good_years[good_years < MIN_INFLOW_YEARS]
    if len(short):
        print(f'  {gage}: inflow gages with < {MIN_INFLOW_YEARS} years not used: '
              + ', '.join(f'{g} ({n})' for g, n in short.items()))
        rd['short_inflows'] = list(short.index)
    contained_gages = [g for g in contained_gages if g not in short.index]
    contained = contained[contained.index.isin(contained_gages)]
    frac_rows = rd['_frac_in'] = []  # -> frac_in.csv
    # storage change + spread evap already in the outlet water balance (for frac_in_no_storage)
    res_terms = (df['storage_change_cfs'] if 'storage_change_cfs' in df.columns else 0) - \
                (df['evap_cfs'] if 'evap_cfs' in df.columns else 0)
    res_terms = pd.Series(res_terms, index=df.index)

    def select(candidates):
        """Largest non-overlapping sub-basins first; returns (gages, union geometry)."""
        chosen, union_geom = [], None
        for idx, subbasin in contained[contained.index.isin(candidates)].iterrows():
            geom = subbasin.geometry
            if union_geom is None:
                chosen.append(idx)
                union_geom = geom
            elif geom.intersection(union_geom).area / geom.area < 0.01:  # edge effects only
                chosen.append(idx)
                union_geom = union_geom.union(geom)
        return chosen, union_geom

    # for each water year, find the inflow gages with good data and use them to naturalize flow
    qdates = df['Q_cfs'].dropna().index
    years = (qdates.year + (qdates.month >= 10)).unique()
    all_inflows = []
    inflow_gages, frac_covered = [], 0.0
    short_overlap = set()  # gages dropped because the set's overlap was too short
    for year in years:
        startwy = pd.Timestamp(year=year - 1, month=10, day=1)
        endwy = pd.Timestamp(year=year, month=9, day=30)
        ydf = flow_subset[contained_gages].loc[startwy:endwy].copy()

        use = []
        for cgage in ydf.columns:
            if ydf[cgage].isna().sum() < 37:  # 37 days, 10% of the year
                use.append(cgage)
                ydf[cgage] = ydf[cgage].interpolate(method='linear')

        if len(use) == 0:
            rd[f'{year}_inflows'] = False
            continue

        ydf = ydf[use]

        # select the inflow set; while its overlap with the outlet is too short to fit frac_in,
        # drop the gage with the shortest record and reselect (a nested gage may take its place)
        candidates = list(use)
        while True:
            inflow_gages, union_geom = select(candidates)
            if not inflow_gages or n_good_years(inflow_gages + [gage]) >= MIN_INFLOW_YEARS:
                break
            worst = min(inflow_gages, key=lambda g: good_years[g])
            short_overlap.add(worst)
            candidates.remove(worst)

        if not inflow_gages:
            rd[f'{year}_inflows'] = False
            continue

        frac_covered = union_geom.area / basin.geometry.iloc[0].area
        if frac_covered < 0.33:  # not enough inflow gages, water balance this year
            rd[f'{year}_inflows'] = False
            continue

        rd[f'{year}_inflows'] = inflow_gages
        rd['inflows'] = inflow_gages
        all_inflows.append(ydf[inflow_gages].copy())

        # total natural inflow vs outflow -> share not accounted for by ungaged inlets
        overlap = flow_subset[inflow_gages + [gage]].dropna()
        gaged_total = overlap[inflow_gages].sum(axis=1).sum()
        frac_in = gaged_total / overlap[gage].sum()
        rd[f'{year}_frac_inflow'] = frac_in
        rd[f'{year}_frac_gaged_inflow_area'] = frac_covered
        frac_rows.append({'gage': gage, 'name': rd['name'], 'water_year': year,
                          'inflow_gages': ';'.join(inflow_gages), 'frac_in': frac_in,
                          'frac_in_no_storage': gaged_total / (overlap[gage].sum()
                                                               - res_terms.reindex(overlap.index).sum()),
                          'storage_reservoirs': rd.get('trigger_reservoirs', ''),
                          'frac_covered': frac_covered,
                          'overlap_start': overlap.index.min(), 'overlap_end': overlap.index.max(),
                          'overlap_water_years': n_good_years(inflow_gages + [gage])})

        # leave-one-out test of the ungaged-inflow scaling. The stored value is
        # frac_in_test / frac_in = share of gaged inflow from the other gages. It is computed
        # on the same dates as frac_in; giving the reduced set its own (often longer) overlap
        # let the outlet sums stop cancelling and biased the test.
        if len(inflow_gages) > 1 and frac_covered > 0.6:
            for igage in inflow_gages:
                inflow_copy = [g for g in inflow_gages if g != igage]
                rd[f'{year}_{igage}_frac_inflow'] = overlap[inflow_copy].sum(axis=1).sum() / gaged_total

    if short_overlap:
        print(f'  {gage}: inflow gages dropped in some years (set overlap < {MIN_INFLOW_YEARS} '
              f'years): {sorted(short_overlap)}')
        rd['short_overlap_inflows'] = sorted(short_overlap)
    if len(all_inflows) == 0:
        return set()

    ai_df = pd.concat(all_inflows)
    raw_inflows = list(ai_df.columns)
    for igage in raw_inflows:
        ai_df[f'{igage}_routed'] = route_streamflow_muskingum_cfs(ai_df[igage], igage, gage, dm)
        df[f'test_{igage}'] = np.nan
        df[f'igage_{igage}'] = np.nan

    name_dict = inp['name_dict']
    yearly_rows, routed = [], set()
    G = pd.Series(np.nan, index=df.index)   # routed inflow sum (unscaled) on routed years
    for year in years:
        if not rd.get(f'{year}_inflows'):
            continue
        startwy = pd.Timestamp(year=year - 1, month=10, day=1)
        endwy = pd.Timestamp(year=year, month=9, day=30)
        ydf = ai_df.loc[startwy:endwy].copy()
        if ydf.empty:  # e.g. the water year before the record starts
            continue
        frac_in = rd[f'{year}_frac_inflow']
        y_inflows = rd[f'{year}_inflows']
        # sum within the year (summing ai_df and assigning would give an empty ydf the full index)
        ydf['inflow_sum_routed'] = ydf[[f'{g}_routed' for g in y_inflows]].sum(axis=1, skipna=False)
        ydf['inflow_sum'] = ydf[y_inflows].sum(axis=1, skipna=False)

        if frac_in > FRAC_IN_MIN:
            # < 1: assume the unaccounted area behaves like the gaged inflows
            # > 1: natural losses downstream (riparian ET, channel losses) or unaccounted CU
            df.loc[startwy:endwy, 'Q_NAT2_cfs'] = ydf['inflow_sum_routed'] / frac_in
            df.loc[startwy:endwy, 'nat_method'] = 'routing'
            G.loc[startwy:endwy] = ydf['inflow_sum_routed'].reindex(G.loc[startwy:endwy].index)
            rd[f'{year}_routed'] = True
            routed.add(year)
        else:  # water balance this year; scaling not applied, so nothing to validate
            continue

        # validation: hold out each inflow gage and predict it from the others. The keys
        # below only exist for years with >1 inflow gage and frac_covered > 0.6 (this
        # year's values, checked in the loop above).
        has_flow = ydf['inflow_sum'].notna()
        nat_total = ydf.loc[has_flow, 'inflow_sum'].sum() / frac_in  # this year's natural outflow
        for igage in y_inflows:
            key = f'{year}_{igage}_frac_inflow'
            if key not in rd:
                continue
            # skip gages that are a small piece of the basin (e.g. Escalante at Lees Ferry) or
            # so large the others couldn't naturalize the basin without them (C.*_VALIDATION_SHARE)
            share = ydf.loc[has_flow, igage].sum() / nat_total if nat_total > 0 else np.nan
            rd[f'{year}_{igage}_share'] = share
            if not C.MIN_VALIDATION_SHARE <= share <= C.MAX_VALIDATION_SHARE:
                continue
            inflow_copy = [g for g in y_inflows if g != igage]
            others = ai_df.loc[startwy:endwy, inflow_copy].sum(axis=1, skipna=False)
            # bump flows up by frac in, subtract known inflows -> missing inflow
            test = others / rd[key] - others
            df.loc[startwy:endwy, f'test_{igage}'] = test
            df.loc[startwy:endwy, f'igage_{igage}'] = ydf[igage]
            yearly_rows.append({'gage': gage, 'name': rd['name'], 'inflow_gage': igage,
                                'inflow_name': name_dict.get(igage), 'water_year': year,
                                'share': share, 'frac_covered': rd[f'{year}_frac_gaged_inflow_area'],
                                **fit_stats(ydf[igage], test)})

    # hybrid: routed inflows + filtered leftover water balance on the routed years (HYBRID_WIN)
    if routed:
        rt = df['nat_method'].eq('routing')
        wb_out = df['nat2_water_balance_unclipped_cfs']
        scaled = df['Q_NAT2_cfs'].where(rt & wb_out.notna())   # comparison only
        leftover = (wb_out - G).where(rt)
        hp = hybrid_local_filter(leftover)
        hyb = (G + hp['out']).where(rt)
        df['Q_NAT2_scaled_cfs'] = scaled
        df['G_routed_inflow_cfs'] = G.where(rt)
        df['local_inflow_raw_cfs'] = leftover
        df['local_inflow_cfs'] = hp['out']
        df['local_inflow_event'] = hp['event']
        df.loc[rt, 'Q_NAT2_cfs'] = hyb[rt]
        rd['routing_mode'] = 'hybrid'
        rd['hybrid_event_days'] = int(hp['event'].sum())
        rd['routed_days_no_water_balance'] = int((rt & G.notna() & wb_out.isna()).sum())   # NaN
        rd['hybrid_neg_days'] = int((df.loc[rt, 'Q_NAT2_cfs'] < 0).sum())
        rd['scaled_neg_days'] = int((scaled < 0).sum())
        print(f'  {gage}: hybrid on {int(rt.sum())} routed days, {rd["hybrid_event_days"]} event days, '
              f'negative days {rd["scaled_neg_days"]} -> {rd["hybrid_neg_days"]}')

    # how well does the ungaged-inflow scaling do? every held-out gage, all evaluated years
    summary_rows = []
    for igage in raw_inflows:
        stats = fit_stats(df[f'igage_{igage}'], df[f'test_{igage}'])
        if stats['n_days'] == 0:
            continue
        yrs = [r for r in yearly_rows if r['inflow_gage'] == igage]
        rd[f'{igage}_nse'], rd[f'{igage}_pbias'], rd[f'{igage}_r'] = stats['nse'], stats['pbias'], stats['r']
        summary_rows.append({'gage': gage, 'name': rd['name'], 'inflow_gage': igage,
                             'inflow_name': name_dict.get(igage), 'n_years': len(yrs),
                             'mean_share': np.mean([r['share'] for r in yrs]), **stats})
        print(f"  {gage}, {igage}, nse {stats['nse']:.2f}, pbias {stats['pbias']:.1f}, r {stats['r']:.2f}")
    rd['_validation'] = (summary_rows, yearly_rows)
    return routed


VAL_SUMMARY_COLS = ['gage', 'name', 'inflow_gage', 'inflow_name', 'n_years', 'mean_share',
                    'n_days', 'nse', 'pbias', 'r']
VAL_YEARLY_COLS = ['gage', 'name', 'inflow_gage', 'inflow_name', 'water_year', 'share',
                   'frac_covered', 'n_days', 'nse', 'pbias', 'r']


def fit_stats(obs, sim):
    """NSE, PBIAS (%) and r of sim vs obs, on the days both have data."""
    m = pd.concat([obs.rename('obs'), sim.rename('sim')], axis=1).dropna()
    if m.empty:
        return {'n_days': 0, 'nse': np.nan, 'pbias': np.nan, 'r': np.nan}
    o, s = m['obs'], m['sim']
    with np.errstate(divide='ignore', invalid='ignore'):
        nse = 1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)
        pbias = 100 * np.sum(s - o) / np.sum(o)
    return {'n_days': len(m), 'nse': nse, 'pbias': pbias, 'r': o.corr(s)}


# --------------------------------------------------------------------------
def app_columns(df):
    """Columns the app needs: anything with 'Q' plus consumptive use by type, and the per-day method
    (the app draws storage change only on water-balance days)."""
    cu_cols = [f'{t}_cfs' for t in list(USE_DICT) + ['evap', 'storage_change']] + ['nat_method']
    return [col for col in df.columns if 'Q' in col or col in cu_cols]


def basin_info_row(rd, area_km2):
    """One row of timeseries/basin_info.csv (the app's basin panel) from a gage's diagnostics.

    inflow_gages: 'gage:first_wy-last_wy:n_years' entries joined by ';' over the routed years
    (reservoir basins only). method 'below_reservoir' = reservoir basin (some years may use the
    water balance; see nat_results.csv wy_routing / wy_water_balance).
    """
    method = 'below_reservoir' if rd.get('below_res') else 'standard'
    if rd.get('no_natural_flow'):
        method = 'not_estimated'
    years = defaultdict(list)
    for key, val in rd.items():
        if (key.endswith('_inflows') and key[:4].isdigit() and isinstance(val, list)
                and rd.get(f'{key[:4]}_routed')):
            for g in val:
                years[g].append(int(key[:4]))
    inflows = ';'.join(f"{g}:{min(y)}-{max(y)}:{len(y)}"
                       for g, y in sorted(years.items(), key=lambda kv: (-len(kv[1]), kv[0])))
    frac_in = [v for k, v in rd.items() if k.endswith('_frac_inflow') and k.count('_') == 2]
    return {'gage': rd['gage'], 'name': rd['name'], 'area_km2': area_km2, 'method': method,
            'irr_cu_factor': rd.get('irr_cu_factor'), 'glover_a_ft': rd.get('glover_a_ft'),
            'irrigated_km2': rd.get('irrigated_km2'), 'n_diversions': rd.get('n_diversions'),
            'inflow_gages': inflows, 'median_frac_in': np.median(frac_in) if frac_in else np.nan,
            'nse_usbr': rd.get('nse'), 'pbias_usbr': rd.get('pbias'),
            'wy_routing': rd.get('wy_routing', 0), 'wy_water_balance': rd.get('wy_water_balance', 0),
            'routing_mode': rd.get('routing_mode', '')}


def main():
    global FLOOD_EFF, SPRINK_EFF, GLOVER_T
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gages", nargs="+", help="only write these gages (all basins are still "
                   "processed up to the largest requested, so reservoir inflows are available)")
    # sensitivity runs (defaults = the production values above)
    p.add_argument("--flood-eff", type=float, default=FLOOD_EFF, help="flood irrigation efficiency")
    p.add_argument("--sprinkler-eff", type=float, default=SPRINK_EFF,
                   help="sprinkler irrigation efficiency")
    p.add_argument("--timescale-mult", type=float, default=1.0,
                   help="multiply the Glover timescale a^2*S/T (applied as T / mult)")
    p.add_argument("--out-dir", help="write every output here instead of the production locations "
                   "(timeseries/, naturalized_full/, nat_results.csv, basin_info.csv, validation, frac_in)")
    args = p.parse_args()

    FLOOD_EFF, SPRINK_EFF = args.flood_eff, args.sprinkler_eff
    GLOVER_T = GLOVER_T / args.timescale_mult
    C.ensure_dirs()
    if args.out_dir:
        out = Path(args.out_dir).resolve()
        C.TIMESERIES_DIR, C.NATURALIZED_FULL_DIR = out / "timeseries", out / "naturalized_full"
        C.BASIN_INFO_PATH = C.TIMESERIES_DIR / "basin_info.csv"
        C.NAT_RESULTS_PATH, C.FRAC_IN_PATH = out / "nat_results.csv", out / "frac_in.csv"
        C.INFLOW_VALIDATION_PATH = out / "inflow_validation.csv"
        C.INFLOW_VALIDATION_YEARLY_PATH = out / "inflow_validation_by_year.csv"
        for d in (C.TIMESERIES_DIR, C.NATURALIZED_FULL_DIR):
            d.mkdir(parents=True, exist_ok=True)
        params = {'flood_eff': FLOOD_EFF, 'sprinkler_eff': SPRINK_EFF, 'drip_eff': DRIP_EFF,
                  'timescale_mult': args.timescale_mult, 'glover_T': GLOVER_T, 'glover_S': GLOVER_S, 'surface_return_frac': SURFACE_RETURN_FRAC}
        (out / "run_params.json").write_text(json.dumps(params, indent=2))
        print(f"sensitivity run -> {out}: {params}")
    inp = load_inputs()
    basins = inp['basins'].sort_values(by='area_km2')
    order = list(basins.index)
    if args.gages:
        wanted = {C.fix_gage_id(g) for g in args.gages}
        unknown = wanted - set(order)
        if unknown:
            raise SystemExit(f"unknown gages: {sorted(unknown)}")
        last = max(order.index(g) for g in wanted)
        order = order[:last + 1]
    else:
        wanted = set(order)

    nat_store, results, info, skipped = {}, [], [], []
    val_summary, val_yearly, frac_rows = [], [], []
    for gage in order:
        if gage not in inp['flow'].columns:
            skipped.append(gage)
            continue
        df, rd = naturalize_gage(gage, inp, nat_store)
        if gage not in NO_NATURAL_FLOW:  # not offered as a routing inflow downstream
            nat_store[gage] = df['Q_NAT2_cfs']
        summary_rows, yearly_rows = rd.pop('_validation', ([], []))
        gage_frac_rows = rd.pop('_frac_in', [])
        if gage in wanted:
            df.reset_index(names='date').to_parquet(C.NATURALIZED_FULL_DIR / f"{gage}.parquet", index=False)
            small = df[app_columns(df)].reset_index(names='date')
            if EVAP_IN_STORAGE and 'evap_in_storage_cfs' in df.columns:
                # display only (app's yellow consumptive-use band, negative like the other CU types):
                # already inside storage_change_cfs, not in Q_CU_cfs, never subtracted again
                small['evap_cfs'] = -df['evap_in_storage_cfs'].values
            small.to_parquet(C.TIMESERIES_DIR / f"{gage}.parquet", index=False)
            results.append(rd)
            info.append(basin_info_row(rd, basins.loc[gage, 'area_km2']))
            val_summary += summary_rows
            val_yearly += yearly_rows
            frac_rows += gage_frac_rows
            print(f"processed {gage} ({rd['name']}): {rd['n_diversions']} diversions")

    if skipped:
        print(f"no streamflow for {len(skipped)} basins, skipped: {skipped}")
    pd.DataFrame(results).to_csv(C.NAT_RESULTS_PATH, index=False)
    info = pd.DataFrame(info)
    if args.gages and C.BASIN_INFO_PATH.exists():  # partial run: update these rows only
        old = pd.read_csv(C.BASIN_INFO_PATH, dtype={'gage': str})
        info = pd.concat([old[~old['gage'].isin(info['gage'])], info])
    info.sort_values('gage').to_csv(C.BASIN_INFO_PATH, index=False, float_format='%.4g')
    pd.DataFrame(val_summary, columns=VAL_SUMMARY_COLS).to_csv(C.INFLOW_VALIDATION_PATH, index=False)
    pd.DataFrame(val_yearly, columns=VAL_YEARLY_COLS).to_csv(C.INFLOW_VALIDATION_YEARLY_PATH, index=False)
    frac = pd.DataFrame(frac_rows)
    frac.to_csv(C.FRAC_IN_PATH, index=False)
    print(f"inflow validation: {len(val_summary)} inflow gages in {C.INFLOW_VALIDATION_PATH}")
    if len(frac):
        print(f"frac_in: {len(frac)} basin-years in {C.FRAC_IN_PATH}, "
              f"{(frac['frac_in'] > 1).sum()} above 1")
    print(f"wrote {len(results)} gages to {C.TIMESERIES_DIR}; diagnostics in {C.NAT_RESULTS_PATH}")


if __name__ == "__main__":
    main()

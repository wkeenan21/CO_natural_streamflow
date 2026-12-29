"""
Daily reservoir storage from three public sources, its QC, and the smoothed storage change.

Sources (priority order when one reservoir is in several):
  usbr   USBR Upper Colorado HydroData (reservoir_data/<site>/csv/17.csv), no key
  cdss   Colorado DWR telemetry, parameter STORAGE (telemetrytimeseriesday), CDSS_API_KEY if set
  utdwr  Utah Division of Water Rights river-commissioner records (dvrtview.exe daily comma data);
         stations found through the Division's SensorThings API (hydroserver.waterrights.utah.gov),
         which itself only holds data from 2026 on
  wyseo  Wyoming State Engineer's Office WebPortal (seoflow.wyo.gov), BulkExport of a daily
         'Total Storage' dataset, as diversions.fetch_wyseo does for discharge; no key. site_ids are
         dataset identifiers ('<parameter>.<label>@<station>'), found with
         POST /Data/Data_Location?location=<numeric id>. No catalog: the five Wyoming lakes
         (New Fork, Viva Naughton, Boulder, Fremont, Willow; records from 2011-2019) were added to
         storage_reservoirs.csv by hand on 2026-12-14, so --build-sites would drop them.

Trigger reservoirs (naturalize.py) are every reservoir in spatial_data/storage_reservoirs.csv: inside
the UCRB, a storage record after WY1980, and capacity > MIN_CAPACITY_AF. The table is built once:

    python pipeline/storage.py --build-sites      # catalogs -> downloads -> storage_reservoirs.csv

and update_inputs.py --only storage re-downloads the records of the sites in it every run
(update_storage). Reservoirs are located by the station point each API reports.

QC (qc_storage; reworked 2026-12-15, tests in the session of that date on Navajo, Upper Blue, Yamcolo):
  CDSS partial days (< 75% of the year's usual number of readings) dropped at download;
  capacity = capacity() (robust maximum, stored in the site table); NaN outside [0, 1.05 x capacity];
  NaN for water years stuck at 0;
  USBR sites: day-to-day changes replaced by USBR's published delta storage (HydroData datatype 47,
  C.STORAGE_DS_PATH) where it exists (apply_delta_storage). It equals the storage difference except at
  level shifts USBR has removed (Navajo 2021-10-01: storage -47,500 af, delta storage -519 af). 35 of
  the 42 USBR sites publish it; the C-BT / east-slope ids (100xxx) do not;
  excursions (drop_excursions): a jump between consecutive readings, measured from the local rate (the
  31-reading centered median jump), beyond the EXC_QUANTILE quantile of the site's own jumps, that
  comes back (opposite jump EXC_RETURN_RATIO x) within EXC_MAX_DAYS with storage held at the offset in between
  (plateau test, from the day the step is complete); same-sign jumps on consecutive readings are
  merged; two passes;
  zero dropouts: runs of exact 0 entered straight from > 10% of capacity are NaN;
  level shifts: a one-day step with no return, > 10 x that threshold and > 10% of capacity, is taken
  out (later storage shifted), e.g. Strawberry 1985-05-17 (+318,926 af, the pools joining).
  Until 2026-12-15: a Hampel filter (31-day median, 5 MAD / 2-5% of capacity) and excursions of
  > 15% of capacity. Dropped: the Hampel filter missed multi-day bumps (they raise their own
  threshold), deleted real fast drawdowns next to gaps (Upper Blue emptying in Oct-Nov 2023) and
  trimmed real short swings at small reservoirs; capacity-based excursions missed most spikes.
storage_change_cfs: QC'd storage, every gap inside the record linearly interpolated, daily difference
in cfs (+ = filling). No smoothing here; naturalize.py smooths only where natural flow is <= 0.
storage_present: days that count as having storage for the water-year coverage rules (the old gap
fill limits, FILL_WINTER_DAYS / FILL_SUMMER_DAYS), so long gaps still mark years as missing.
median_annual_swing: median water-year max - min storage, naturalize.py's reservoir-size test.
"""
import argparse
import re
import sys
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

USBR_URL = "https://www.usbr.gov/uc/water/hydrodata/reservoir_data"
CDSS_URL = "https://dwr.state.co.us/Rest/GET/api/v2"
UT_STA_URL = "https://hydroserver.waterrights.utah.gov/api/sensorthings/v1.1"
UT_DVRT_URL = "https://www.waterrights.utah.gov"
SOURCES = ["usbr", "cdss", "utdwr", "wyseo"]  # priority order
CDSS_DIVISIONS = (4, 5, 6, 7)                # Colorado water divisions in the UCRB
MIN_CAPACITY_AF = 1000
CAPACITY_QUANTILE = 0.999                    # capacity of records without a 180-day water year
MERGE_DIST_M = 10_000                        # same reservoir in two catalogs: shared name token + distance
USBR_DS_DATATYPE = 47                        # HydroData "change in reservoir storage for period" (af)
# excursions (drop_excursions): jump quantile, return window, local-rate window (readings). 0.975 from
# tests at 0.95 / 0.975 / 0.99: 0.99 missed Upper Blue's recent spikes (its bad early-1990s telemetry
# makes the tail heavy), 0.95 removed many small real Yamcolo wiggles.
# Excursion test switch: off 2026-12-16 (to troubleshoot with the unfiltered dS in the app), back on
# 2026-12-17 and made strict (Will): jump quantile 0.975 -> 0.95, return window 60 -> 15 days (Will: removes the Yamcolo winter excursions; 3 left some), return
# size 0.5-2x -> 1/3-3x, plateau 0.5-1.5x on 80% -> 0.33-2x on 70% of readings. Removes more storage
# noise, at the cost of some real small wiggles (Yamcolo). Level shifts keep the 0.975 threshold.
DROP_EXCURSIONS = True
EXC_QUANTILE = 0.95
EXC_MAX_DAYS = 15
EXC_RETURN_RATIO = (1 / 3, 3.0)
EXC_PLATEAU = (0.33, 2.0, 0.7)              # lo, hi (x jump size), fraction of readings
EXC_LOCAL_WINDOW = 31
# Longest jump of an excursion (consecutive same-sign jumps, readings), 2026-12-29 (Will): a sensor error jumps to a
# wrong level within 3 days, stays there, then jumps back. Without a limit, days of fast snowmelt filling counted as
# one jump and real filling was blanked (Wolford 2020-05-10..25). 4 blanks those days again.
EXC_MAX_STEP = 3
LEVEL_SHIFT_QUANTILE = 0.975
LEVEL_RETURN_READINGS = 5       # a step returning within this many readings (across a gap) is a dropout
# USBR delta storage values beyond this fraction of capacity in one day are errors (Crawford 2009-01:
# +1,118,475 and +16,067,428 af on days without storage; also Fruitgrowers, Rifle Gap, Jackson Gulch)
DS_MAX_CAP_FRAC = 0.25
# one-sided level shifts (remove_level_shifts) and zero dropouts (drop_zero_dropouts)
LEVEL_SHIFT_MULT = 10
LEVEL_SHIFT_CAP_FRAC = 0.10
ZERO_DROP_FRAC = 0.10
# Coverage only (storage_present): a gap counts as present when <= these days (Oct-Apr / May-Sep), as
# the gap fill did until 2026-12-15. Early USBR records (before ~2004) have one or two readings a
# month; winter gaps cover CDSS telemetry shut off when ice forms (Upper Blue: mid-November to late May).
# Hand-made list of bad storage periods (2026-12-17, Will): readings blanked before any other QC, so
# storage_change_cfs interpolates across them. Keyed by site name (storage_reservoirs.csv).
# Cascade Reservoir (Electra Lake): the record returns from a 2015-11-13..12-04 gap 17,188 af lower
# (21,797 -> 4,609 af), sits at ~4,300-4,900 af with no spring fill in 2016-18 (exactly 4,590 af
# Jan-Mar 2016), and jumps back +12,759 af on 2019-02-07/08. No release reached the Animas: Durango
# minus Tall Timber (Tacoma powerhouse between them) was 75 cfs vs 77 median in other years, where a
# real drawdown would add ~320 cfs. Level-shift removal took out the 2019 jump but not the drop
# (across a gap), which gave Animas at Durango Q_NAT2 of -75 to -119 cfs on 22 days.
BAD_PERIODS = {
    'Cascade Reservoir': [('2015-11-13', '2019-02-08')],
    # Steamboat Lake: 22,196 af (2020-10-06) -> 14,655 af after a 17-day gap, then +7,795 af back on
    # 2021-05-22/23 (consecutive days, removed as a level shift, so only the drop was kept). Elk River nr
    # Milner stayed 76-84 cfs (a release would add ~220 cfs); usual fall drawdown 200-1,200 af.
    'Steamboat Lake': [('2020-10-07', '2021-05-22')],
    # Errors the 3-day excursion limit misses (2026-12-29, Will). Vega: +12,500 af for one day, then -17,300 af for two
    # days (Plateau Creek near Cameo natural flow -4,060 cfs). Wolford: -5,900 af over four days, back by 06-27, with
    # nothing at the upstream gage (Muddy Creek below Wolford natural flow -1,028 cfs).
    'Vega Reservoir': [('2004-04-18', '2004-04-18'), ('2004-05-05', '2004-05-06')],
    'Wolford Mtn Reservoir': [('2003-06-22', '2003-06-26')],
    # Erratic readings, too many jumps in a row for the excursion test. Homestake 2008: 45,700 -> 0-15,800 af, back at
    # 30,530. Homestake 2008-07-23..08-25: 0.05 af (not exactly 0, so not a zero dropout) and two readings of 109,000 af;
    # the drop was removed as a level shift, the return (after an out-of-range day) was not. Homestake 2012: 12,000-42,800 af in March after a steady drawdown to 9,538 af on 01-28 (Eagle below Gypsum
    # natural flow -3,336 cfs). Groundhog: 3,400-6,800 af around a flat ~3,400-3,600. Yamcolo: 3,000-7,632 af around a
    # flat ~3,000. Upper Blue: 1,944 -> 455-2,524 af, back at 1,551.
    'Homestake Reservoir': [('2008-03-27', '2008-04-19'), ('2008-07-23', '2008-08-25'),
                            ('2012-03-03', '2012-03-29')],
    'Groundhog Reservoir': [('2012-11-26', '2012-12-25')],
    'Yamcolo Reservoir': [('2012-07-24', '2012-09-03')],
    'Upper Blue Reservoir': [('1994-09-14', '1994-09-30')],
}
# Hand-made list of known level shifts (2026-12-17, Will): {site: [first reading on the new datum]}.
# The step from the last reading before that day (less the local rate, KNOWN_SHIFT_RATE_READINGS
# median daily change before it, times the days between) is taken out of every EARLIER reading, so the
# current record keeps its values (shifting the later part can push it past the 1.05 x capacity range
# test). For steps across gaps, which remove_level_shifts does not test (consecutive days only).
# New Fork Lake 2013-11-19: 13,105 af (11-15) -> 6,819 af across a 3-day gap, then the usual winter rise;
# New Fork River nr Big Piney (between the lake and La Barge) stayed 310-365 cfs (a real release would
# add ~790 cfs); Green River nr La Barge Q_NAT2 went to -260 cfs.
KNOWN_LEVEL_SHIFTS = {
    'New Fork Lake': ['2013-11-19'],
}
KNOWN_SHIFT_RATE_READINGS = 15
# Real one-day steps the level-shift test must not remove (2026-12-29, Will): {site: [day]}. Upper Blue 1997-06-13/14:
# 2,052 -> 1,367 -> 494 af, then ~500-1,000 af through August; only the second day passed the test, so half was lost.
REAL_STEPS = {
    'Upper Blue Reservoir': ['1997-06-14'],
}
FILL_WINTER_DAYS = 200
FILL_SUMMER_DAYS = 30
TIMEOUT = 300


# --------------------------------------------------------------------------
# Catalogs (one-off, --build-sites)
# --------------------------------------------------------------------------
def usbr_catalog():
    m = pd.read_csv(f"{USBR_URL}/meta.csv", low_memory=False)
    m = m[m["datatype_id"] == 17]
    return pd.DataFrame({"source": "usbr", "site_id": m["site_id"].astype(int).astype(str),
                         "station_name": m["site_metadata.site_name"],
                         "lat": m["site_metadata.lat"], "lon": m["site_metadata.longi"]})


def _cdss_get(endpoint, params):
    params = {"format": "csvforced", "pageSize": 50000, **params}
    key = C.env_key("CDSS_API_KEY") if not hasattr(_cdss_get, "key") else _cdss_get.key
    _cdss_get.key = key
    if key:
        params["apiKey"] = key
    frames, page = [], 1
    while True:
        r = requests.get(f"{CDSS_URL}/{endpoint}", params={**params, "pageIndex": page}, timeout=TIMEOUT)
        r.raise_for_status()
        head = pd.read_csv(StringIO(r.text), nrows=1)
        frames.append(pd.read_csv(StringIO(r.text), skiprows=2))
        if page >= int(head["PageCount"].iloc[0]):
            return pd.concat(frames, ignore_index=True)
        page += 1


def cdss_catalog():
    st = pd.concat([_cdss_get("telemetrystations/telemetrystation/",
                              {"division": d, "includeThirdParty": "true"}) for d in CDSS_DIVISIONS])
    st = st.drop_duplicates("abbrev")
    # the API's parameter filter does not restrict the station list
    st = st[(st["parameter"] == "STORAGE") | (st["stationType"] == "Storage Structure")]
    return pd.DataFrame({"source": "cdss", "site_id": st["abbrev"], "station_name": st["stationName"],
                         "lat": st["latitude"], "lon": st["longitude"]})


def utdwr_catalog():
    rows, url = [], f"{UT_STA_URL}/Datastreams"
    params = {"$filter": "contains(name,'storage')", "$top": 100, "$expand": "Thing($expand=Locations)"}
    while url:
        r = requests.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        j = r.json()
        for d in j["value"]:
            sid = d["properties"].get("tags", {}).get("STATION_ID")
            locs = d.get("Thing", {}).get("Locations", [])
            if not sid or not locs:
                continue
            loc = locs[0].get("location", {})
            lon, lat = loc.get("geometry", loc).get("coordinates", [None, None])[:2]
            rows.append({"source": "utdwr", "site_id": str(sid), "station_name": d["Thing"]["name"],
                         "lat": lat, "lon": lon})
        url, params = j.get("@iot.nextLink"), None
    return pd.DataFrame(rows).drop_duplicates("site_id")


# --------------------------------------------------------------------------
# Record downloads (daily storage, af)
# --------------------------------------------------------------------------
def fetch_usbr(site_id, datatype=17):
    """HydroData daily series: 17 = storage (af), USBR_DS_DATATYPE = delta storage (af/day)."""
    r = requests.get(f"{USBR_URL}/{site_id}/csv/{datatype}.csv", timeout=TIMEOUT)
    r.raise_for_status()
    if not r.text.startswith("datetime"):
        raise ValueError("not a HydroData CSV")
    s = pd.read_csv(StringIO(r.text), parse_dates=["datetime"]).set_index("datetime").iloc[:, 0]
    return s


def fetch_cdss(abbrev):
    df = _cdss_get("telemetrystations/telemetrytimeseriesday/",
                   {"abbrev": abbrev, "parameter": "STORAGE", "dateFormat": "dateOnly",
                    "startDate": "10/01/1979", "endDate": C.end_date().strftime("%m/%d/%Y")})
    if df.empty:
        return pd.Series(dtype=float)
    df = df.set_index(pd.to_datetime(df["measDate"]))
    # a daily mean of < 75% of the year's usual number of readings is often a dropout's partial day
    # (96 for 15-minute data, 24 for hourly)
    usual = df["measCount"].where(df["measValue"].notna()).groupby(df.index.year).transform(
        lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
    return df["measValue"].where(~(df["measCount"] < 0.75 * usual))


def fetch_utdwr(station_id):
    r = requests.get(f"{UT_DVRT_URL}/cgi-bin/dvrtview.exe",
                     params={"STATION_ID": station_id, "RECORD_YEAR": C.end_date().year,
                             "Modinfo": "Daily_Comma"}, timeout=TIMEOUT)
    r.raise_for_status()
    link = re.search(r'Daily comma delimited data for the station is located <a href="([^"]+)"', r.text)
    if not link:
        raise ValueError("no daily data link")
    t = requests.get(UT_DVRT_URL + link.group(1), timeout=TIMEOUT).text
    header = t.splitlines()[0] if t else ""
    if not re.search(r"ACFT|AC-FT|ACRE|STORAGE|CONTENT", header.upper()):
        raise ValueError(f"not a storage record ({header.strip()[:60]})")
    df = pd.read_csv(StringIO(t), header=0).iloc[:, :4]
    df.columns = ["year", "month", "day", "value"]
    df["date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
    return pd.to_numeric(df.set_index("date")["value"], errors="coerce").loc[lambda s: s.index.notna()]


def fetch_wyseo(dataset):
    """Daily mean storage (af) of one WY SEO dataset, e.g. 'Total Storage.Total Storage@0407NF01'."""
    p = {"DateRange": "EntirePeriodOfRecord", "TimeZone": 0, "Calendar": "CALENDARYEAR", "Interval": "Daily",
         "Step": 1, "ExportFormat": "csv", "TimeAligned": "True", "RoundData": "False",
         "IncludeGradeCodes": "False", "IncludeApprovalLevels": "False", "IncludeInterpolationTypes": "False",
         "Datasets[0].DatasetName": dataset, "Datasets[0].Calculation": "Aggregate"}
    r = requests.get("https://seoflow.wyo.gov/Export/BulkExport", params=p, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text), skiprows=4)
    if df.shape[1] < 3 or "acre" not in df.columns[2].lower():
        raise ValueError(f"no storage in acre-ft ({list(df.columns)[:3]})")
    idx = pd.to_datetime(df.iloc[:, 0]).dt.tz_localize(None).dt.normalize()
    return pd.Series(pd.to_numeric(df.iloc[:, 2], errors="coerce").values, index=idx)


FETCH = {"usbr": fetch_usbr, "cdss": fetch_cdss, "utdwr": fetch_utdwr, "wyseo": fetch_wyseo}


def raw_path(source, site_id, suffix=""):
    return C.STORAGE_RAW_DIR / f"{source}_{re.sub(r'[^A-Za-z0-9_.-]', '_', str(site_id))}{suffix}.csv"


def download(source, site_id, use_cache=False, delta=False):
    """Daily storage (af) of one station, or with delta=True USBR's delta storage (af/day,
    raw file usbr_<id>_ds.csv); cached copy on failure (or when use_cache). None when there is none."""
    path = raw_path(source, site_id, "_ds" if delta else "")
    if not (use_cache and path.exists()):
        try:
            s = FETCH[source](site_id, USBR_DS_DATATYPE) if delta else FETCH[source](site_id)
            s = s[~s.index.duplicated(keep="last")].sort_index().loc[:C.end_date()]
            s.rename("storage_af").rename_axis("date").to_csv(path)
        except Exception as e:
            print(f"  storage download failed for {source} {site_id}{' delta storage' if delta else ''}: {e}"
                  + ("; using cached copy" if path.exists() else ""))
    if not path.exists():
        return None
    s = pd.read_csv(path, parse_dates=["date"]).set_index("date")["storage_af"]
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------
# QC and storage change
# --------------------------------------------------------------------------
def wy(idx):
    return idx.year + (idx.month >= 10)


def capacity(s):
    """Robust capacity (af): the largest water-year 95th percentile that is not above 2 x the median
    of them, from water years with >= 180 days. The 95th percentile ignores spikes shorter than
    ~18 days (Crawford's 323,000 af in 2004) and the 2 x rule drops whole bad years (Upper Blue's
    1995-99 telemetry). Within ~5% of the published capacity for Crawford, Upper Blue, Williams Fork,
    Homestake and Lake Powell. Records without a 180-day water year: CAPACITY_QUANTILE of the record."""
    s = s[s >= 0].dropna()
    if s.empty:
        return np.nan
    w = wy(s.index)
    n = s.groupby(w).size()
    a95 = s.groupby(w).quantile(0.95)[n >= 180]
    if len(a95) == 0:
        return float(s.quantile(CAPACITY_QUANTILE))
    return float(a95[a95 <= 2 * a95.median()].max())


def apply_delta_storage(t, ds, cap=None):
    """Storage rebuilt from USBR's delta storage: each run of days with a change (delta storage,
    else the difference of the QC'd storage t) is integrated from the storage the day before the run
    (or the run's first reading). Removes level shifts USBR left out of delta storage. Days without
    any change keep t."""
    ds = ds.reindex(t.index)
    if cap is not None:
        ds = ds.where(ds.abs() <= DS_MAX_CAP_FRAC * cap)
    d = ds.where(ds.notna(), t.diff())
    ok = d.notna()
    out = t.copy()
    run = (ok != ok.shift()).cumsum()
    for _, idx in d[ok].groupby(run[ok]).groups.items():
        start = idx[0]
        prev = start - pd.Timedelta(days=1)
        if prev in t.index and pd.notna(t.loc[prev]):
            anchor = t.loc[prev]
        elif pd.notna(t.loc[start]):
            anchor = t.loc[start] - d.loc[start]
        else:
            continue
        out.loc[idx] = anchor + d.loc[idx].cumsum().values
    return out


def _plateau(e, day, day2, size, offset0=None, lo=0.5, hi=1.5, frac=0.8):
    """Between two jumps, storage stays offset from the local rate by about the jump: the running sum
    of the jump anomalies (starting at offset0 on `day`, the step's last day) is lo..hi x size on
    >= frac of the readings up to the day before the return."""
    seg = e.loc[day:day2 - pd.Timedelta(days=1)]
    c = (seg.cumsum() - seg.iloc[0] + (seg.iloc[0] if offset0 is None else offset0)) / size
    return c.between(lo, hi).mean() >= frac


def _excursions(t, q=EXC_QUANTILE, max_days=EXC_MAX_DAYS, thr=None):
    """Days of t inside excursions (see module docstring) and the jump threshold used."""
    d = t.dropna().diff().dropna()
    bad = pd.Series(False, index=t.index)
    if len(d) < EXC_LOCAL_WINDOW:
        return bad, thr
    # jump relative to the local rate, so sustained real filling or drawdown is not a jump
    e = d - d.rolling(EXC_LOCAL_WINDOW, center=True, min_periods=5).median()
    thr = e.abs().quantile(q) if thr is None else thr
    big = e[e.abs() > thr]
    # same-sign jumps on consecutive readings are one step: (start day) -> (size, last day)
    pos = pd.Series(np.arange(len(e)), index=e.index)
    jumps, start, total, prev = {}, None, 0.0, None
    for day, v in big.items():
        if prev is not None and pos[day] == pos[prev] + 1 and np.sign(v) == np.sign(total):
            total += v
        else:
            if start is not None:
                jumps[start] = (total, prev)
            start, total = day, v
        prev = day
    if start is not None:
        jumps[start] = (total, prev)
    jumps = {k: v for k, v in jumps.items() if pos[v[1]] - pos[k] < EXC_MAX_STEP}
    days = list(jumps)
    used = set()
    for i, day in enumerate(days):
        size, last1 = jumps[day]
        if day in used or bad.loc[day]:
            continue
        for day2 in days[i + 1:]:
            if (day2 - day).days > max_days:
                break
            size2, last2 = jumps[day2]
            if day2 in used:
                continue
            # plateau tested from the day the first step is complete
            if (np.sign(size2) != np.sign(size) and EXC_RETURN_RATIO[0] <= -size2 / size <= EXC_RETURN_RATIO[1]
                    and _plateau(e, last1, day2, size, e.loc[day:last1].sum(), *EXC_PLATEAU)):
                bad.loc[day:last2 - pd.Timedelta(days=1)] = True   # until the return is complete
                used.update([day, day2])
                break
    return bad, thr


def drop_excursions(t):
    """t with excursions set NaN: one pass, then a second on the cleaned, interpolated series with the
    same threshold (catches steps left behind when a pair was matched first)."""
    bad, thr = _excursions(t)
    if thr is None:
        return t
    t1 = t.where(~bad).interpolate(method="time", limit_area="inside").where(t.notna() | bad)
    bad2, _ = _excursions(t1, thr=thr)
    return t.where(~(bad | bad2))


def drop_zero_dropouts(t, cap, frac=ZERO_DROP_FRAC):
    """NaN for runs of exact-zero readings entered straight from > frac x capacity (a sensor dropping
    out, e.g. Williams Fork May-Sep 2010); a reservoir that empties passes through small values."""
    v = t.dropna()
    zero = v == 0
    run = (zero != zero.shift()).cumsum()
    bad = pd.Series(False, index=t.index)
    for _, idx in v[zero].groupby(run[zero]).groups.items():
        before = v[v.index < idx[0]]
        if len(before) and before.iloc[-1] > frac * cap:
            bad.loc[idx] = True
    return t.where(~bad)


def remove_level_shifts(t, cap, thr=None, real=()):
    """Storage after a one-day step that does not come back within EXC_MAX_DAYS (a record join or datum change, e.g.
    Strawberry 1985-05-17 +318,926 af) shifted so the step's day changes at the local rate. A step is
    a change between readings on consecutive days whose departure from the local rate is
    > LEVEL_SHIFT_MULT x the LEVEL_SHIFT_QUANTILE jump threshold and > LEVEL_SHIFT_CAP_FRAC x capacity.
    Days in real are never shifted (REAL_STEPS). Returns (storage, list of (day, step af))."""
    v = t.dropna()
    d = v.diff()
    gap = v.index.to_series().diff().dt.days
    e = d - d.rolling(EXC_LOCAL_WINDOW, center=True, min_periods=5).median()
    thr = e.abs().quantile(LEVEL_SHIFT_QUANTILE) if thr is None else thr
    steps = e[(gap == 1) & (e.abs() > LEVEL_SHIFT_MULT * thr) & (e.abs() > LEVEL_SHIFT_CAP_FRAC * cap)]
    steps = steps[~steps.index.isin(pd.to_datetime(list(real)))]
    # a step that comes back by at least half within EXC_MAX_DAYS is an excursion, left to
    # drop_excursions (2026-12-17: shifting one side of a spike left a permanent offset, Yamcolo 2020-03),
    # and so is a step that undoes one within EXC_MAX_DAYS before it (the return side of such a spike).
    # A step that comes back only across a gap, within the next LEVEL_RETURN_READINGS readings, is a
    # dropout before the gap (Yamcolo 2010-01-07: 6,010 -> 1,397 af, record resumes near 7,500 in March):
    # its readings are blanked, not shifted (shifting kept the recovery as a fake ~6,000 af gain).
    pos = pd.Series(np.arange(len(e)), index=e.index)
    keep, blank = [], []
    for day, step in steps.items():
        sg, i = np.sign(step), pos[day]
        after = e.loc[day + pd.Timedelta(days=1):day + pd.Timedelta(days=EXC_MAX_DAYS)]
        before = e.loc[day - pd.Timedelta(days=EXC_MAX_DAYS):day - pd.Timedelta(days=1)][::-1]
        nxt = e.iloc[i + 1:i + 1 + LEVEL_RETURN_READINGS]
        prv = e.iloc[max(i - LEVEL_RETURN_READINGS, 0):i][::-1]
        back = lambda x: (sg * x.cumsum() <= -0.5 * abs(step))
        if back(after).any() or back(before).any() or back(prv).any():
            continue
        r = back(nxt)
        if r.any():
            blank.append((day, r.idxmax()))      # readings from the step to before the return
        else:
            keep.append(day)
    steps = steps.loc[keep]
    for a, b in blank:
        t = t.copy()
        t.loc[a:b - pd.Timedelta(days=1)] = np.nan
    out = t.copy()
    for day, step in steps.items():
        out.loc[day:] = out.loc[day:] - step
    return out, [(day, float(step)) for day, step in steps.items()]


def apply_known_level_shifts(t, shift_days, n=KNOWN_SHIFT_RATE_READINGS):
    """Remove hand-listed level shifts (KNOWN_LEVEL_SHIFTS) by shifting the readings before each one."""
    for day in shift_days:
        day = pd.Timestamp(day)
        before = t.loc[:day - pd.Timedelta(days=1)].dropna()
        after = t.loc[day:].dropna()
        if before.empty or after.empty:
            continue
        rate = before.diff().tail(n).median()
        gap = (after.index[0] - before.index[-1]).days
        step = after.iloc[0] - before.iloc[-1] - (rate if pd.notna(rate) else 0.0) * gap
        t = t.copy()
        t.loc[:day - pd.Timedelta(days=1)] += step
    return t


def qc_storage(s, cap=None, ds=None):
    """QC'd daily storage (af) on a daily index from WY1980 on. ds: USBR delta storage (af/day)."""
    days = pd.date_range(C.START_DATE, C.end_date())
    s = s.reindex(days)
    for a, b in BAD_PERIODS.get(s.name, []):
        s = s.copy()
        s.loc[a:b] = np.nan
    cap = capacity(s) if cap is None else cap
    t = s.where(s.between(0, 1.05 * cap))
    t = apply_known_level_shifts(t, KNOWN_LEVEL_SHIFTS.get(s.name, []))
    stuck =t.groupby(wy(t.index)).transform(lambda x: x.notna().any() and (x.dropna() == 0).all())
    t = t.where(~stuck.astype(bool))
    t = drop_zero_dropouts(t, cap)
    if ds is not None and ds.notna().any():
        t = apply_delta_storage(t, ds.reindex(days), cap)
    # level shifts before excursions (2026-12-17): blanking excursion days changed which steps were
    # found (and could leave one side of a paired step), so the net storage change moved; now the
    # excursion test only blanks days, which storage_change_cfs interpolates: volume unchanged
    t = remove_level_shifts(t, cap, real=REAL_STEPS.get(s.name, ()))[0]
    if DROP_EXCURSIONS:
        t = drop_excursions(t)
    return t


def _limited_fill(t):
    return C.fill_discharge_data(t.rename("s").to_frame(), ("s",), winter_max_days=FILL_WINTER_DAYS,
                                 summer_max_days=FILL_SUMMER_DAYS)["s"]


def storage_present(s, cap=None, ds=None, t=None):
    """Days with a storage change for the coverage rules: QC'd storage with gaps filled only up to
    FILL_WINTER_DAYS (Oct-Apr) / FILL_SUMMER_DAYS (May-Sep), present on the day and the day before."""
    f = _limited_fill(qc_storage(s, cap, ds) if t is None else t)
    return f.notna() & f.shift(1).notna()


def median_annual_swing(s, cap=None, min_frac=0.8, ds=None, t=None):
    """Median over water years (>= min_frac of days present under the limited fill) of max - min
    storage (af). NaN when no water year qualifies."""
    t = _limited_fill(qc_storage(s, cap, ds) if t is None else t)
    w = wy(t.index)
    ok = t.notna().groupby(w).mean() >= min_frac
    sw = (t.groupby(w).max() - t.groupby(w).min())[ok]
    return float(sw.median()) if len(sw) else np.nan


def storage_change_cfs(s, cap=None, ds=None, t=None):
    """Daily storage change (cfs, + = filling): QC (qc_storage, or the QC'd storage t), every gap
    inside the record linearly interpolated, daily difference. NaN outside the record."""
    t = qc_storage(s, cap, ds) if t is None else t
    return t.interpolate(method="time", limit_area="inside").diff() / 1.98347


# --------------------------------------------------------------------------
# Site table (one-off) and daily update
# --------------------------------------------------------------------------
STOP = {"RESERVOIR", "RES", "LAKE", "DAM", "NEAR", "NR", "AT", "ON", "THE", "CO", "UT", "WY", "NM",
        "CONTENT", "CONTENTS", "STORAGE", "CAPACITY", "VOLUME", "ELEVATION", "USBR", "UWCD", "EWCD",
        "ABOVE", "BELOW", "BLW", "ABV", "OF", "AND", "TOTAL", "UPPER", "LOWER", "NORTH", "SOUTH",
        "CREEK", "RIVER", "BASIN", "LEVEL", "ALARM", "COLO", "UTAH", "COLORADO"}


def name_tokens(name):
    """Distinctive words of a station name, plus all of them joined ('FRUIT GROWERS' ->
    'FRUITGROWERS') so the same name written two ways still matches."""
    words = re.sub(r"[^A-Z ]", " ", str(name).upper().replace("`", "").replace("'", "")).split()
    words = [w for w in words if w not in STOP and len(w) > 2]
    return set(words) | ({"".join(words)} if len(words) > 1 else set())


# Reviewed exceptions to the name + distance merge rule (source:site_id pairs).
MERGE_SAME = [("usbr:956", "utdwr:9895"),         # Huntington North: USBR point is ~13 km off the lake
              ("usbr:955", "cdss:FRUORCCO")]      # Fruitgrowers / Fruit Growers
MERGE_DIFFERENT = [("utdwr:9683", "utdwr:11124"),   # Julius Park vs Paradise Park ("PARK")
                   ("utdwr:11547", "utdwr:11548"),  # Hoop Lake vs Beaver Meadows ("BEAVER")
                   ("usbr:956", "utdwr:11006")]     # Huntington North vs Huntington-Cleveland upper pond


def clean_name(name):
    n = re.sub(r"\s*-\s*\d+\s*$", "", str(name).replace("`", "'"))   # trailing " - 4624"
    n = re.sub(r"^\d+\s+", "", n)                                    # leading "0011 "
    n = re.sub(r"\(acre feet\)", "", n, flags=re.I)
    n = re.sub(r"\b(near|nr|above|at)\b.*$", "", n, flags=re.I)       # "... Near Dunton, CO"
    n = re.sub(r"/res\.?\s*contents|\b(contents?|storage|elevation|capacity|volume)\b", "", n, flags=re.I)
    return re.sub(r"\s+", " ", n).strip(" ,-").title().replace("'S", "'s")


def build_sites(use_cache=False):
    import geopandas as gpd
    C.STORAGE_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cats = []
    for src, fn in [("usbr", usbr_catalog), ("cdss", cdss_catalog), ("utdwr", utdwr_catalog)]:
        try:
            c = fn()
            print(f"{src}: {len(c)} storage stations in the catalog")
            cats.append(c)
        except Exception as e:
            print(f"{src}: catalog failed: {e}")
    cat = pd.concat(cats, ignore_index=True).dropna(subset=["lat", "lon"])
    g = gpd.GeoDataFrame(cat, geometry=gpd.points_from_xy(cat.lon, cat.lat), crs=4326).to_crs(C.PROJ_CRS)
    ucol = gpd.read_parquet(C.UCOL_PATH).to_crs(C.PROJ_CRS).union_all()
    g = g[g.within(ucol)].reset_index(drop=True)
    print(f"{len(g)} storage stations inside the UCRB: {g.source.value_counts().to_dict()}")

    # download every candidate, keep those with data after WY1980
    recs, info = {}, []
    for i, r in g.iterrows():
        s = download(r.source, r.site_id, use_cache=use_cache)
        if not use_cache:
            time.sleep(0.2)
        s = s.loc["1980-10-01":].dropna() if s is not None else pd.Series(dtype=float)
        if s.empty:
            continue
        recs[i] = s
        info.append((i, capacity(s), s.index.min(), s.index.max(), len(s)))
    inf = pd.DataFrame(info, columns=["i", "capacity_af", "start", "end", "n_days"]).set_index("i")
    g = g.join(inf, how="inner")
    print(f"{len(g)} with a record after WY1980")

    # one reservoir in several catalogs (or several site ids in one): shared name token + close
    g["tokens"] = g.station_name.map(name_tokens)
    g["prio"] = g.source.map({s: k for k, s in enumerate(SOURCES)})
    g = g.sort_values(["prio", "capacity_af"], ascending=[True, False])
    g["key"] = g.source + ":" + g.site_id.astype(str)
    same = {frozenset(x) for x in MERGE_SAME}
    diff = {frozenset(x) for x in MERGE_DIFFERENT}

    def is_same(i, j):
        pair = frozenset((g.loc[i, "key"], g.loc[j, "key"]))
        if pair in same:
            return True
        if pair in diff:
            return False
        return bool(g.loc[i, "tokens"] & g.loc[j, "tokens"]) and \
            g.loc[i, "geometry"].distance(g.loc[j, "geometry"]) < MERGE_DIST_M

    group = {}
    for i in g.index:
        for j in [j for j in group if group[j] == j]:
            if is_same(i, j) and not any(frozenset((g.loc[i, "key"], g.loc[k, "key"])) in diff
                                         for k in group if group[k] == j):
                group[i] = j
                break
        else:
            group[i] = i
    g["group"] = pd.Series(group)

    # location: the member point nearest an NHD reservoir polygon (catalog points can be off,
    # e.g. USBR's Huntington North)
    nhd = gpd.read_parquet(C.RESERVOIRS_PATH).to_crs(C.PROJ_CRS)
    nhd_union = nhd.geometry.make_valid().union_all()
    g["nhd_dist_m"] = g.geometry.distance(nhd_union)

    rows = []
    for j, grp in g.groupby("group", sort=False):
        lead = grp.loc[j]
        same_src = grp[grp.source == lead.source]
        s = None
        for i in same_src.index:
            s = recs[i] if s is None else s.combine_first(recs[i])
        loc = grp.loc[grp.nhd_dist_m.idxmin()]
        if len(grp) > 1:
            d = max(lead.geometry.distance(grp.loc[k, "geometry"]) for k in grp.index) / 1000
            print(f"  merged ({d:.1f} km): " + " | ".join(f"{x.key} {x.station_name}" for _, x in grp.iterrows()))
        rows.append({"name": clean_name(lead.station_name), "source": lead.source,
                     "site_ids": ";".join(dict.fromkeys(same_src.site_id.astype(str))),
                     "lat": round(loc.lat, 6), "lon": round(loc.lon, 6),
                     "location_from": loc.key, "nhd_dist_m": round(loc.nhd_dist_m),
                     "capacity_af": round(capacity(s), 1), "record_start": s.index.min().date(),
                     "record_end": s.index.max().date(), "n_days": len(s),
                     "also_in": ";".join(f"{x.source}:{x.site_id}" for _, x in grp[grp.source != lead.source].iterrows()),
                     "station_names": " | ".join(grp.station_name)})
    sites = pd.DataFrame(rows)
    keep = sites[sites.capacity_af > MIN_CAPACITY_AF].sort_values("capacity_af", ascending=False)
    keep.to_csv(C.STORAGE_SITES_PATH, index=False)
    print(f"{len(sites)} reservoirs after merging; {len(keep)} over {MIN_CAPACITY_AF} af "
          f"-> {C.STORAGE_SITES_PATH} ({keep.source.value_counts().to_dict()})")
    sites[sites.capacity_af <= MIN_CAPACITY_AF].to_csv(C.STORAGE_RAW_DIR / "sites_below_min_capacity.csv", index=False)
    return keep


def update_storage(use_cache=False):
    """Daily storage (af) of the sites in STORAGE_SITES_PATH -> C.STORAGE_PATH (one column per name).
    Several site ids of one source are combined (first non-missing value)."""
    C.STORAGE_RAW_DIR.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(C.STORAGE_SITES_PATH, dtype={"site_ids": str})
    cols, dcols = {}, {}
    for _, r in sites.iterrows():
        s, ds = None, None
        for sid in str(r.site_ids).split(";"):
            x = download(r.source, sid, use_cache=use_cache)
            if x is not None:
                s = x if s is None else s.combine_first(x)
            if r.source == "usbr":
                y = download(r.source, sid, use_cache=use_cache, delta=True)
                if y is not None:
                    ds = y if ds is None else ds.combine_first(y)
        if s is None:
            print(f"  storage: no record for {r['name']}")
            continue
        cols[r["name"]] = s
        if ds is not None:
            dcols[r["name"]] = ds
    for out, c, what in ((C.STORAGE_PATH, cols, "storage"), (C.STORAGE_DS_PATH, dcols, "USBR delta storage")):
        df = pd.DataFrame(c).sort_index()
        df = df[~df.index.duplicated()].asfreq("D")
        df.index.name = "date"
        df.to_parquet(out)
        print(f"storage: {what} of {df.shape[1]} of {len(sites)} reservoirs written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-sites", action="store_true", help="one-off: rebuild storage_reservoirs.csv")
    p.add_argument("--cached", action="store_true", help="use cached raw downloads")
    a = p.parse_args()
    if a.build_sites:
        build_sites(use_cache=a.cached)
    else:
        update_storage(use_cache=a.cached)

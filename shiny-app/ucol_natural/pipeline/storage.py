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

QC (qc_storage), worked out in scripts/v3/cdss_storage_poc.py and applied to every source:
  capacity = capacity() (robust maximum, stored in the site table); NaN outside [0, 1.05 x capacity];
  Hampel filter (NaN when > 5 robust SDs and > 2% of capacity from the HAMPEL_WINDOW-day centered
  median, or > HAMPEL_CAP_FRAC of capacity from it whatever the SD; readings with < 3 neighbours in the
  window are kept);
  NaN for water years stuck at 0; NaN for excursions that jump > 15% of capacity and back within
  60 days; CDSS partial days (< 75% of the year's usual number of readings) dropped at download.
storage_change_cfs: QC'd storage, gap fill (FILL_WINTER_DAYS / FILL_SUMMER_DAYS), daily difference in
cfs (+ = filling); naturalize.py applies a 15-day centered mean (STORAGE_SMOOTH_DAYS).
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
SMOOTH_DAYS = 1                              # centered mean of storage before differencing; 1 = none (was 30 until 2026-12-14)
# gap fill, as for streamflow but looser in summer: storage changes slowly, and early USBR records
# (before ~2004) have one or two readings a month; winter gaps cover CDSS telemetry shut off when ice
# forms (Upper Blue: mid-November to late May)
# Hampel window and threshold cap (2026-12-14; was 7 days, uncapped). A 7-day window of noisy winter
# telemetry set its own threshold near the whole capacity (Yamcolo 2010: readings swinging
# 6,000-9,000 af on a 9,844 af reservoir passed), and sparse winter readings had < 3 neighbours
# and were never tested. The cap also removes some real short swings (Crystal's hydropower
# re-regulation, Willow Creek pumping); the 15-day storage mean in naturalize.py makes that minor.
HAMPEL_WINDOW = 31
HAMPEL_CAP_FRAC = 0.05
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
def fetch_usbr(site_id):
    r = requests.get(f"{USBR_URL}/{site_id}/csv/17.csv", timeout=TIMEOUT)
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


def raw_path(source, site_id):
    return C.STORAGE_RAW_DIR / f"{source}_{re.sub(r'[^A-Za-z0-9_.-]', '_', str(site_id))}.csv"


def download(source, site_id, use_cache=False):
    """Daily storage (af) of one station; cached copy on failure (or when use_cache)."""
    path = raw_path(source, site_id)
    if not (use_cache and path.exists()):
        try:
            s = FETCH[source](site_id)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            s.rename("storage_af").rename_axis("date").to_csv(path)
        except Exception as e:
            print(f"  storage download failed for {source} {site_id}: {e}"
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


def _drop_excursions(t, cap, jump_frac=0.15, max_days=60):
    """NaN between a jump (> jump_frac x capacity) and a later opposite jump of similar size
    (0.5-2x) within max_days: a dropout or level shift that comes back."""
    d = t.dropna().diff()
    jumps = d[d.abs() > jump_frac * cap]
    bad = pd.Series(False, index=t.index)
    used = set()
    for i, (day, size) in enumerate(jumps.items()):
        if day in used:
            continue
        for day2, size2 in jumps.iloc[i + 1:].items():
            if (day2 - day).days > max_days:
                break
            if np.sign(size2) != np.sign(size) and 0.5 <= -size2 / size <= 2:
                bad.loc[day:day2 - pd.Timedelta(days=1)] = True
                used.update([day, day2])
                break
    return t.where(~bad)


def qc_storage(s, cap=None):
    """QC'd daily storage (af) on a daily index from WY1980 on."""
    days = pd.date_range(C.START_DATE, C.end_date())
    s = s.reindex(days)
    cap = capacity(s) if cap is None else cap
    t = s.where(s.between(0, 1.05 * cap))
    med = t.rolling(HAMPEL_WINDOW, center=True, min_periods=3).median()
    mad = (t - med).abs().rolling(HAMPEL_WINDOW, center=True, min_periods=3).median()
    # readings with < 3 neighbours in the window (monthly / semi-monthly early USBR records) can't be
    # tested and are kept
    thr = np.minimum(np.maximum(5 * 1.4826 * mad.fillna(0), 0.02 * cap), HAMPEL_CAP_FRAC * cap)
    t = t.where(med.isna() | ((t - med).abs() <= thr))
    stuck = t.groupby(wy(t.index)).transform(lambda x: x.notna().any() and (x.dropna() == 0).all())
    t = t.where(~stuck.astype(bool))
    return _drop_excursions(t, cap)


def median_annual_swing(s, cap=None, min_frac=0.8):
    """Median over water years (>= min_frac of days present) of max - min storage (af), from the
    same QC'd, gap-filled storage as storage_change_cfs. NaN when no water year qualifies."""
    t = qc_storage(s, cap)
    t = C.fill_discharge_data(t.rename("s").to_frame(), ("s",), winter_max_days=FILL_WINTER_DAYS,
                              summer_max_days=FILL_SUMMER_DAYS)["s"]
    w = wy(t.index)
    ok = t.notna().groupby(w).mean() >= min_frac
    sw = (t.groupby(w).max() - t.groupby(w).min())[ok]
    return float(sw.median()) if len(sw) else np.nan


def storage_change_cfs(s, cap=None):
    """Daily storage change (cfs, + = filling): QC, gap fill (C.fill_discharge_data:
    Oct-Apr gaps <= FILL_WINTER_DAYS, May-Sep gaps <= FILL_SUMMER_DAYS), SMOOTH_DAYS centered
    mean when > 1, daily difference. NaN where there is no storage."""
    t = qc_storage(s, cap)
    t = C.fill_discharge_data(t.rename("s").to_frame(), ("s",), winter_max_days=FILL_WINTER_DAYS,
                              summer_max_days=FILL_SUMMER_DAYS)["s"]
    if SMOOTH_DAYS > 1:
        t = t.rolling(SMOOTH_DAYS, center=True, min_periods=SMOOTH_DAYS // 2).mean()
    return t.diff() / 1.98347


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
    cols = {}
    for _, r in sites.iterrows():
        s = None
        for sid in str(r.site_ids).split(";"):
            x = download(r.source, sid, use_cache=use_cache)
            if x is not None:
                s = x if s is None else s.combine_first(x)
        if s is None:
            print(f"  storage: no record for {r['name']}")
            continue
        cols[r["name"]] = s
    df = pd.DataFrame(cols).sort_index()
    df = df[~df.index.duplicated()].asfreq("D")
    df.index.name = "date"
    df.to_parquet(C.STORAGE_PATH)
    print(f"storage: {df.shape[1]} of {len(sites)} reservoirs written to {C.STORAGE_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-sites", action="store_true", help="one-off: rebuild storage_reservoirs.csv")
    p.add_argument("--cached", action="store_true", help="use cached raw downloads")
    a = p.parse_args()
    if a.build_sites:
        build_sites(use_cache=a.cached)
    else:
        update_storage(use_cache=a.cached)

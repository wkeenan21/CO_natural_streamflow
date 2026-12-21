"""
Official site ID and name of every diversion and trigger reservoir, for the app's map popups (one-off).

    python pipeline/site_names.py      # rerun after adding sites to the master table or storage_reservoirs.csv

The ID is the one the pipeline downloads the record with: Colorado DWR structure (WDID), Utah DWRi station,
Wyoming SEO station, New Mexico OSE site, USBR HydroData site or USGS gage. Wyoming sites with a number of
4 characters or fewer have no online record (diversions.download_source, wy_offline), so they get no official ID.
Reservoirs use the first station name of the record's own source (storage_reservoirs.csv, no download).
Names not returned are left empty and reported; the app then shows the ID alone above our own name.

Writes spatial_data/site_names.csv: kind (diversion / reservoir), key (shortID / name), official_id, official_name
"""
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import pandas as pd
import requests

import common as C

WORKERS = 4          # simultaneous requests per agency
TRIES = 4


def _get(url, **params):
    for k in range(TRIES):
        try:
            r = requests.get(url, params=params or None, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if k == TRIES - 1:
                raise
            time.sleep(2 * (k + 1))


def _clean(s):
    return re.sub(r"\s+", " ", html.unescape(str(s))).strip()


def _each(fn, ids):
    """{id: name} with one request per id; failures are reported and left out."""
    def one(i):
        err = "not returned"
        for k in range(TRIES):          # Utah's server fails at random on some requests
            time.sleep(2 * k)
            try:
                n = fn(i)
                if n:
                    return i, n
            except Exception as e:
                err = type(e).__name__
        print(f"  no name for {i}: {err}")
        return i, None
    with ThreadPoolExecutor(WORKERS) as ex:
        return {i: _clean(n) for i, n in ex.map(one, ids) if n}


def cdss(ids):
    def batch(b):
        j = _get("https://dwr.state.co.us/Rest/GET/api/v2/structures/", format="json", wdid=",".join(b),
                 fields="wdid,structureName", pageSize=500).json()
        return {x["wdid"]: _clean(x["structureName"]) for x in j["ResultList"]}
    out = {}
    with ThreadPoolExecutor(WORKERS) as ex:
        for d in ex.map(batch, [ids[i:i + 50] for i in range(0, len(ids), 50)]):
            out.update(d)
    return out


def utdwr(ids):
    def one(i):
        t = _get("https://www.waterrights.utah.gov/cgi-bin/dvrtview.exe", STATION_ID=i,
                 RECORD_YEAR=C.end_date().year, Modinfo="Daily_Comma").text
        m = re.search(r"Station Name:\s*(.*?)\s*Daily comma delimited", re.sub(r"<[^>]+>", " ", t), re.S)
        return m and m.group(1)
    return _each(one, ids)


def wyseo(ids):
    def one(i):
        # header rows of the export: station id, station name, dataset
        for ds in ("Discharge.Discharge", "Discharge.Discharge (cfs)"):
            L = _get("https://seoflow.wyo.gov/Export/BulkExport", **{
                "DateRange": "Days7", "TimeZone": 0, "Calendar": "CALENDARYEAR", "Interval": "Daily", "Step": 1,
                "ExportFormat": "csv", "TimeAligned": "True", "RoundData": "False", "IncludeGradeCodes": "False",
                "IncludeApprovalLevels": "False", "IncludeInterpolationTypes": "False",
                "Datasets[0].DatasetName": f"{ds}@{i}", "Datasets[0].Calculation": "Aggregate",
                "Datasets[0].UnitId": 208}).text.splitlines()
            if len(L) > 2 and L[1].split(",")[-1].strip() == i and L[2].strip(", "):
                return L[2].lstrip(",").strip('" ')
    return _each(one, ids)


def nmose(ids):
    t = _get("http://meas.ose.state.nm.us/").text
    found = {i: _clean(re.sub(r"<[^>]+>", " ", n))
             for i, n in re.findall(r'<a href="site\.jsp\?id=(\d+)&[^"]*">(.*?)</a>', t, re.S)}
    return {i: found[i] for i in ids if found.get(i)}


def usbr(ids):
    m = pd.read_csv(StringIO(_get("https://www.usbr.gov/uc/water/hydrodata/gage_data/meta.csv").text),
                    dtype=str, low_memory=False)
    m = m.drop_duplicates("site_id").set_index("site_id")["site_metadata.site_name"]
    return {i: _clean(m[i]) for i in ids if i in m.index}


def usgs(ids):
    t = _get("https://waterservices.usgs.gov/nwis/site/", format="rdb", sites=",".join(ids)).text
    return {p[1]: _clean(p[2]) for p in (x.split("\t") for x in t.splitlines()) if p[0] == "USGS"}


SOURCES = {"CDSS": ("cdssID", cdss), "UTDWR": ("utdwrID", utdwr), "WYSEO": ("wyseoID", wyseo),
           "NMOSE": ("nmoseID", nmose), "USBR": ("usbrID", usbr), "USGS": ("usgsID", usgs)}


def diversions():
    m = pd.read_csv(C.DIVERSION_MASTER_CSV, dtype=str)
    m["official_id"] = ""
    for src, (col, _) in SOURCES.items():
        k = m["dataSource"] == src
        m.loc[k, "official_id"] = m.loc[k, col].fillna("").str.replace("USGS_", "", regex=False).str.strip()
    offline = (m["dataSource"] == "WYSEO") & (m["official_id"].str.len() <= 4)
    m.loc[offline, "official_id"] = ""

    def names(src):
        ids = sorted(set(m.loc[(m["dataSource"] == src) & (m["official_id"] != ""), "official_id"]))
        try:
            got = SOURCES[src][1](ids)
        except Exception as e:
            print(f"  {src}: name download failed ({e})")
            got = {}
        print(f"{src}: {len(got)} of {len(ids)} names; missing {sorted(set(ids) - set(got))}")
        return src, got
    with ThreadPoolExecutor(len(SOURCES)) as ex:
        got = dict(ex.map(names, SOURCES))
    m["official_name"] = [got[s].get(i, "") for s, i in zip(m["dataSource"], m["official_id"])]
    print(f"diversions without an official ID: {(m['official_id'] == '').sum()}")
    return m.assign(kind="diversion", key=m["shortID"])[["kind", "key", "official_id", "official_name"]]


def reservoirs():
    r = pd.read_csv(C.STORAGE_SITES_PATH, dtype=str)
    # Wyoming ids are dataset names, 'Total Storage.Total Storage@0407NF01': the station is after the @
    ids = [[x.split("@")[-1] for x in s.split(";")] for s in r["site_ids"]]
    names = [re.sub(rf"\s*-\s*{re.escape(i[0])}$", "", _clean(n.split(" | ")[0]))
             for n, i in zip(r["station_names"], ids)]
    return pd.DataFrame({"kind": "reservoir", "key": r["name"], "official_id": [", ".join(i) for i in ids],
                         "official_name": names})


if __name__ == "__main__":
    out = pd.concat([diversions(), reservoirs()], ignore_index=True)
    out.to_csv(C.SITE_NAMES_PATH, index=False)
    print(f"wrote {len(out)} sites to {C.SITE_NAMES_PATH}")

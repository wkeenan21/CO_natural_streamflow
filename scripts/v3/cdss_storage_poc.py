"""
Proof of concept (no pipeline change): daily reservoir storage from the Colorado DWR / CDSS REST API
for Colorado reservoirs that USBR HydroData does not carry (CASES): Upper Blue Reservoir (BLURESCO,
WDID 3603570) at Blue River at Blue River, CO (09046490), and Yamcolo Reservoir (YAMRESCO, WDID 5804240)
at Yampa River above Stagecoach Reservoir, CO (09237450).

Two CDSS sources of storage (acre-feet):
  telemetry   telemetrystations/telemetrytimeseriesday, parameter STORAGE: daily mean of the
              15-minute telemetry, provisional, from the station's period of record (1989 here).
  stagevolume structures/divrec/stagevolume: the water commissioner's approved reservoir record
              (one volume per observation date; daily in some years, a few readings in others).
The daily structures/divrec/divrecday records are water-class accounting (storage by source/use),
not total contents, so they are not used.

Then (no naturalization rerun): new Q_NAT2 = stored Q_NAT2 + daily dS (cfs, + = filling; 0 where
there is no storage value). dS comes from the QC'd telemetry only, linearly interpolated across
gaps <= 60 days and smoothed with a 30-day centered mean; the approved readings set the capacity used
in the QC and are plotted for reference, compared with observed flow and the stored Q_NAT2, plus an inventory of every CDSS STORAGE telemetry station in the Colorado
part of the UCRB (water divisions 4-7) to size a pipeline integration.

    python scripts/v3/cdss_storage_poc.py

CDSS_API_KEY is used if set (the API works without one at a lower daily request limit).
Reads  pipeline/data/naturalized_full/<gage>.parquet, spatial_data basins,
       NHD reservoirs, trigger_reservoir_storage_sites.csv
Writes pipeline/data/cdss_storage/ (raw downloads), plots/cdss_storage_poc_<gage>_2020_2025.pdf
       (storage and observed / previous / new Q_NAT2 hydrographs, trailing 10-day mean, 2020-2025),
       plots/cdss_storage_poc_inventory.csv
"""
import os
from io import StringIO
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "shiny-app" / "ucol_natural"
DATA = APP / "pipeline" / "data"
RAW = DATA / "cdss_storage"
OUT = REPO / "plots"
API = "https://dwr.state.co.us/Rest/GET/api/v2"
AF_PER_CFS_DAY = 1.98347
CMS_TO_CFS = 35.3146667



def get_csv(endpoint, params):
    """All pages of a CDSS csvforced query as one DataFrame (2 header lines before the columns)."""
    params = {"format": "csvforced", "pageSize": 50000, **params}
    key = os.environ.get("CDSS_API_KEY")
    if key:
        params["apiKey"] = key
    frames, page = [], 1
    while True:
        r = requests.get(f"{API}/{endpoint}", params={**params, "pageIndex": page}, timeout=300)
        r.raise_for_status()
        head = pd.read_csv(StringIO(r.text), nrows=1)
        frames.append(pd.read_csv(StringIO(r.text), skiprows=2))
        if page >= int(head["PageCount"].iloc[0]):
            return pd.concat(frames, ignore_index=True)
        page += 1


def cached(name, endpoint, params):
    path = RAW / f"{name}.csv"
    if not path.exists():
        get_csv(endpoint, params).to_csv(path, index=False)
    return pd.read_csv(path)


def telemetry_storage(abbrev):
    df = cached(f"telemetry_{abbrev}", "telemetrystations/telemetrytimeseriesday/",
                {"abbrev": abbrev, "parameter": "STORAGE", "dateFormat": "dateOnly",
                 "startDate": "10/01/1979", "endDate": pd.Timestamp.today().strftime("%m/%d/%Y")})
    df = df.set_index(pd.to_datetime(df["measDate"]))
    # a daily mean of < 75% of the year's usual number of readings is often a dropout's partial day
    # (the usual count is 96 for 15-minute data, 24 for hourly, e.g. Yamcolo before 2010)
    usual = df["measCount"].where(df["measValue"].notna()).groupby(df.index.year).transform(
        lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
    partial = df["measValue"].notna() & (df["measCount"] < 0.75 * usual)
    s = df["measValue"].where(~partial).rename("telemetry_af")
    print(f"telemetry partial days dropped (< 75% of the usual readings): {partial.sum()}")
    return s, df["flagA"]


def stagevolume_storage(wdid):
    df = cached(f"stagevolume_{wdid}", "structures/divrec/stagevolume/", {"wdid": wdid})
    s = df.set_index(pd.to_datetime(df["dataMeasDate"]).dt.normalize())["volume"]
    return s[~s.index.duplicated(keep="last")].sort_index().rename("stagevolume_af")


def wy(idx):
    return idx.year + (idx.month >= 10)


def inventory():
    """Every CDSS telemetry station with a STORAGE parameter in water divisions 4-7 (Colorado UCRB)."""
    frames = []
    for div in (4, 5, 6, 7):
        frames.append(cached(f"storage_stations_div{div}", "telemetrystations/telemetrystation/",
                             {"division": div, "parameter": "STORAGE", "includeThirdParty": "true"}))
    st = pd.concat(frames, ignore_index=True).drop_duplicates("abbrev")
    # the API's parameter filter does not restrict the station list: keep storage stations
    st = st[(st["parameter"] == "STORAGE") | (st["stationType"] == "Storage Structure")]
    st = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.longitude, st.latitude), crs=4326).to_crs(5070)

    basins = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_basins.parquet").to_crs(5070)
    ucol = gpd.read_parquet(APP / "spatial_data" / "UCOL.parquet").to_crs(5070).union_all()
    st = st[st.within(ucol)].copy()
    # smallest gaged basin containing each station (gage-level relevance)
    j = gpd.sjoin(st, basins[["area_km2", "geometry"]], predicate="within")
    j = j.sort_values("area_km2").groupby(level=0).head(1)
    st["smallest_basin"] = j["gage"].reindex(st.index) if "gage" in j else j["index_right"].reindex(st.index)
    st["n_basins"] = gpd.sjoin(st, basins[["geometry"]], predicate="within").groupby(level=0).size().reindex(st.index).fillna(0).astype(int)

    # NHD surface area of the reservoir the station sits on (nearest polygon within 1 km)
    nhd = gpd.read_parquet(APP / "spatial_data" / "all_UCOL_reservoirs.parquet").to_crs(5070)
    nhd["geometry"] = nhd.geometry.make_valid()
    near = gpd.sjoin_nearest(st[["geometry"]], nhd[["gnis_name", "areasqkm", "geometry"]],
                             max_distance=1000, distance_col="nhd_dist_m")
    near = near[~near.index.duplicated()]
    st = st.join(near[["gnis_name", "areasqkm", "nhd_dist_m"]])

    usbr = pd.read_csv(APP / "spatial_data" / "trigger_reservoir_storage_sites.csv")
    st["in_usbr_list"] = st["gnis_name"].isin(usbr["gnis_name"])
    st["por_start"] = pd.to_datetime(st["stationPorStart"], utc=True).dt.year
    st["por_end"] = pd.to_datetime(st["stationPorEnd"], utc=True).dt.year
    cols = ["abbrev", "stationName", "wdid", "division", "dataSourceAbbrev", "stationStatus",
            "por_start", "por_end", "gnis_name", "areasqkm", "nhd_dist_m", "in_usbr_list",
            "smallest_basin", "n_basins"]
    return st[cols].sort_values("areasqkm", ascending=False)


CASES = [  # gage, gage name, reservoir name, telemetry abbrev, WDID
    ("09046490", "Blue River at Blue River, CO", "Upper Blue Reservoir", "BLURESCO", "3603570"),
    ("09237450", "Yampa River above Stagecoach Reservoir, CO", "Yamcolo Reservoir", "YAMRESCO", "5804240"),
]
FIG_START, FIG_END = "2020-01-01", "2025-12-31"
STORAGE_SMOOTH_DAYS = 30  # centered rolling mean on the interpolated QC'd telemetry storage
SMOOTH_DAYS = 10  # trailing rolling mean (this day and the 9 before) applied to the plotted flows (statistics stay daily)


def drop_excursions(t, cap, jump_frac=0.15, max_days=60):
    """NaN the values between a jump (|daily change| > jump_frac x capacity, across gaps too) and a
    later opposite jump of similar size (0.5-2x) within max_days: a sensor dropout or level shift
    that comes back (Yamcolo 2025-01, Upper Blue 2024-08). Real fills and drawdowns are far slower
    (Upper Blue fills 0 -> 2,100 af in ~3 weeks, < 5% of capacity a day)."""
    v = t.dropna()
    d = v.diff()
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


def storage_series(abbrev, wdid):
    """QC'd daily storage (af) from CDSS telemetry + approved stage-volume. Returns (best, telemetry QC,
    stagevolume, capacity)."""
    tel, tel_flag = telemetry_storage(abbrev)
    sv = stagevolume_storage(wdid)
    days = pd.date_range("1980-10-01", pd.Timestamp.today().normalize())
    both = pd.concat([tel.reindex(days), sv.reindex(days)], axis=1)
    ov = both.dropna()
    print(f"telemetry: {tel.notna().sum()} days with a value ({tel.dropna().index.min().date()} -"
          f" {tel.dropna().index.max().date()}), flags {tel_flag.value_counts(dropna=False).to_dict()}")
    print(f"stagevolume: {sv.notna().sum()} readings ({sv.index.min().date()} - {sv.index.max().date()})")
    if len(ov):
        d = ov["telemetry_af"] - ov["stagevolume_af"]
        print(f"overlap {len(ov)} days: telemetry - stagevolume median {d.median():.1f} af, "
              f"95th pct |diff| {d.abs().quantile(.95):.1f} af, r = {ov.corr().iloc[0, 1]:.3f}")
    cov = both.notna().groupby(wy(both.index)).mean().mul(100).round(0)
    print("days with a value per water year (%):\n", cov.loc[2015:].T.to_string())

    # QC. Capacity = largest approved volume (the structure record has no capacity field).
    # Telemetry: NaN outside [0, 1.05 x capacity]; Hampel filter (NaN when more than 5 robust SDs,
    # and more than 2% of capacity, from the 7-day centered median); NaN for whole water years stuck
    # at 0 (dead sensor, e.g. 2007); NaN for excursions that jump away and back (drop_excursions).
    cap = sv.max()
    t = both["telemetry_af"].where(both["telemetry_af"].between(0, 1.05 * cap))
    med = t.rolling(7, center=True, min_periods=3).median()
    mad = (t - med).abs().rolling(7, center=True, min_periods=3).median()
    t = t.where((t - med).abs() <= np.maximum(5 * 1.4826 * mad, 0.02 * cap))
    stuck = t.groupby(wy(t.index)).transform(lambda x: x.notna().any() and (x.dropna() == 0).all())
    t = t.where(~stuck.astype(bool))
    t = drop_excursions(t, cap)
    n_bad = both["telemetry_af"].notna().sum() - t.notna().sum()
    print(f"capacity {cap:.0f} af; telemetry QC removed {n_bad} of {both['telemetry_af'].notna().sum()} days")
    ov2 = pd.concat([t, both["stagevolume_af"]], axis=1).dropna()
    if len(ov2):
        d2 = ov2.iloc[:, 0] - ov2.iloc[:, 1]
        print(f"after QC, overlap {len(ov2)} days: median diff {d2.median():.1f} af, "
              f"|diff| > 10% of capacity on {(d2.abs() > 0.1 * cap).mean()*100:.0f}% of days, r = {ov2.corr().iloc[0, 1]:.3f}")

    # best daily series: approved stagevolume in water years where it is (near) daily (>= 80% of
    # days), otherwise QC'd telemetry, with sparse approved readings filling only telemetry gaps
    # (mixing them into telemetry where both exist makes one-day steps). Then linear interpolation
    # across gaps <= 60 days.
    sv_d = both["stagevolume_af"]
    sv_daily_wy = sv_d.notna().groupby(wy(sv_d.index)).transform("mean") >= 0.8
    best = sv_d.where(sv_daily_wy).combine_first(t).combine_first(sv_d)
    best = best.interpolate(limit=60, limit_area="inside")
    print(f"daily storage coverage after <=60-day gap fill since WY1981: {best.notna().mean()*100:.0f}%")
    return best, t, sv_d, cap


def run_case(gage, gage_name, res_name, abbrev, wdid):
    print(f"\n===== {gage} {gage_name} / {res_name} ({abbrev}, WDID {wdid}) =====")
    best, t, sv_d, cap = storage_series(abbrev, wdid)
    # storage used for dS: the QC'd telemetry only (approved readings are used just for the capacity
    # in the QC), linearly interpolated across gaps <= 60 days, then a 30-day centered rolling mean.
    # NaN where there is no telemetry (before the station's record, long gaps): the new Q_NAT2
    # equals the previous one there.
    stor = t.interpolate(limit=60, limit_area="inside").rolling(
        STORAGE_SMOOTH_DAYS, center=True, min_periods=STORAGE_SMOOTH_DAYS // 2).mean()
    print(f"smoothed telemetry storage: {stor.notna().mean()*100:.0f}% of days since WY1981, "
          f"{stor.loc[FIG_START:FIG_END].notna().mean()*100:.0f}% in the figure window")
    dS = stor.diff() / AF_PER_CFS_DAY   # cfs, + = filling

    nat = pd.read_parquet(DATA / "naturalized_full" / f"{gage}.parquet")
    nat = nat.set_index(pd.to_datetime(nat["date"]))
    df = pd.concat([nat["Q_unfilled_cfs"].rename("Q_obs_cfs"), nat["Q_cfs"].rename("Q_cfs"),
                    nat["Q_NAT2_cfs"].rename("Q_NAT2_cfs"), dS.rename("dS_cfs")], axis=1).loc["1981":]
    # new natural flow: previous Q_NAT2 + storage change (dS = 0 where there is no storage value)
    df["Q_NAT2_new_cfs"] = df["Q_NAT2_cfs"] + df["dS_cfs"].fillna(0)
    ok = df.dropna(subset=["Q_cfs", "Q_NAT2_cfs", "dS_cfs"])
    mon = ok.groupby(ok.index.month)[["Q_cfs", "Q_NAT2_cfs", "dS_cfs", "Q_NAT2_new_cfs"]].mean()
    print(f"{gage} on {len(ok)} days with dS: mean Q {ok.Q_cfs.mean():.1f} cfs, mean Q_NAT2 {ok.Q_NAT2_cfs.mean():.1f},"
          f" mean dS {ok.dS_cfs.mean():+.2f}, mean |dS| {ok.dS_cfs.abs().mean():.2f} cfs")
    print("monthly mean, all years (cfs):\n", mon.round(1).T.to_string())
    print(f"new Q_NAT2 < 0 on {(ok.Q_NAT2_new_cfs < 0).sum()} days")

    w = df.loc[FIG_START:FIG_END]
    wy_tab = w.groupby(wy(w.index))[["Q_obs_cfs", "Q_NAT2_cfs", "Q_NAT2_new_cfs", "dS_cfs"]].mean()
    print(f"{FIG_START[:4]}-{FIG_END[:4]} mean by water year (cfs; partial WY2020/2026):\n", wy_tab.round(1).to_string())
    print(f"  storage coverage in window: {best.loc[FIG_START:FIG_END].notna().mean()*100:.0f}% of days; "
          f"new Q_NAT2 < 0 on {(w.Q_NAT2_new_cfs < 0).sum()} days")

    # ---- figure: storage (top) and daily hydrographs (bottom), 2020-2025 ----
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    s = slice(FIG_START, FIG_END)
    ax[0].plot(t.loc[s].index, t.loc[s], lw=0.8, color="tab:blue", label="CDSS telemetry (provisional, QC)")
    ax[0].plot(sv_d.loc[s].index, sv_d.loc[s], ".", ms=2, color="tab:orange", label="CDSS stage-volume (approved, reference only)")
    ax[0].plot(stor.loc[s].index, stor.loc[s], lw=1.2, color="k",
               label=f"telemetry, interpolated + {STORAGE_SMOOTH_DAYS}-day centered mean (used for dS)")
    ax[0].set_ylim(0, 1.15 * cap); ax[0].set_ylabel("Storage (af)")
    ax[0].set_title(f"{res_name} ({abbrev} / WDID {wdid})", fontsize=10); ax[0].legend(fontsize=8, loc="upper left")
    # smoothed on the full record, then cut to the window (the first days of the window use late 2019)
    sm = df[["Q_obs_cfs", "Q_NAT2_cfs", "Q_NAT2_new_cfs"]].rolling(
        SMOOTH_DAYS, min_periods=SMOOTH_DAYS // 2 + 1).mean().loc[FIG_START:FIG_END]
    ax[1].plot(sm.index, sm.Q_obs_cfs, lw=0.9, color="0.35", label="Q observed")
    ax[1].plot(sm.index, sm.Q_NAT2_cfs, lw=0.9, color="tab:blue", label="Q_NAT2 previous")
    ax[1].plot(sm.index, sm.Q_NAT2_new_cfs, lw=0.9, color="tab:red", label="Q_NAT2 new (previous + dS of smoothed telemetry storage)")
    ax[1].axhline(0, color="k", lw=0.4)
    ax[1].set_ylabel(f"Flow, trailing {SMOOTH_DAYS}-day mean (cfs)"); ax[1].legend(fontsize=8, loc="upper left")
    ax[1].set_xlim(pd.Timestamp(FIG_START), pd.Timestamp(FIG_END))
    fig.suptitle(f"{gage_name} ({gage})", fontsize=11)
    fig.tight_layout()
    pdf = OUT / f"cdss_storage_poc_{gage}_2020_2025.pdf"
    fig.savefig(pdf)
    fig.savefig(RAW / f"cdss_storage_poc_{gage}_2020_2025.png", dpi=80)  # quick look
    plt.close(fig)
    print(f"wrote {pdf}")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for case in CASES:
        run_case(*case)

    # ---- feasibility: inventory of CDSS storage stations in the Colorado UCRB ----
    inv = inventory()
    inv.to_csv(OUT / "cdss_storage_poc_inventory.csv", index=False)
    on_nhd = inv["gnis_name"].notna()
    print(f"\nCDSS STORAGE telemetry stations inside the UCRB: {len(inv)} "
          f"({(inv.stationStatus == 'Active').sum()} active); in a gaged basin: {(inv.n_basins > 0).sum()}")
    print(f"  on an NHD reservoir polygon (<= 1 km): {on_nhd.sum()}; > 3 km2: {(inv.areasqkm > 3).sum()}; "
          f"already in the USBR list: {inv.in_usbr_list.sum()}")
    print(f"  record starting by WY1981: {(inv.por_start <= 1980).sum()}; by 1990: {(inv.por_start <= 1990).sum()}")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(inv.head(60).to_string(index=False))
    print(f"wrote {OUT / 'cdss_storage_poc_inventory.csv'}")


if __name__ == "__main__":
    main()

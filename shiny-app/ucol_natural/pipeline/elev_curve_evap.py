"""Evaporation for trigger reservoirs without DRI data from a day-of-water-year curve that varies with
elevation, with a leave-one-out test over the DRI reservoirs (compared with donor_reservoir_evap.py).

Per DRI reservoir: 3-harmonic least-squares fit of daily gross depth E_hs (mm/day) on day of water year
(Oct 1 = 1), 7 coefficients. Methods (each fitted on the other 37 reservoirs in the leave-one-out):
  shape x total     mean normalized curve shape x annual total from a linear fit on elevation
  coefficients      each harmonic coefficient linear in elevation (shape and total both vary)
  coefficients +    `coefficients` curve + the daily anomaly (E - own curve) of the nearest DRI reservoir
  weather           by distance, floored at 0: adds real day-to-day and year-to-year weather
Volume = depth x area (median DRI area_m2 in the test; NHD polygon area for targets, as donor_reservoir_evap).

Outputs (C.EVAP_DIR): elev_curve_loo.csv, elev_curve_loo_summary.csv, elev_curve_targets.csv,
elev_curve_evap_cfs.parquet (date x target, cfs; method --method, default best monthly NSE);
figure plots/elev_curve_evap_loo.pdf. Run donor_reservoir_evap.py first (depth files, elevations, donor_loo.csv).
"""
import argparse

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
import donor_reservoir_evap as D

NH = 3
DAYS = np.arange(1, 367)
METHODS = ["shape x total", "coefficients", "coefficients + weather"]
DEFAULT_METHOD = "coefficients + weather"   # production (naturalize.EVAP_CURVE)


def dowy(idx):
    start = pd.to_datetime({"year": idx.year - (idx.month < 10), "month": 10, "day": 1})
    return (idx - pd.DatetimeIndex(start)).days.values + 1


def design(d):
    w = 2 * np.pi * (np.asarray(d) - 1) / 365.25
    return np.column_stack([np.ones_like(w)] + [f(k * w) for k in range(1, NH + 1) for f in (np.cos, np.sin)])


def fit_coefs(e):
    e = e.dropna()
    return np.linalg.lstsq(design(dowy(e.index)), e.values, rcond=None)[0]


def curve_on(idx, beta):
    return pd.Series(design(dowy(idx)) @ beta, index=idx)


def model(coefs, elev, method):
    """Coefficients of the elevation curve at `elev` from the reservoirs in `coefs` (DataFrame name x 7)."""
    z = elev.reindex(coefs.index)
    if method == "shape x total":
        total = coefs[0] * 365.25                                   # annual mm = 365.25 x mean term
        shape = coefs.div(coefs[0], axis=0).mean()                  # curve / its mean, averaged
        b = np.polyfit(z, total, 1)
        return lambda el: shape.values * np.polyval(b, el) / 365.25
    fits = [np.polyfit(z, coefs[k], 1) for k in coefs.columns]
    return lambda el: np.array([np.polyval(f, el) for f in fits])


def nearest(t, xy, cands):
    d = np.hypot(xy.loc[cands, "x"] - xy.at[t, "x"], xy.loc[cands, "y"] - xy.at[t, "y"])
    return d.idxmin()


def run(method=None, loo=False):
    """Write elev_curve_evap_cfs.parquet (and, with loo, the leave-one-out test and figure)."""
    method = method or DEFAULT_METHOD

    depth, dri = D.dri_table()
    E = pd.DataFrame({n: d["E_mm"] for n, d in depth.items()})
    coefs = pd.DataFrame({n: fit_coefs(E[n]) for n in E}).T
    anom = E - pd.DataFrame({n: curve_on(E.index, coefs.loc[n]) for n in E})
    ev = gpd.read_parquet(C.EVAP_RESERVOIRS_PATH).drop_duplicates("RES_NAME").set_index("RES_NAME").to_crs(C.PROJ_CRS)
    xy = pd.DataFrame({"x": ev.geometry.x, "y": ev.geometry.y}).reindex(dri.index)

    pts = D.trigger_points()
    match = D.dri_match(pts)
    polys = D.target_polygons(pts)
    nhd_area = {d: polys.at[t, "area_km2"] for t, ds in match.items() if len(ds) == 1 for d in ds}

    if loo:
        rows = []
        for t in dri.index:
            others = dri.index.drop(t)
            obs = depth[t]["E_mm"] * depth[t]["area_m2"] / 1000
            for m in METHODS:
                beta = model(coefs.loc[others], dri["elev_m"], "shape x total" if m == "shape x total" else "coefficients")(
                    dri.at[t, "elev_m"])
                e = curve_on(E.index, beta)
                nb = None
                if m == "coefficients + weather":
                    nb = nearest(t, xy, others)
                    e = (e + anom[nb]).clip(lower=0)
                r = dict(reservoir=t, method=m, weather_from=nb)
                r.update(D.scores(obs, e * dri.at[t, "area_km2"] * 1e3))
                if pd.notna(nhd_area.get(t)):
                    r["annual_vol_err_pct_nhd_area"] = D.scores(obs, e * nhd_area[t] * 1e3)["annual_vol_err_pct"]
                rows.append(r)
        r = pd.DataFrame(rows)
        don = pd.read_csv(C.EVAP_DIR / "donor_loo.csv")
        don = don[don.strategy == "Z0=100 m, A0=0.5"].assign(method="donor (area + elevation)")
        allr = pd.concat([r, don[r.columns.intersection(don.columns)]], ignore_index=True)
        allr.to_csv(C.EVAP_DIR / "elev_curve_loo.csv", index=False)
        summ = allr.groupby("method", sort=False).agg(
            median_nse_daily=("nse_daily", "median"), median_nse_monthly=("nse_monthly", "median"),
            median_abs_annual_vol_err_pct=("annual_vol_err_pct", lambda x: x.abs().median()),
            p90_abs_annual_vol_err_pct=("annual_vol_err_pct", lambda x: x.abs().quantile(0.9)),
            median_abs_wy_err_pct=("median_abs_wy_err_pct", "median"),
            median_nse_annual=("nse_annual", "median"),
            median_abs_err_nhd_area_pct=("annual_vol_err_pct_nhd_area", lambda x: x.abs().median()),
            n_monthly_nse_below_0=("nse_monthly", lambda x: int((x < 0).sum())))
        summ.to_csv(C.EVAP_DIR / "elev_curve_loo_summary.csv")
        pd.set_option("display.width", 220)
        print(summ.round(3).to_string())
        print("\nworst monthly NSE per method:")
        for m, g in allr.groupby("method", sort=False):
            w = g.nsmallest(3, "nse_monthly")
            print(f"  {m}: " + ", ".join(f"{x.reservoir.title()} {x.nse_monthly:.2f}" for x in w.itertuples()))


    # ---- targets
    elev = D.srtm_elevation(polys, pts, use_ee=False)
    f = model(coefs, dri["elev_m"], "shape x total" if method == "shape x total" else "coefficients")
    ptxy = pts.set_index("name")
    out, trow = {}, []
    for t in pts["name"]:
        if t in match:
            continue
        e = curve_on(E.index, f(elev[t]))
        nb = None
        if method == "coefficients + weather":
            dd = np.hypot(xy.x - ptxy.geometry[t].x, xy.y - ptxy.geometry[t].y)
            nb = dd.idxmin()
            e = (e + anom[nb]).clip(lower=0)
        v = e * polys.at[t, "area_km2"] * 1e3
        out[t] = v * D.M3D_TO_CFS
        trow.append(dict(name=t, elev_m=elev[t], area_km2=polys.at[t, "area_km2"], area_source=polys.at[t, "source"],
                         weather_from=nb, mm_yr=e.mean() * 365.25, af_yr=v.mean() * 365.25 / 1233.48,
                         above_dri_range=elev[t] > dri.elev_m.max()))
    pd.DataFrame(out).to_parquet(C.ELEV_CURVE_EVAP_PATH)
    tab = pd.DataFrame(trow).sort_values("af_yr", ascending=False)
    tab.to_csv(C.EVAP_DIR / "elev_curve_targets.csv", index=False)
    print(f"elev curve evaporation ({method}): {len(out)} trigger reservoirs, {tab.af_yr.sum():,.0f} af/yr "
          f"-> {C.ELEV_CURVE_EVAP_PATH.name}")
    if loo:
        print(tab.round(1).to_string(index=False))

    if loo:
        # ---- figure
        show = METHODS + ["donor (area + elevation)"]
        cols = ["#9aa5b1", "#2a6f97", "#61a5c2", "#c9b28c"]
        labels = ["shape x\ntotal", "coefficients", "coefficients\n+ weather", "donor\n(area + elev)"]
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
        rng = np.random.default_rng(0)
        for ax, mcol, lab, lim in [(axs[0], "nse_daily", "Daily NSE", (-1, 1)),
                                   (axs[1], "nse_monthly", "Monthly NSE", (-1, 1)),
                                   (axs[2], "annual_vol_err_pct", "Error in mean annual volume (%)", (-40, 40))]:
            data = [allr.loc[allr.method == s, mcol].clip(*lim).values for s in show]
            bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color="k"), showfliers=False)
            for b, c in zip(bp["boxes"], cols):
                b.set_facecolor(c)
            for i, d in enumerate(data):
                ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(d)), d, s=7, color="k", alpha=0.5, zorder=3)
            ax.set_xticks(range(1, 5), labels, fontsize=8)
            ax.set_title(lab, loc="left")
            ax.axhline(0, color="0.5", lw=0.6)
            ax.set_ylim(lim)
            ax.grid(axis="y", alpha=0.3)
        ax = axs[3]
        fc = model(coefs, dri["elev_m"], "coefficients")
        cmap = plt.get_cmap("viridis")
        for el in [1200, 1600, 2000, 2400, 2800, 3200, 3600]:
            ax.plot(DAYS[:365], design(DAYS[:365]) @ fc(el), color=cmap((el - 1200) / 2400), lw=1.6,
                    ls="--" if el > dri.elev_m.max() else "-", label=f"{el} m")
        ax.set_xticks([1, 93, 183, 274], ["Oct", "Jan", "Apr", "Jul"])
        ax.set_xlim(1, 365); ax.set_ylim(0)
        ax.set_ylabel("Evaporation (mm/day)")
        ax.set_title("Coefficient curve by elevation (dashed: above DRI range)", loc="left", fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        fig.suptitle(f"Elevation curves vs donor, leave-one-out over {len(dri)} DRI reservoirs", x=0.01, ha="left")
        fig.tight_layout()
        out = C.FIGURES_DIR / "elev_curve_evap_loo.pdf"
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), dpi=120, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default=DEFAULT_METHOD, choices=METHODS)
    ap.add_argument("--loo", action="store_true", help="also run the leave-one-out test and figure")
    a = ap.parse_args()
    run(a.method, a.loo)


if __name__ == "__main__":
    main()

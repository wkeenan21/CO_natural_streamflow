"""
Prototype (2026-12-18): routing + filtered local inflow ("hybrid") natural flow at reservoir gages.

Production routing: Q_NAT2 = sum(routed inflow Q_NAT2) / frac_in. It misses storms / early melt in the
ungaged area below the inflow gages. The water balance (WB) catches them but carries storage-change noise.

Hybrid, on routing days only (other days keep production Q_NAT2):
  G      = sum of routed inflow natural flow (unscaled) = Q_NAT2 x frac_in(water year)
  L_raw  = WB - G                 local (ungaged-area) natural inflow + noise
  sigma  = per calendar month: robust SD of day-to-day changes of L_raw (1.4826 MAD / sqrt 2)
  base   = WIN-day centered running median of L_raw
  events = runs >= MIN_RUN days with L_raw - base > K x sigma, extended while L_raw - base > 0
  E      = L_raw - base on event days (kept daily, full volume), else 0
  L      = WIN-day centered running mean of (L_raw - E)  +  E     (volume conserving)
  hybrid = G + L
Where WB is missing the hybrid falls back to production (G / frac_in).

Leave-one-out (--loo): for every (basin, held-out inflow gage, water year) in
inflow_validation_by_year.csv, predict the held-out gage's routed natural flow at the outlet:
  routing: G' x (1 / share - 1)          (production scaling; share = others / all gaged inflow)
  hybrid : F(WB - G') - F(WB - G)        (F = local filter above)
G' = G - routed held-out gage. Truth = held-out Q_NAT2 routed to the outlet (production Muskingum).
The hybrid test is a signal-recovery test: WB contains the held-out flow, so it checks whether the
filter keeps real inflow (timing, peaks) while removing noise, not whether WB itself is right.

    python scripts/v3/hybrid_local_inflow.py --loo
Writes plots/hybrid_loo_validation.pdf (+ .png, _by_year.csv, _by_gage.csv)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PIPE = REPO / "shiny-app" / "ucol_natural" / "pipeline"
FULL = PIPE / "data" / "naturalized_full"
FRAC = PIPE / "data" / "frac_in.csv"
NATRES = PIPE / "data" / "nat_results.csv"
VAL = PIPE / "data" / "inflow_validation_by_year.csv"
DM = REPO / "shiny-app" / "ucol_natural" / "spatial_data" / "dist_matrix.csv"

WIN = 31        # days: running median baseline and running mean of the non-event part
K = 3.0         # event threshold in noise SDs
MIN_RUN = 2     # days


def noise_sigma(L):
    """Robust SD of day-to-day changes per calendar month, mapped to each day."""
    d = L.diff()
    sig = d.groupby(L.index.month).apply(
        lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) / np.sqrt(2) if x.notna().any() else np.nan)
    return pd.Series(L.index.month.map(sig).values.astype(float), index=L.index)


def local_filter(L, win=WIN, k=K, min_run=MIN_RUN, sigma=None):
    """Filtered local inflow (Series), event mask, event excess. NaN in L stays NaN."""
    p = local_filter_parts(L, win, k, min_run, sigma)
    return p["out"], p["event"], p["E"]


def local_filter_parts(L, win=WIN, k=K, min_run=MIN_RUN, sigma=None):
    """Every step of the local filter: base, sigma, thresh, event, E, rest, out (DataFrame)."""
    sig = noise_sigma(L) if sigma is None else sigma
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
    out = (rest + E).where(L.notna())
    return pd.DataFrame({"base": base, "sigma": sig, "thresh": base + k * sig, "event": ev,
                         "E": E.where(L.notna(), 0.0), "rest": rest.where(L.notna()), "out": out})


def frac_series(g, idx):
    f = pd.read_csv(FRAC, dtype={"gage": str})
    f = f[f["gage"] == g].set_index("water_year")["frac_in"]
    wy = idx.year + (idx.month >= 10)
    return pd.Series(wy.map(f).values.astype(float), index=idx)


def load_gage(g):
    d = pd.read_parquet(FULL / f"{g}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d.set_index("date")


def hybrid(g, d=None):
    """Adds G_cfs, L_raw_cfs, L_cfs, event, hybrid_cfs to the gage's naturalized_full frame."""
    d = load_gage(g) if d is None else d
    if "Q_NAT2_scaled_cfs" in d.columns:
        # production already uses hybrid routing (naturalize.HYBRID_ROUTING): compare against the scaled
        # routing it keeps; production Q_NAT2 becomes production_hybrid_cfs
        d["production_hybrid_cfs"] = d["Q_NAT2_cfs"]
        d["Q_NAT2_cfs"] = d["Q_NAT2_scaled_cfs"].fillna(d["Q_NAT2_cfs"])
    rt = d["nat_method"].eq("routing")
    d["frac_in"] = frac_series(g, d.index)
    d["G_cfs"] = (d["Q_NAT2_cfs"] * d["frac_in"]).where(rt)
    d["L_raw_cfs"] = d["nat2_water_balance_cfs"] - d["G_cfs"]
    L, _, _ = local_filter(d["L_raw_cfs"])
    d["L_cfs"] = L
    # events relative to the routing estimate (its scaled ungaged share already carries peaks that
    # follow the gaged inflows): R = WB - Q_NAT2
    _, ev, E = local_filter((d["nat2_water_balance_cfs"] - d["Q_NAT2_cfs"]).where(rt))
    d["event"], d["E_cfs"] = ev & rt, E.where(rt, 0.0)
    d["hybrid_cfs"] = d["Q_NAT2_cfs"].where(~rt, (d["G_cfs"] + L).fillna(d["Q_NAT2_cfs"]))
    d["hybrid_ev_cfs"] = d["Q_NAT2_cfs"].where(~rt, events_volume_neutral(d["Q_NAT2_cfs"], d["E_cfs"]))
    return d


def events_volume_neutral(base, E):
    """base x c + E, c per water year so that the year's volume equals base's (routing + events)."""
    wy = base.index.year + (base.index.month >= 10)
    ok = base.notna()
    sb = base.where(ok).groupby(wy).transform("sum")
    se = E.where(ok, 0.0).groupby(wy).transform("sum")
    c = ((sb - se) / sb).where(sb != 0, 1.0)
    return base * c + E.where(ok, 0.0)


# ---------------------------------------------------------------- leave-one-out
def route(s, up, down, dm):
    sys.path.insert(0, str(PIPE))
    import naturalize as N
    return N.route_streamflow_muskingum_cfs(s, up, down, dm)


def nse(o, s):
    m = pd.concat([o, s], axis=1).dropna()
    if len(m) < 30 or m.iloc[:, 0].var() == 0:
        return np.nan
    return 1 - ((m.iloc[:, 1] - m.iloc[:, 0]) ** 2).sum() / ((m.iloc[:, 0] - m.iloc[:, 0].mean()) ** 2).sum()


def stats(o, s):
    m = pd.concat([o, s], axis=1).dropna()
    o, s = m.iloc[:, 0], m.iloc[:, 1]
    return dict(n_days=len(m), nse=nse(o, s),
                pbias=100 * (s.sum() - o.sum()) / o.sum() if o.sum() != 0 else np.nan,
                r=o.corr(s) if len(m) > 2 else np.nan,
                peak_err_pct=100 * (s.max() - o.max()) / o.max() if len(m) and o.max() > 0 else np.nan,
                rough_ratio=s.diff().abs().mean() / o.diff().abs().mean() if len(m) > 2 else np.nan)


def loo(out):
    v = pd.read_csv(VAL, dtype={"gage": str, "inflow_gage": str})
    nr = pd.read_csv(NATRES, dtype={"gage": str}).set_index("gage")
    dm = pd.read_csv(DM, dtype={"gage": str}).set_index("gage")
    rows, series = [], {}
    for g, vg in v.groupby("gage"):
        d = hybrid(g)
        WB, G, Q2 = d["nat2_water_balance_cfs"], d["G_cfs"], d["Q_NAT2_cfs"]
        U_rt = Q2 - G                   # routing's (scaled) estimate of the ungaged share
        sig = noise_sigma(WB - G)       # the basin's noise level, same for every filter run
        sigR = noise_sigma(WB - Q2)
        for h, vh in vg.groupby("inflow_gage"):
            q = load_gage(h)["Q_NAT2_cfs"].reindex(d.index).interpolate(limit=36, limit_area="inside")
            hr = route(q, h, g, dm)
            Gp = G - hr
            # hybrid without h: local inflow now = h + ungaged; minus routing's ungaged estimate -> h
            F_wo, _, _ = local_filter(WB - Gp, sigma=sig)
            p_hyb = F_wo - U_rt
            # routing prediction for every validated year
            pr = pd.Series(np.nan, index=d.index)
            for y in vh["water_year"]:
                key = f"{int(y)}_{h}_frac_inflow"
                if key in nr.columns and pd.notna(nr.at[g, key]):
                    sl = slice(f"{int(y) - 1}-10-01", f"{int(y)}-09-30")
                    pr[sl] = Gp[sl] * (1 / float(nr.at[g, key]) - 1)
            # routing + events without h: events in WB minus the routing estimate with h predicted
            _, _, E_wo = local_filter(WB - (Q2 - hr + pr), sigma=sigR)
            p_ev = events_volume_neutral(pr, E_wo.where(pr.notna(), 0.0).fillna(0.0))
            for _, row in vh.iterrows():
                y = int(row["water_year"])
                sl = slice(f"{y - 1}-10-01", f"{y}-09-30")
                key = f"{y}_{h}_frac_inflow"
                share = float(nr.at[g, key]) if key in nr.columns and pd.notna(nr.at[g, key]) else np.nan
                p_rt = Gp[sl] * (1 / share - 1)
                o = hr[sl]
                base = dict(gage=g, name=row["name"], inflow_gage=h, inflow_name=row["inflow_name"],
                            water_year=y, share=row["share"])
                rows.append({**base, "method": "routing", **stats(o, p_rt)})
                rows.append({**base, "method": "hybrid", **stats(o, p_hyb[sl])})
                rows.append({**base, "method": "events", **stats(o, p_ev[sl])})
            series[(g, h)] = pd.DataFrame({"obs": hr, "hybrid": p_hyb, "routing": pr, "events": p_ev})
            print(f"{g} <- {h}: {len(vh)} yr", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out.with_name(out.stem + "_by_year.csv"), index=False)
    return res, series


def plot_loo(res, series, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.backends.backend_pdf import PdfPages
    COL = {"routing": "#1b7837", "hybrid": "#7570b3", "events": "#e7298a", "obs": "#4d4d4d"}
    LAB = {"hybrid": "Hybrid: routed + all local inflow", "events": "Routing + events (volume neutral)"}

    w = res.pivot_table(index=["gage", "name", "inflow_gage", "inflow_name", "water_year"], columns="method",
                        values=["nse", "pbias", "r", "peak_err_pct", "rough_ratio"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    cov = pd.read_csv(VAL, dtype={"gage": str, "inflow_gage": str})[["gage", "inflow_gage", "water_year", "frac_covered"]]
    w = w.merge(cov, on=["gage", "inflow_gage", "water_year"], how="left")
    byg = w.groupby(["gage", "name", "inflow_gage", "inflow_name"]).median(numeric_only=True)
    byg["n_years"] = w.groupby(["gage", "name", "inflow_gage", "inflow_name"]).size()
    byg = byg[byg["n_years"] >= 5].reset_index()
    byg.to_csv(out.with_name(out.stem + "_by_gage.csv"), index=False)
    s = byg

    with PdfPages(out) as pdf:
        fig, axs = plt.subplots(1, 4, figsize=(21, 5.4))
        ax = axs[0]
        lo = -1
        for k in ["hybrid", "events"]:
            better = (s[f"nse_{k}"] > s["nse_routing"]).sum()
            ax.scatter(s["nse_routing"].clip(lower=lo), s[f"nse_{k}"].clip(lower=lo), s=34, color=COL[k],
                       edgecolor="white", lw=0.6, zorder=3, label=f"{LAB[k]} (higher at {better})")
        ax.plot([lo, 1], [lo, 1], color="0.5", lw=0.8)
        ax.set_xlim(lo - 0.05, 1.02); ax.set_ylim(lo - 0.05, 1.02)
        ax.set_xlabel("Routing (production scaling)"); ax.set_ylabel("Alternative")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.set_title(f"(a) Median yearly NSE, {len(s)} held-out gages with >= 5 years"
                     f"\n(values < {lo} shown at {lo})", loc="left", fontsize=10)
        ax.grid(alpha=0.3)

        ax = axs[1]
        ks = ["routing", "hybrid", "events"]
        data = [w[f"nse_{k}"].dropna() for k in ks]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
        for p, k in zip(bp["boxes"], ks):
            p.set_facecolor(COL[k]); p.set_alpha(0.5)
        for m in bp["medians"]:
            m.set_color("black")
        ax.set_xticks([1, 2, 3], [f"Routing\nmedian {w['nse_routing'].median():.2f}",
                                  f"Hybrid\nmedian {w['nse_hybrid'].median():.2f}",
                                  f"Routing + events\nmedian {w['nse_events'].median():.2f}"])
        ax.set_ylim(bottom=max(-3, ax.get_ylim()[0]))
        ax.set_ylabel("Yearly NSE (whiskers 1.5 IQR, axis cut at -3)")
        ax.set_title(f"(b) All {len(w)} held-out gage-years", loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.3)

        ax = axs[2]
        for k in ["hybrid", "events"]:
            ax.scatter(s["pbias_routing"].clip(-100, 100), s[f"pbias_{k}"].clip(-100, 100), s=34, color=COL[k],
                       edgecolor="white", lw=0.6, zorder=3, label=LAB[k])
        ax.plot([-100, 100], [-100, 100], color="0.5", lw=0.8)
        ax.axhline(0, color="0.6", lw=0.6); ax.axvline(0, color="0.6", lw=0.6)
        ax.set_xlabel("Routing"); ax.set_ylabel("Alternative")
        ax.set_title("(c) Median yearly percent bias per held-out gage\n(routing + events = routing by construction)", loc="left",
                     fontsize=10)
        ax.grid(alpha=0.3)

        # (d) by share of the basin covered by the inflow gages: the test charges real ungaged-area
        # flow that routing misses as error to the alternatives, least so where coverage is high
        ax = axs[3]
        bins = [0.6, 0.7, 0.8, 0.9, 1.01]
        lab = ["0.6-0.7", "0.7-0.8", "0.8-0.9", ">= 0.9"]
        w["cbin"] = pd.cut(w["frac_covered"], bins, labels=lab, right=False)
        med = w.groupby("cbin", observed=False)[["nse_routing", "nse_hybrid", "nse_events"]].median()
        n = w.groupby("cbin", observed=False).size()
        xs = np.arange(len(lab))
        for j, k in enumerate(["routing", "hybrid", "events"]):
            ax.bar(xs + (j - 1) * 0.26, med[f"nse_{k}"].values, width=0.24, color=COL[k],
                   label={"routing": "Routing", **LAB}[k])
        ax.set_xticks(xs, [f"{l}\nn={n[l]}" for l in lab], fontsize=8)
        ax.set_xlabel("Share of basin area covered by the inflow gages")
        ax.set_ylabel("Median yearly NSE")
        ax.set_ylim(0, 1.25)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.legend(fontsize=7.5, loc="upper left")
        ax.set_title("(d) By inflow-gage coverage (n = gage-years)", loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        fig.suptitle("Ungaged-inflow leave-one-out: held-out inflow gage predicted at the outlet "
                     "(routed natural flow); alternatives = their outlet estimate without the gage minus routing's ungaged share", x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        pdf.savefig(fig)
        fig.savefig(out.with_suffix(".png"), dpi=110)
        plt.close(fig)

        # example hydrographs: per basin, the held-out gage-year with the largest NSE gain and the median one
        ex = w.dropna(subset=["nse_routing", "nse_hybrid"]).copy()
        ex["gain"] = ex["nse_hybrid"] - ex["nse_routing"]
        picks = []
        for g, eg in ex.groupby("gage"):
            eg = eg.sort_values("gain")
            picks.append(eg.iloc[len(eg) // 2])
        picks = sorted(picks, key=lambda r: r["gage"])
        for i0 in range(0, len(picks), 6):
            chunk = picks[i0:i0 + 6]
            fig, axs = plt.subplots(len(chunk), 1, figsize=(13, 2.6 * len(chunk)), squeeze=False)
            for ax, r in zip(axs[:, 0], chunk):
                y = int(r["water_year"])
                sdf = series[(r["gage"], r["inflow_gage"])].loc[f"{y - 1}-10-01":f"{y}-09-30"]
                ax.plot(sdf.index, sdf["obs"], color=COL["obs"], lw=1.6, label="held-out gage, routed (truth)")
                ax.plot(sdf.index, sdf["routing"], color=COL["routing"], lw=1.2, label="routing prediction")
                ax.plot(sdf.index, sdf["hybrid"], color=COL["hybrid"], lw=1.2, label=LAB["hybrid"])
                ax.plot(sdf.index, sdf["events"], color=COL["events"], lw=1.2, label=LAB["events"])
                ax.axhline(0, color="0.6", lw=0.6)
                ax.set_title(f"{r['inflow_name']} ({r['inflow_gage']}) held out at {r['name']}, WY{y}: "
                             f"NSE routing {r['nse_routing']:.2f}, hybrid {r['nse_hybrid']:.2f}, "
                             f"routing + events {r['nse_events']:.2f} "
                             f"(median year of this basin)", loc="left", fontsize=9)
                ax.set_ylabel("cfs")
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
                ax.grid(alpha=0.3)
            axs[0, 0].legend(fontsize=8, loc="upper right")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return w, byg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--out", default=str(REPO / "plots" / "hybrid_loo_validation.pdf"))
    a = ap.parse_args()
    if a.loo:
        out = Path(a.out)
        res, series = loo(out)
        w, byg = plot_loo(res, series, out)
        pd.set_option("display.width", 250)
        print(byg[["name", "inflow_name", "n_years", "nse_routing", "nse_hybrid", "nse_events", "pbias_routing",
                   "pbias_hybrid", "pbias_events"]].round(2).to_string(index=False))
        for c in ["nse", "pbias", "r", "peak_err_pct", "rough_ratio"]:
            print(c, "yearly median: routing %.3f hybrid %.3f events %.3f" % tuple(
                w[f"{c}_{k}"].median() for k in ["routing", "hybrid", "events"]))
        print("wrote", out)


if __name__ == "__main__":
    main()

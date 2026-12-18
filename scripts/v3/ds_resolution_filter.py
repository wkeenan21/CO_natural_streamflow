"""
Prototype (2026-12-18): storage-change (dS) filter set by each reservoir's measurement resolution.

Storage records move in fixed level steps (~0.01 ft x surface area): Granby ~69 af (35 cfs), Stateline ~5 af
(2.5 cfs). Day-to-day dS within a few steps is resolution noise; larger, sustained changes are real.

Filter (per reservoir, on daily dS in cfs; volume conserving, symmetric):
  q      = resolution: 5th percentile of non-zero |daily storage change| (af) since 2010 (whole record if
           short), in cfs
  base   = WIN-day centered running median of dS (follows steps such as release changes without smearing)
  r      = dS - base
  events = runs >= MIN_RUN days with |r| > K x q (rises and drops), extended while r keeps its sign
  N      = r outside events (noise)
  out    = base + r on event days + WIN-day running mean of N     (sum(out) = sum(dS) up to the edges)

Variants (each + evaporation, then Muskingum-routed to the gage exactly as production):
  A  production: qc_storage + interpolation + smooth_small_changes
  B  raw storage + interpolation + resolution filter          (filter replaces every other QC step)
  C  qc_storage + interpolation + resolution filter           (filter replaces smooth_small_changes)
Water balance with each: WB = (production WB - production storage change) + routed dS.
On routed (hybrid) days: hybrid = G + hybrid_local_filter(WB - G), and "hybrid, leftover unfiltered" = WB.

    python scripts/v3/ds_resolution_filter.py
Writes plots/QC/ds_resolution_filter.pdf, ds_resolution_filter_metrics.csv, ds_resolution_filter_q.csv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

REPO = Path(__file__).resolve().parents[2]
PIPE = REPO / "shiny-app" / "ucol_natural" / "pipeline"
sys.path.insert(0, str(PIPE))
import common as C  # noqa: E402
import naturalize as N  # noqa: E402
import storage as ST  # noqa: E402

OUT = REPO / "plots" / "QC"
WIN = 15
K = 3.0
MIN_RUN = 2
AF = 1.98347
GAGES = {  # gage: (example window start, end)
    "09019500": ("2012-10-01", "2013-09-30"),   # Colorado near Granby (water balance)
    "09220000": ("2014-10-01", "2015-09-30"),   # East Fork Smiths Fork near Robertson (water balance)
    "09314500": ("1991-10-01", "1992-09-30"),   # Price at Woodside (water balance + routing)
    "09380000": ("2010-09-01", "2011-08-31"),   # Lees Ferry (routing -> hybrid)
}
COL = {"A": "#8c8c8c", "B": "#f47230", "C": "#257de0", "obs": "#4d4d4d", "hyb": "#7570b3"}
LAB = {"A": "A production QC", "B": "B raw + resolution filter", "C": "C QC + resolution filter"}


def resolution_af(s):
    d = s.diff().abs()
    nz = d[(d > 0) & d.notna()]
    recent = nz.loc["2010":]
    nz = recent if len(recent) > 365 else nz
    return float(nz.quantile(0.05)) if len(nz) else np.nan


def resolution_filter(ds, q_cfs, win=WIN, k=K, min_run=MIN_RUN):
    """Volume-conserving, edge-preserving filter of daily dS (cfs). Returns (out, event mask)."""
    if not np.isfinite(q_cfs) or ds.notna().sum() < win:
        return ds, pd.Series(False, index=ds.index)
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
    noise = rr.where(~ev, 0.0)
    out = base + rr.where(ev, 0.0) + noise.rolling(win, center=True, min_periods=1).mean()
    return out.where(ds.notna()), pd.Series(ev, index=ds.index)


def variants(inp):
    """Per-reservoir daily dS (cfs) for A, B, C (+ evaporation as production), and the resolution table."""
    raw = pd.read_parquet(C.STORAGE_PATH)
    raw.index = pd.to_datetime(raw.index)
    dsr = pd.read_parquet(C.STORAGE_DS_PATH) if C.STORAGE_DS_PATH.exists() else pd.DataFrame()
    dsr.index = pd.to_datetime(dsr.index)
    sites = inp["storage_sites"]
    days = inp["storage_dS"].index
    ev = inp.get("storage_evap", pd.DataFrame(index=days)).reindex(days)
    A = inp["storage_dS"].copy()          # production, evaporation included
    B, Cv, qrows = {}, {}, []
    for _, s in sites.iterrows():
        n = s["name"]
        if n not in raw.columns:
            continue
        x = raw[n].reindex(pd.date_range(C.START_DATE, C.end_date()))
        q_af = resolution_af(raw[n])
        q = q_af / AF
        b_ds = x.interpolate(method="time", limit_area="inside").diff() / AF
        t = ST.qc_storage(raw[n], s["capacity_af"], dsr[n] if n in dsr.columns else None)
        c_ds = ST.storage_change_cfs(None, t=t)
        B[n], evb = resolution_filter(b_ds, q)
        Cv[n], evc = resolution_filter(c_ds, q)
        qrows.append(dict(reservoir=n, resolution_af=q_af, resolution_cfs=q, threshold_cfs=K * q,
                          event_share_B=float(evb.mean()), event_share_C=float(evc.mean())))
    B = pd.DataFrame(B).reindex(days)
    Cv = pd.DataFrame(Cv).reindex(days)
    if len(ev.columns):
        B = B.add(ev.reindex(columns=B.columns), fill_value=0).where(B.notna() | ev.reindex(columns=B.columns).notna())
        Cv = Cv.add(ev.reindex(columns=Cv.columns), fill_value=0).where(Cv.notna() | ev.reindex(columns=Cv.columns).notna())
    return {"A": A, "B": B, "C": Cv}, pd.DataFrame(qrows)


def metrics(s, ev):
    x = s[ev]
    return dict(mean=x.mean(), neg_days=int((x < 0).sum()), neg_af_yr=-x.clip(upper=0).sum() * AF / (ev.sum() / 365.25),
                rough=x.diff().abs().mean(),
                rough_winter=x[x.index.month.isin([11, 12, 1, 2, 3])].diff().abs().mean())


def main():
    print("loading pipeline inputs ...", flush=True)
    inp = N.load_inputs()
    V, qtab = variants(inp)
    qtab.to_csv(OUT / "ds_resolution_filter_q.csv", index=False)
    rows, store = [], {}
    for g, (w0, w1) in GAGES.items():
        d = pd.read_parquet(C.NATURALIZED_FULL_DIR / f"{g}.parquet")
        d["date"] = pd.to_datetime(d["date"])
        d = d.set_index("date")
        res = [r for r in d.attrs.get("res", [])] or inp["storage_sites"][
            inp["storage_sites"].within(inp["basins"].loc[g, "geometry"])]["name"].tolist()
        wb0 = d["nat2_water_balance_unclipped_cfs"] - d["storage_change_cfs"].fillna(0)
        ds = {}
        for k, dS in V.items():
            loc = dict(inp)
            loc["storage_dS"] = dS
            ds[k] = N.basin_storage_change(res, g, d, loc)[0]
        chk = (ds["A"] - d["storage_change_cfs"].fillna(0)).abs().max()
        print(f"{g}: {len(res)} trigger reservoirs; variant A vs production storage change max |diff| {chk:.3f} cfs")
        wb = {k: wb0 + s for k, s in ds.items()}
        ev = d["nat_method"].ne("none") & wb0.notna()
        rt = d["nat_method"].eq("routing") & wb0.notna()
        for k in V:
            rows.append(dict(gage=g, name=d["name"].iloc[0], series=f"water balance {k}", days="estimated",
                             **metrics(wb[k], ev)))
        hyb = {}
        if rt.any() and "G_routed_inflow_cfs" in d.columns:
            G = d["G_routed_inflow_cfs"]
            for k in V:
                hp = N.hybrid_local_filter((wb[k] - G).where(rt))
                hyb[k] = (G + hp["out"]).where(rt)
                rows.append(dict(gage=g, name=d["name"].iloc[0], series=f"hybrid {k} (leftover filtered)",
                                 days="routed", **metrics(hyb[k], rt)))
                rows.append(dict(gage=g, name=d["name"].iloc[0], series=f"hybrid {k}, leftover unfiltered (= WB)",
                                 days="routed", **metrics(wb[k], rt)))
        store[g] = (d, ds, wb, hyb, rt, res, w0, w1)
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "ds_resolution_filter_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(m.round(1).to_string(index=False))
    print(qtab[qtab.reservoir.isin(sum([s[5] for s in store.values()], []))].round(2).to_string(index=False))
    plot(store, qtab)


def plot(store, qtab):
    with PdfPages(OUT / "ds_resolution_filter.pdf") as pdf:
        for n, (g, (d, ds, wb, hyb, rt, res, w0, w1)) in enumerate(store.items()):
            sl = slice(w0, w1)
            x = d.loc[sl].index
            fig, axs = plt.subplots(3 if hyb else 2, 1, figsize=(13, 10 if hyb else 7.5), sharex=True)
            ax = axs[0]
            for k in ["A", "B", "C"]:
                ax.plot(x, ds[k].loc[sl], color=COL[k], lw=1.3 if k != "A" else 1.0, label=LAB[k])
            ax.axhline(0, color="0.4", lw=0.6)
            qs = qtab.set_index("reservoir").reindex(res)["resolution_cfs"].dropna()
            qtxt = ", ".join(f"{r} {v:,.1f}" for r, v in qs.sort_values(ascending=False).head(4).items())
            ax.set_title(f"(a) Storage change routed to the gage, + = filling (resolution, cfs: {qtxt})",
                         loc="left", fontsize=9.5)
            ax.legend(fontsize=8, loc="upper right")
            ax = axs[1]
            ax.plot(x, d["Q_unfilled_cfs"].loc[sl], color=COL["obs"], lw=1.0, label="observed")
            for k in ["A", "B", "C"]:
                ax.plot(x, wb[k].loc[sl], color=COL[k], lw=1.3 if k != "A" else 1.0, label=f"water balance, {LAB[k]}")
            ax.axhline(0, color="0.4", lw=0.6)
            ax.set_title("(b) Natural flow, water balance (on routed days = hybrid without leftover filter)",
                         loc="left", fontsize=9.5)
            ax.legend(fontsize=8, loc="upper right")
            if hyb:
                ax = axs[2]
                for k in ["A", "C"]:
                    ax.plot(x, hyb[k].loc[sl], color=COL[k], lw=1.4, label=f"hybrid (leftover filtered), {LAB[k]}")
                ax.plot(x, wb["C"].loc[sl].where(rt.loc[sl]), color=COL["hyb"], lw=1.0,
                        label="hybrid, leftover unfiltered, C")
                ax.axhline(0, color="0.4", lw=0.6)
                ax.set_title("(c) Routed days: is the hybrid's leftover filter still needed with filtered dS?",
                             loc="left", fontsize=9.5)
                ax.legend(fontsize=8, loc="upper right")
            for ax in axs:
                ax.set_ylabel("cfs")
                ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
                ax.grid(alpha=0.3)
                ax.spines[["top", "right"]].set_visible(False)
            axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
            fig.suptitle(f"{d['name'].iloc[0]} ({g}): resolution-based dS filter, {w0} to {w1}", x=0.01,
                         ha="left", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            fig.savefig(OUT / f"ds_resolution_filter_{n + 1}_{g}.png", dpi=85)
            plt.close(fig)
    print("wrote", OUT / "ds_resolution_filter.pdf")


if __name__ == "__main__":
    main()

"""
Diagnostic: a frac_in that varies through time (daily, or over a moving window) from the reach mass
balance with reservoir storage change, instead of one value per water year. No pipeline change.

Same terms as storage_frac_in_diagnostic.py, as daily series (cfs):
    A  = sum of inflow gages' Q_NAT2            I = sum of inflow gages' Q_NAT
    O  = outlet Q_NAT                           dS = daily storage change of the reach reservoirs
    frac_w(t) = sum_w(A) / sum_w(A + O + dS - I)     sums over a centered window of w days
Q_NAT2 variants = routed inflow sum / frac (routed sum = stored Q_NAT2 x current frac_in):
    current (one frac_in), water-year frac_in, and windows of 1 (daily), 31, 91 and 365 days.
Scored against USBR natural flow (monthly, WY1981-2020) on monthly means.

    python scripts/v3/storage_frac_in_daily.py              # San Juan near Archuleta
    python scripts/v3/storage_frac_in_daily.py --gage 09211200

Reads pipeline/data/naturalized_full/, frac_in.csv, pipeline/data/usbr_storage/ (from
storage_frac_in_diagnostic.py), plots/storage_frac_in_diagnostic.csv
Writes plots/storage_frac_in_daily_<gage>.png/.pdf

NOTE: the plots/ outputs were made from pipeline outputs before frac_in got its storage term
(2026-12-03). naturalize.py now includes it, so rerunning reads storage-adjusted Q_NAT2 and
frac_in.csv; compare with frac_in.csv's frac_in_no_storage for the old values.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from usbr_flows import add_usbr

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "shiny-app" / "ucol_natural" / "pipeline" / "data"
OUT = REPO / "plots"
AF_PER_CFS_DAY = 1.98347
RESERVOIRS = {"09355500": {"Navajo": 920, "Vallecito": 933}, "09211200": {"Fontenelle": 916},
              "09147025": {"Ridgway": 948}, "09057500": {"Green Mountain": 2000}}
WINDOWS = [1, 31, 91, 365]
COLORS = {"current": "#555555", "water year": "#E69F00", 1: "#bbbbbb", 31: "#CC79A7",
          91: "#009E73", 365: "#0072B2"}


def read_nat(gage):
    d = pd.read_parquet(DATA / "naturalized_full" / f"{gage}.parquet",
                        columns=["date", "Q_NAT_cfs", "Q_NAT2_cfs"])
    return add_usbr(d.set_index(pd.to_datetime(d["date"])).drop(columns="date").asfreq("D"), gage)


def storage(site):
    s = pd.read_csv(DATA / "usbr_storage" / f"storage_{site}.csv", parse_dates=["datetime"])
    s = s.set_index("datetime").iloc[:, 0]
    return s[~s.index.duplicated()].asfreq("D").interpolate(limit=10)


def label(k):
    return {"current": "Current (one frac_in)", "water year": "Water-year frac_in",
            1: "Daily frac_in"}.get(k, f"{k}-day window")


def kge(sim, obs):
    r = np.corrcoef(sim, obs)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gage", default="09355500")
    p.add_argument("--years", type=int, nargs=2, default=[2017, 2020], help="first, last WY of panel c")
    args = p.parse_args()
    gage = args.gage

    frac = pd.read_csv(DATA / "frac_in.csv", dtype={"gage": str})
    frac = frac[frac.gage == gage].set_index("water_year")
    sets = frac.inflow_gages.unique()
    assert len(sets) == 1, "this diagnostic assumes one inflow set"
    inflows = sets[0].split(";")
    f0 = frac.frac_in.iloc[0]

    out = read_nat(gage)
    infl = {g: read_nat(g) for g in inflows}
    df = pd.DataFrame({
        "A": sum(infl[g]["Q_NAT2_cfs"] for g in inflows),
        "I": sum(infl[g]["Q_NAT_cfs"] for g in inflows),
        "O": out["Q_NAT_cfs"],
        "dS": sum(storage(s).diff() for s in RESERVOIRS[gage].values()).reindex(out.index) / AF_PER_CFS_DAY,
        "R": out["Q_NAT2_cfs"] * f0,     # routed inflow sum
        "usbr": out["Q_NATUSBR_cfs"],
    })
    df = df.loc["1981-10-01":"2026-09-30"]
    df["den"] = df.A + df.O + df.dS - df.I   # natural outflow by mass balance
    ok = df[["A", "den"]].notna().all(axis=1)

    q, fr = {"current": df.R / f0}, {"current": pd.Series(f0, df.index)}
    wyf = pd.read_csv(OUT / "storage_frac_in_diagnostic.csv", dtype={"gage": str})
    wyf = wyf[wyf.gage == gage].set_index("water_year")["frac_y"]
    wy = df.index.year + (df.index.month >= 10)
    fr["water year"] = pd.Series(wyf.reindex(wy).values, df.index)
    q["water year"] = df.R / fr["water year"]
    for w in WINDOWS:
        num = df.A.where(ok).rolling(w, center=True, min_periods=int(0.9 * w)).sum()
        den = df.den.where(ok).rolling(w, center=True, min_periods=int(0.9 * w)).sum()
        fr[w] = num / den
        q[w] = df.R / fr[w]

    # daily frac_in problems
    d1 = fr[1].dropna()
    print(f"{gage} inflows {inflows}, current frac_in {f0:.3f}")
    print(f"daily frac_in: {len(d1)} days, {(d1 < 0).mean():.1%} negative, {(d1 > 2).mean():.1%} > 2, "
          f"1-99th pct {d1.quantile(.01):.2f} to {d1.quantile(.99):.2f}")

    # monthly skill vs USBR natural flow (months where every variant exists)
    m = pd.DataFrame({k: v for k, v in q.items()} | {"usbr": df.usbr}).loc[:"2020-09-30"]
    m = m.resample("MS").mean().dropna()
    yrs = m.groupby(m.index.year + (m.index.month >= 10)).mean()
    print(f"\nvs USBR natural flow, {len(m)} months / {len(yrs)} water years")
    print(f"{'variant':24s} {'KGE mon':>8s} {'NSE mon':>8s} {'PBIAS':>7s} {'KGE yr':>7s} "
          f"{'sd(frac)':>8s} {'max |dQ| day-to-day %':>22s}")
    rows = []
    for k in q:
        s, o = m[k], m["usbr"]
        nse = 1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()
        jump = (fr[k].shift(-1) / fr[k] - 1).abs().max() * 100  # biggest one-day step in frac
        rows.append((label(k), kge(s, o), nse, (s.sum() / o.sum() - 1) * 100, kge(yrs[k], yrs["usbr"]),
                     fr[k].std(), jump))
        print(f"{rows[-1][0]:24s} {rows[-1][1]:8.2f} {rows[-1][2]:8.2f} {rows[-1][3]:6.1f}% "
              f"{rows[-1][4]:7.2f} {rows[-1][5]:8.3f} {rows[-1][6]:21.1f}%")

    plot(gage, df, fr, q, args.years)


def plot(gage, df, fr, q, years):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1, 1.2]})
    ax = axes[0]
    ax.plot(fr[1].index, fr[1], color=COLORS[1], lw=0.4, label=label(1))
    for k in ["water year", 365, 91, 31, "current"]:
        ax.plot(fr[k].index, fr[k], color=COLORS[k], lw=1.6 if k in (365, "current") else 1.1,
                ls="--" if k == "current" else "-", label=label(k), drawstyle="steps-post" if k == "water year" else "default")
    ax.set_ylim(0.4, 1.6)
    ax.set_ylabel("frac_in")
    ax.legend(ncol=6, fontsize=8, loc="upper left", frameon=True, framealpha=0.9)

    ax = axes[1]
    s = sum(storage(sid) for sid in RESERVOIRS[gage].values()).loc[df.index.min():df.index.max()]
    ax.plot(s.index, s / 1000, color="#0072B2", lw=1)
    ax.set_ylabel("Reservoir storage (kaf)\n" + " + ".join(RESERVOIRS[gage]))

    ax = axes[2]
    t0, t1 = pd.Timestamp(years[0] - 1, 10, 1), pd.Timestamp(years[1], 9, 30)
    usbr = df.usbr.loc[t0:t1].dropna()
    if len(usbr):
        ax.plot(usbr.index, usbr, color="black", lw=1.2, drawstyle="steps-post", label="USBR natural flow (monthly)")
    for k in ["current", "water year", 31, 91, 365]:
        v = q[k].loc[t0:t1]
        ax.plot(v.index, v, color=COLORS[k], lw=1.1, ls="--" if k == "current" else "-", label=label(k))
    for y in range(years[0], years[1] + 1):
        ax.axvline(pd.Timestamp(y - 1, 10, 1), color="#999999", lw=0.6, ls=":")
    ax.set_xlim(t0, t1)
    ax.set_ylabel("Natural flow, Q_NAT2 (cfs)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(ncol=3, fontsize=8, loc="upper left", frameon=True, framealpha=0.9)
    for a, letter in zip(axes, "abc"):
        a.grid(color="#e8e8e8", lw=0.7)
        a.set_axisbelow(True)
        a.text(0.0, 1.02, letter, transform=a.transAxes, fontsize=13, fontweight="bold", va="bottom")
    for a in axes[:2]:
        a.set_xlim(df.index.min(), df.index.max())
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"storage_frac_in_daily_{gage}.{ext}", dpi=200)
    print(f"wrote {OUT / f'storage_frac_in_daily_{gage}.png'}")


if __name__ == "__main__":
    main()

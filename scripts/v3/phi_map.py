"""
Map of phi (frac_in in the code) on the UCRB river network.

Every below-reservoir gage has one phi per inflow-gage set (pipeline/data/frac_in.csv; one row per
water year, so the number of rows = years the set is used). phi scales the routed inflows to the
outlet: phi < 1 = ungaged inflow between the inflow gages and the outlet, phi > 1 = losses (riparian
ET, channel losses, unaccounted CU).

A flowline belongs to a gage's reach for one inflow set when it is inside the gage's basin and outside
every inflow gage's basin of that set (the area phi covers). Its colour is the year-weighted mean phi
of the sets whose reach contains it. A flowline in several gages' reaches takes the smallest basin's.
Sets with phi <= 0.5 give no Q_NAT2 (naturalize.py), so they're left out of the mean; reaches with only
such sets are drawn separately.

Network: NHD HR stream_perennial + named artificial_path (+ connector), visibility filter >= 1,000,000,
without connected pieces shorter than MIN_COMPONENT_KM (isolated desert perennial fragments).

    python scripts/v3/phi_map.py

Reads  pipeline/data/frac_in.csv, pipeline/data/nhd/nhd_flowlines_ucrb.parquet,
       spatial_data/ (basins, gages, reservoirs, UCOL, states)
Writes plots/phi_map.png/.pdf, plots/phi_map_reaches.csv (phi per gage + its downstream gage)
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "shiny-app" / "ucol_natural"
SPATIAL = APP / "spatial_data"
DATA = APP / "pipeline" / "data"
OUT = REPO / "plots"
CRS = 5070
MIN_VIS = 1_000_000
CLASSES = ["stream_perennial", "artificial_path", "connector"]
PHI_MIN = 0.5  # naturalize.py: sets with frac_in <= 0.5 give no Q_NAT2
NORM = TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=1.15)
CMAP = plt.get_cmap("BrBG_r")  # green < 1, brown > 1
NOT_CONUS = {"AK", "HI", "PR"}
MIN_COMPONENT_KM = 30  # drop connected pieces of the filtered network shorter than this


def drop_fragments(lines):
    """Keep flowlines in connected pieces (shared endpoints, 1 m snap) of >= MIN_COMPONENT_KM."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    xy = lines.geometry.apply(lambda g: (g.coords[0], g.coords[-1]))
    ends = pd.DataFrame([(i, round(x), round(y)) for i, pair in enumerate(xy) for x, y in pair],
                        columns=["line", "x", "y"])
    ends["node"] = ends.groupby(["x", "y"]).ngroup()
    n = len(lines)
    # bipartite graph line <-> endpoint node
    m = coo_matrix((np.ones(len(ends)), (ends.line, n + ends.node)), shape=(n + ends.node.max() + 1,) * 2)
    _, lab = connected_components(m, directed=False)
    comp = pd.Series(lab[:n], index=lines.index)
    km = (lines.length / 1000).groupby(comp).transform("sum")
    return lines[km >= MIN_COMPONENT_KM]


def load_sets():
    f = pd.read_csv(DATA / "frac_in.csv", dtype={"gage": str})
    s = (f.groupby(["gage", "inflow_gages"], sort=False)
         .agg(name=("name", "first"), years=("water_year", "size"), phi=("frac_in", "first"))
         .reset_index())
    s["inflows"] = s.inflow_gages.str.split(";")
    return s


def assign(lines, basins, sets):
    """phi per flowline (year-weighted over the sets whose reach contains it, smallest basin wins)."""
    pts = gpd.GeoDataFrame(geometry=lines.geometry.representative_point(), crs=CRS)
    needed = set(sets.gage) | {g for i in sets.inflows for g in i}
    hit = gpd.sjoin(pts, basins.loc[sorted(needed), ["geometry"]].rename_axis("gage").reset_index(),
                    predicate="within")
    inside = hit.groupby(level=0).gage.agg(set)        # flowline -> gaged basins containing it
    area = basins.area_km2
    gage_order = sorted(sets.gage.unique(), key=lambda g: area[g])

    out = pd.DataFrame(index=lines.index, columns=["gage", "phi", "only_low"], dtype=object)
    todo = inside.copy()
    for g in gage_order:
        cand = todo[todo.map(lambda s: g in s)]
        if cand.empty:
            continue
        gs = sets[sets.gage == g]
        num = pd.Series(0.0, cand.index)
        den = pd.Series(0.0, cand.index)
        anyset = pd.Series(False, cand.index)
        for _, r in gs.iterrows():
            inreach = cand.map(lambda s: not (s & set(r.inflows)))
            anyset |= inreach
            if r.phi > PHI_MIN:
                num[inreach] += r.phi * r.years
                den[inreach] += r.years
        idx = anyset[anyset].index
        out.loc[idx, "gage"] = g
        out.loc[idx, "phi"] = (num / den.replace(0, np.nan))[idx]
        out.loc[idx, "only_low"] = (den[idx] == 0)
        todo = todo.drop(idx)
    out["phi"] = out.phi.astype(float)
    return out


def gage_summary(sets, basins, gages):
    """Year-weighted phi per gage, its next below-reservoir gage downstream, and whether phi crosses 1."""
    ok = sets[sets.phi > PHI_MIN]
    w = ok.groupby("gage").apply(lambda d: np.average(d.phi, weights=d.years), include_groups=False)
    rng = sets.groupby("gage").phi.agg(["min", "max", "size"])
    gs = pd.DataFrame({"name": sets.groupby("gage").name.first(), "phi_weighted": w,
                       "phi_min": rng["min"], "phi_max": rng["max"], "n_sets": rng["size"],
                       "years": sets.groupby("gage").years.sum()})
    gs["sets_straddle_1"] = (gs.phi_min < 1) & (gs.phi_max > 1)
    gpt = gages.set_index("gage").geometry
    down = {}
    for g in gs.index:
        cont = [h for h in gs.index if h != g and basins.loc[h].geometry.contains(gpt[g])
                and basins.area_km2[h] > basins.area_km2[g]]
        down[g] = min(cont, key=lambda h: basins.area_km2[h]) if cont else None
    gs["downstream_gage"] = pd.Series(down)
    gs["downstream_phi"] = gs.downstream_gage.map(gs.phi_weighted)
    gs["flips"] = np.sign(gs.phi_weighted - 1) * np.sign(gs.downstream_phi - 1) < 0
    gs["area_km2"] = basins.area_km2.reindex(gs.index)
    return gs.sort_values("area_km2")


def main():
    sets = load_sets()
    basins = gpd.read_parquet(SPATIAL / "all_UCOL_basins.parquet").to_crs(CRS)
    gages = gpd.read_parquet(SPATIAL / "all_UCOL_gages.parquet").to_crs(CRS)
    gages = gages.rename_axis("gage").reset_index()  # gage id is the index
    ucol = gpd.read_parquet(SPATIAL / "UCOL.parquet").to_crs(CRS)
    res = gpd.read_parquet(SPATIAL / "all_UCOL_reservoirs.parquet").to_crs(CRS)
    res = res[res.areasqkm > 3]
    states = gpd.read_parquet(SPATIAL / "us_states_20m.parquet")
    states = states[~states.STUSPS.isin(NOT_CONUS)].to_crs(CRS)

    lines = gpd.read_parquet(DATA / "nhd" / "nhd_flowlines_ucrb.parquet",
                             columns=["flow_class", "gnis_name", "visibilityfilter", "geometry"],
                             filters=[("visibilityfilter", ">=", MIN_VIS)])
    # unnamed artificial paths are mostly ponds / wide spots off the river network
    lines = lines[lines.flow_class.isin(CLASSES)
                  & ~((lines.flow_class == "artificial_path") & lines.gnis_name.isna())].to_crs(CRS).reset_index(drop=True)
    lines = lines.clip(ucol).explode(index_parts=False).reset_index(drop=True)
    n0 = len(lines)
    lines = drop_fragments(lines)
    print(f"{len(lines)} flowlines ({n0 - len(lines)} in fragments < {MIN_COMPONENT_KM} km dropped)")

    a = assign(lines, basins, sets)
    lines = lines.join(a)
    gs = gage_summary(sets, basins, gages)
    gs.to_csv(OUT / "phi_map_reaches.csv")

    # ---- report
    pd.set_option("display.width", 200)
    km = lines.length / 1000
    col = lines.phi.notna()
    print(f"coloured network: {km[col].sum():.0f} of {km.sum():.0f} km; "
          f"phi < 1 on {km[col & (lines.phi < 1)].sum():.0f} km, > 1 on {km[col & (lines.phi > 1)].sum():.0f} km")
    print(f"reaches with only phi <= {PHI_MIN} sets: {sorted(lines.loc[lines.only_low == True, 'gage'].unique())}")
    print(gs[["name", "phi_weighted", "phi_min", "phi_max", "n_sets", "downstream_gage",
              "downstream_phi", "flips", "sets_straddle_1"]].round(3).to_string())
    pairs = gs.dropna(subset=["downstream_phi", "phi_weighted"])
    print(f"\n{len(gs)} gages; {(gs.phi_weighted > 1).sum()} with weighted phi > 1. "
          f"{int(pairs.flips.sum())} of {len(pairs)} gage -> next-downstream pairs cross 1; "
          f"{int(gs.sets_straddle_1.sum())} gages have sets on both sides of 1")

    # ---- map
    fig, ax = plt.subplots(figsize=(9, 10.5), layout="constrained")
    lw = np.select([lines.visibilityfilter >= 5_000_000, lines.visibilityfilter >= 2_000_000,
                    lines.visibilityfilter >= 1_000_000], [1.5, 1.0, 0.7], 0.45)
    lines.assign(lw=lw)[~col].plot(ax=ax, color="#c8c8c8", linewidth=lw[~col.values], zorder=2)
    low = lines.only_low == True
    if low.any():
        lines[low].plot(ax=ax, color="#7f7f7f", linewidth=lw[low.values] + 0.4, linestyle=(0, (2, 1)), zorder=3)
    c = col.values
    lines[c].plot(ax=ax, color="#4d4d4d", linewidth=lw[c] + 0.9, zorder=3.5)  # casing: phi ~ 1 is near white
    lines[c].plot(ax=ax, color=CMAP(NORM(lines.phi[c].clip(NORM.vmin, NORM.vmax))),
                  linewidth=lw[c] + 0.2, zorder=4)
    res.plot(ax=ax, facecolor="#cfe8f3", edgecolor="#6aaed6", linewidth=0.4, zorder=5)
    ucol.boundary.plot(ax=ax, color="black", linewidth=1.4, zorder=6)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    gpd.GeoSeries([states.boundary.union_all()], crs=CRS).plot(ax=ax, color="#4d4d4d", lw=0.8, ls="--", zorder=1)
    br = gages[gages.gage.isin(gs.index)]
    br.plot(ax=ax, marker="^", color="black", edgecolor="white", linewidth=0.5, markersize=26, zorder=7)
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.set_xticks([])
    ax.set_yticks([])

    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", shrink=0.6, pad=0.01, extend="both", aspect=35)
    cb.set_ticks([0.6, 0.7, 0.8, 0.9, 1.0, 1.05, 1.1, 1.15])
    cb.set_label(r"$\phi$  (< 1: ungaged inflow;  > 1: losses)", fontsize=11)
    handles = [Line2D([], [], color="black", marker="^", ls="", label="Below-reservoir gage"),
               Line2D([], [], color="#c8c8c8", lw=1.2, label=r"No $\phi$ (standard method or above inflow gages)"),
               mpatches.Patch(facecolor="#cfe8f3", edgecolor="#6aaed6", label="Reservoir > 3 km$^2$")]
    if low.any():
        handles.insert(2, Line2D([], [], color="#7f7f7f", lw=1.2, ls=(0, (2, 1)),
                                 label=rf"$\phi \leq {PHI_MIN}$ (not naturalized)"))
    ax.legend(handles=handles, loc="lower left", fontsize=8.5, framealpha=0.9)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"phi_map.{ext}", dpi=250)
    print(f"wrote {OUT / 'phi_map.png'}")


if __name__ == "__main__":
    main()

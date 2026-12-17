"""
Gage-to-gage distance along NHD HR flowlines (replaces the DEM-derived dist_matrix.csv).

One-off static input for the Muskingum routing in naturalize.py. Run locally:

    python pipeline/nhd_dist_matrix.py               # writes pipeline/data/nhd/dist_matrix_nhd.csv
    python pipeline/nhd_dist_matrix.py --install     # also overwrites spatial_data/dist_matrix.csv

Why
  The old matrix (scripts/v2/flow_routing.py) took shortest paths over a stream raster
  extracted from the filled 50 m DEM (dem_ucol_big50). Filling turns a dammed reservoir into a
  pit that spills over its lowest rim, which need not be the dam: on that DEM McPhee spills
  into McElmo Creek, so Dolores at Dolores -> Slick Rock was 966 km (via the San Juan, Lake
  Powell and back up the Colorado) instead of ~110 km.

Network
  NHD HR flowlines from download_nhd.py (pipeline/data/nhd/nhd_flowlines_ucrb.parquet,
  EPSG:5070). Natural channels only: stream_* (perennial, intermittent, ephemeral,
  unspecified), artificial_path (wide-river and waterbody centerlines, which carry the flow
  through reservoirs) and connector. Canals, ditches and aqueducts are excluded so that
  diversions can't make shortcuts across divides. NHD carries the river through some dams and
  diversion structures as a short pipeline (Dillon, Wolford Mountain, Meeks Cabin, the Fraser
  collection system...), and codes some channelized stream reaches as canal/ditch (Muddy
  Creek near Emery, UT). Pipelines and 'other' flowlines, and canals/ditches named like a
  natural stream (Muddy Creek, not Highline Canal), up to BRIDGE_MAX_M are candidate bridges;
  longer ones are transbasin tunnels and conduits (Azotea, Blanco, Vat...). A bridge is kept
  only if it joins two pieces of the network that are not already connected (union-find,
  shortest bridges first), so it closes a gap and can never add a second route: short Dolores
  Project pipelines would otherwise link McPhee to the San Juan side, the same false connection
  the DEM made. The run checks that no gage pair is shorter with bridges than without.
  Flowlines become graph edges between their end points (coordinates rounded to
  NODE_DECIMALS); NHD HR flowlines meet at shared vertices, so this rebuilds the network
  topology.

Direction
  NHD flowlines are digitized downstream, so natural edges are one-way and a path may only
  run downstream; bridges are two-way. An undirected network let Chinle Creek at Chinle reach
  the San Juan by going up Lukachukai Creek and over a stock-pond link into Red Wash (390 km to
  Mexican Water, 90 km away in a straight line). The matrix is symmetric: [a, b] = [b, a] =
  flow-path distance from whichever gage is upstream. Pairs where neither is downstream of the
  other (different tributaries) are NaN; naturalize.py only routes inflow -> outlet pairs.

Straight-line reaches (STRAIGHT_LINE_REACHES)
  Where the NHD flow path is broken, the reach upstream gage -> next gage downstream is set to
  the straight-line distance, and gages further down get that plus the network distance from
  the downstream gage. Chinle Creek at Chinle (09379025) has no downstream NHD path to Chinle
  Creek near Mexican Water (09379200), so it uses the 89.7 km straight line.

Gage snapping
  Each gage is put on a flowline within SNAP_MAX_M. A flowline whose GNIS name matches the
  river named in the gage name (abbreviations expanded: Colo -> Colorado, Crk -> Creek, ...)
  is preferred over a nearer unnamed or differently named one, which keeps gages near a
  confluence on the right channel. Otherwise the nearest perennial/artificial path, then any
  natural flowline. The gage becomes a node inside its flowline, splitting it at the projected
  position. Snap distance, chosen flowline and match type go to dist_matrix_nhd_snap.csv:
  check rows with match != 'name'.

Output
  pipeline/data/nhd/dist_matrix_nhd.csv     km, same layout as spatial_data/dist_matrix.csv
                                            (first column 'gage'); NaN = not on one flow path
  pipeline/data/nhd/dist_matrix_nhd_snap.csv  per-gage snap report

Reservoirs (--reservoirs, 2026-12-17)
  Flow-path km from each storage_reservoirs.csv point to every gage downstream of it, for the
  Muskingum routing of storage change in naturalize.py. The point is snapped to the nearest
  artificial path (the centerline through the reservoir) within RES_SNAP_PATH_M, else the
  nearest perennial stream / artificial path within RES_SNAP_MAX_M, else any natural flowline.
  Directed: only gages downstream of the reservoir get a distance.
  -> spatial_data/reservoir_gage_dist.csv (rows reservoirs, columns gages, km; NaN = not downstream)
     pipeline/data/nhd/reservoir_snap.csv (snap report)
"""
import argparse
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

FLOWLINES_PATH = C.NHD_DIR / "nhd_flowlines_ucrb.parquet"
OUT_PATH = C.NHD_DIR / "dist_matrix_nhd.csv"
SNAP_PATH = C.NHD_DIR / "dist_matrix_nhd_snap.csv"

NATURAL_CLASSES = ['stream_perennial', 'stream_intermittent', 'stream_ephemeral',
                   'stream_unspecified', 'artificial_path', 'connector']
BRIDGE_CLASSES = ['pipeline', 'other']   # short ones only (dam outlets, structures)
CANAL_CLASSES = ['canal_ditch', 'canal_aqueduct']   # bridge only when named like a stream
STREAM_NAME = r'\b(?:creek|river|fork|wash|gulch|run|branch)$'
BRIDGE_MAX_M = 2000.0
MAIN_CLASSES = ['stream_perennial', 'artificial_path']   # preferred when no name match
NODE_DECIMALS = 1        # round end points to 0.1 m to join flowlines
SNAP_MAX_M = 500.0       # search radius for gage snapping
# broken NHD flow paths: (upstream gage, next gage downstream) measured as a straight line
RES_SNAP_PATH_M = 1000.0  # reservoir point -> artificial path through the reservoir
RES_SNAP_MAX_M = 20000.0  # WY lake stations are up to ~15 km from an NHD waterbody
RES_SNAP_PATH = C.NHD_DIR / "reservoir_snap.csv"
STRAIGHT_LINE_REACHES = [('09379025', '09379200')]   # Chinle Creek at Chinle -> nr Mexican Water

# gage-name abbreviations -> GNIS words
ABBREV = {'colo': 'colorado', 'crk': 'creek', 'ck': 'creek', 'cr': 'creek', 'riv': 'river',
          'r': 'river', 'fk': 'fork', 'frk': 'fork', 'n': 'north', 's': 'south',
          'e': 'east', 'w': 'west', 'mf': 'middle fork', 'nf': 'north fork',
          'sf': 'south fork', 'ef': 'east fork', 'wf': 'west fork', 'st': 'saint',
          'trib': 'tributary', 'wash': 'wash', 'gl': 'gulch', 'gul': 'gulch'}
# words that end the stream part of a gage name ("Dolores River Near Bedrock, CO")
LOCATION_WORDS = {'near', 'nr', 'at', 'blw', 'below', 'bl', 'bel', 'abv', 'above', 'ab',
                  'abov', 'in', 'from', 'outlet', 'inlet', 'blo', 'nea', 'ner', 'abo', 'aboe'}


def stream_name(gage_name):
    """Stream part of a USGS gage name, lower case, abbreviations expanded."""
    words = re.sub(r'[^a-z0-9 ]', ' ', str(gage_name).split(',')[0].lower()).split()
    out = []
    for w in words:
        if w in LOCATION_WORDS and out:
            break
        out.append(ABBREV.get(w, w))
    return ' '.join(out)


def name_matches(gnis, sname):
    if not isinstance(gnis, str) or not gnis or not sname:
        return False
    g = gnis.lower()
    return g == sname or sname.startswith(g) or g.startswith(sname)


def load_flowlines():
    fl = gpd.read_parquet(FLOWLINES_PATH, columns=['permanent_identifier', 'gnis_name',
                                                   'flow_class', 'geometry'])
    named_channel = (fl['flow_class'].isin(CANAL_CLASSES)
                     & fl['gnis_name'].str.lower().str.contains(STREAM_NAME, na=False))
    bridge = ((fl['flow_class'].isin(BRIDGE_CLASSES) | named_channel)
              & (fl.geometry.length <= BRIDGE_MAX_M))
    fl = fl[fl['flow_class'].isin(NATURAL_CLASSES) | bridge]
    fl = fl.explode(index_parts=False, ignore_index=True)        # MultiLineString -> parts
    fl = fl[~fl.geometry.is_empty & (fl.geometry.length > 0)].reset_index(drop=True)
    fl['bridge'] = ~fl['flow_class'].isin(NATURAL_CLASSES)
    return fl


def build_nodes(fl):
    """Node id for each flowline's start and end point."""
    start = shapely.get_coordinates(shapely.get_point(fl.geometry.values, 0))
    end = shapely.get_coordinates(shapely.get_point(fl.geometry.values, -1))
    pts = np.round(np.vstack([start, end]), NODE_DECIMALS)
    _, node = np.unique(pts, axis=0, return_inverse=True)
    node = node.ravel()
    n = len(fl)
    return node[:n], node[n:], node.max() + 1


def select_bridges(fl, start, end, n_nodes):
    """Keep the bridges that join otherwise unconnected pieces (shortest first)."""
    nat = ~fl['bridge'].values
    g = coo_matrix((np.ones(nat.sum()), (start[nat], end[nat])), shape=(n_nodes, n_nodes))
    _, label = connected_components(g, directed=False)
    parent = {}

    def root(a):
        while parent.get(a, a) != a:
            parent[a] = parent.get(parent[a], parent[a])
            a = parent[a]
        return a

    keep = nat.copy()
    for i in np.argsort(fl.geometry.length.values):
        if nat[i]:
            continue
        a, b = root(label[start[i]]), root(label[end[i]])
        if a != b:
            parent[a] = b
            keep[i] = True
    return keep


def snap_gages(gages, fl):
    """Pick a flowline for each gage and the position along it (m from its start)."""
    tree = shapely.STRtree(fl.geometry.values)
    rows = []
    for gid, g in gages.iterrows():
        pt = g.geometry
        sname = stream_name(g.get('name', ''))
        cand = tree.query(pt, predicate='dwithin', distance=SNAP_MAX_M)
        if len(cand) == 0:
            rows.append(dict(gage=gid, name=g.get('name'), stream=sname, line=-1, pos_m=np.nan,
                             snap_m=np.nan, gnis_name=None, flow_class=None, match='none'))
            continue
        c = fl.iloc[cand].copy()
        c = c[~c['bridge']]
        c['d'] = c.geometry.distance(pt)
        named = c[[name_matches(x, sname) for x in c['gnis_name']]]
        main = c[c['flow_class'].isin(MAIN_CLASSES)]
        if len(named):
            best, match = named.sort_values('d').iloc[0], 'name'
        elif len(main):
            best, match = main.sort_values('d').iloc[0], 'main'
        else:
            best, match = c.sort_values('d').iloc[0], 'any'
        li = best.name
        rows.append(dict(gage=gid, name=g.get('name'), stream=sname, line=li,
                         pos_m=fl.geometry.iloc[li].project(pt), snap_m=best['d'],
                         gnis_name=best['gnis_name'], flow_class=best['flow_class'], match=match))
    return pd.DataFrame(rows)


def build_graph(fl, start, end, n_nodes, snap, bridges=True):
    """Edges for every flowline; lines holding gages are split at the gage positions."""
    length = fl.geometry.length.values
    has_gage = set(snap.loc[snap['line'] >= 0, 'line'])
    keep = np.array([i not in has_gage for i in range(len(fl))])
    if not bridges:
        keep &= ~fl['bridge'].values
    # natural flowlines are digitized downstream: one-way edges start -> end. Bridges (pipes,
    # channelized reaches) may be digitized either way, so they get both directions.
    br = keep & fl['bridge'].values
    src, dst, w = [start[keep], end[br]], [end[keep], start[br]], [length[keep], length[br]]

    gage_node = {}
    next_id = n_nodes
    for li, grp in snap[snap['line'] >= 0].groupby('line'):
        grp = grp.sort_values('pos_m')
        prev_node, prev_pos = start[li], 0.0
        for _, r in grp.iterrows():
            gage_node[r['gage']] = next_id
            src.append([prev_node]); dst.append([next_id]); w.append([r['pos_m'] - prev_pos])
            prev_node, prev_pos = next_id, r['pos_m']
            next_id += 1
        src.append([prev_node]); dst.append([end[li]]); w.append([length[li] - prev_pos])

    src, dst = np.concatenate(src), np.concatenate(dst)
    w = np.maximum(np.concatenate(w).astype(float), 1e-3)   # csgraph drops zero weights
    graph = coo_matrix((w, (src, dst)), shape=(next_id, next_id)).tocsr()
    return graph, gage_node


def gage_distances(graph, gage_node, ids):
    """Downstream flow-path km between gages, symmetric (NaN = neither is downstream of the other)."""
    idx = [gage_node.get(g, -1) for g in ids]
    ok = [i for i, n in enumerate(idx) if n >= 0]
    dist = np.full((len(ids), len(ids)), np.inf)
    d = dijkstra(graph, directed=True, indices=[idx[i] for i in ok])
    for k, i in enumerate(ok):
        dist[i, ok] = d[k, [idx[j] for j in ok]] / 1000.0
    dist = np.fmin(dist, dist.T)            # [upstream, downstream] and its mirror
    dist[~np.isfinite(dist)] = np.nan
    return pd.DataFrame(dist, index=pd.Index(ids, name='gage'), columns=ids)


def apply_straight_line_reaches(dm, gages):
    """Straight-line distance for broken reaches, extended to every gage below the reach."""
    for up, down in STRAIGHT_LINE_REACHES:
        line_km = gages.geometry[up].distance(gages.geometry[down]) / 1000.0
        below = dm.loc[down].copy()
        below[down] = 0.0
        # gages on the flow path below `down` (NaN for tributaries); keep any real NHD distance
        new = (line_km + below).where(below.notna())
        new = new.where(dm.loc[up].isna(), dm.loc[up])
        new[up] = 0.0
        dm.loc[up, :] = new
        dm.loc[:, up] = new
        print(f'straight-line reach {up} -> {down}: {line_km:.1f} km, '
              f'applied to {int(new.drop(up).notna().sum())} downstream gages')
    return dm


def snap_reservoirs(sites, fl):
    """Flowline and position for each reservoir point (ids 'res:<name>', same columns as snap_gages)."""
    tree = shapely.STRtree(fl.geometry.values)
    rows = []
    for _, r in sites.iterrows():
        pt = r.geometry
        cand = tree.query(pt, predicate='dwithin', distance=RES_SNAP_MAX_M)
        c = fl.iloc[cand].copy()
        c = c[~c['bridge']]
        c['d'] = c.geometry.distance(pt)
        art = c[(c['flow_class'] == 'artificial_path') & (c['d'] <= RES_SNAP_PATH_M)]
        main = c[c['flow_class'].isin(MAIN_CLASSES)]
        for sub, match in [(art, 'artificial_path'), (main, 'main'), (c, 'any')]:
            if len(sub):
                best = sub.sort_values('d').iloc[0]
                break
        else:
            rows.append(dict(gage=f"res:{r['name']}", name=r['name'], line=-1, pos_m=np.nan,
                             snap_m=np.nan, gnis_name=None, flow_class=None, match='none'))
            continue
        li = best.name
        rows.append(dict(gage=f"res:{r['name']}", name=r['name'], line=li,
                         pos_m=fl.geometry.iloc[li].project(pt), snap_m=best['d'],
                         gnis_name=best['gnis_name'], flow_class=best['flow_class'], match=match))
    return pd.DataFrame(rows)


def reservoir_distances(fl, start, end, n_nodes, gages):
    sites = pd.read_csv(C.STORAGE_SITES_PATH)
    sites = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat),
                             crs=4326).to_crs(5070)
    rs = snap_reservoirs(sites, fl)
    gsnap = snap_gages(gages, fl)
    # A snap onto a centerline piece that drains nowhere (off-channel reservoirs whose outlet is a
    # canal, isolated pieces at some dams): move to the nearest natural flowline from whose end the
    # gage of the smallest basin holding the reservoir is reachable.
    basins = gpd.read_parquet(C.BASINS_PATH).to_crs(5070)
    basins.index = [C.fix_gage_id(i) for i in basins.index]
    basins = basins[basins.index.isin(gages.index)]
    g0, gnode = build_graph(fl, start, end, n_nodes, gsnap)
    tree = shapely.STRtree(fl.geometry.values)
    for i, r in sites.iterrows():
        inside = basins[basins.contains(r.geometry)]
        if inside.empty:
            continue
        target = gnode.get(inside.geometry.area.idxmin(), -1)
        if target < 0:
            continue
        li = rs.at[i, 'line']
        if li >= 0 and target in set(breadth_first_order(g0, end[li], directed=True,
                                                          return_predecessors=False)):
            continue
        cand = tree.query(r.geometry, predicate='dwithin', distance=RES_SNAP_MAX_M)
        c = fl.iloc[cand]
        c = c[~c['bridge']]
        dist = c.geometry.distance(r.geometry).sort_values()
        for lj in dist.index[:300]:
            if target in set(breadth_first_order(g0, end[lj], directed=True,
                                                 return_predecessors=False)):
                rs.loc[i, ['line', 'pos_m', 'snap_m', 'gnis_name', 'flow_class', 'match']] = [
                    lj, fl.geometry.iloc[lj].project(r.geometry), dist[lj], fl.at[lj, 'gnis_name'],
                    fl.at[lj, 'flow_class'], 'connected']
                break
        else:
            print(f"  {r['name']}: no flowline within {RES_SNAP_MAX_M:.0f} m drains to "
                  f"{inside.geometry.area.idxmin()}")
    rs['line'] = rs['line'].astype(int)
    print('reservoir snap:', rs['match'].value_counts().to_dict(),
          f"| snap distance median {rs['snap_m'].median():.0f} m, max {rs['snap_m'].max():.0f} m")
    print(rs.loc[rs['match'] == 'connected', ['name', 'snap_m', 'gnis_name', 'flow_class']]
          .round(0).to_string())
    snap = pd.concat([gsnap, rs], ignore_index=True)
    graph, node = build_graph(fl, start, end, n_nodes, snap)
    ids = list(gages.index)
    res = [g for g in rs['gage'] if g in node]
    d = dijkstra(graph, directed=True, indices=[node[g] for g in res])
    cols = [node.get(g, -1) for g in ids]
    out = np.full((len(res), len(ids)), np.nan)
    for j, n in enumerate(cols):
        if n >= 0:
            out[:, j] = d[:, n] / 1000.0
    out[~np.isfinite(out)] = np.nan
    dm = pd.DataFrame(out, index=pd.Index([g[4:] for g in res], name='reservoir'), columns=ids)
    # reservoir inside a basin but no flow path to its gage: report
    miss = []
    for _, r in sites.iterrows():
        inside = basins.index[basins.contains(r.geometry)]
        for g in inside:
            if g in dm.columns and pd.isna(dm.loc[r['name'], g]):
                miss.append((r['name'], g))
    print(f'{len(miss)} reservoir-basin pairs without a flow path (naturalize.py uses the straight '
          f'line): {miss[:30]}')
    dm.to_csv(C.RES_GAGE_DIST_PATH)
    rs.drop(columns='line').to_csv(RES_SNAP_PATH, index=False)
    print(f'wrote {C.RES_GAGE_DIST_PATH} ({int(dm.notna().values.sum())} reservoir-gage pairs)\n'
          f'wrote {RES_SNAP_PATH}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--install', action='store_true',
                   help='also overwrite spatial_data/dist_matrix.csv')
    p.add_argument('--reservoirs', action='store_true',
                   help='only write the reservoir -> gage distances (spatial_data/reservoir_gage_dist.csv)')
    args = p.parse_args()
    t0 = time.time()

    gages = gpd.read_parquet(C.GAGES_PATH).to_crs(5070)
    gages.index = [C.fix_gage_id(i) for i in gages.index]
    print(f'{len(gages)} gages')

    fl = load_flowlines()
    print(f'{len(fl):,} natural flowline parts ({time.time() - t0:.0f} s)')
    start, end, n_nodes = build_nodes(fl)
    keep = select_bridges(fl, start, end, n_nodes)
    n_cand = int(fl['bridge'].sum())
    fl, start, end = fl[keep].reset_index(drop=True), start[keep], end[keep]
    print(f"{int(fl['bridge'].sum())} of {n_cand} pipeline/other/named-channel bridges <= {BRIDGE_MAX_M:.0f} m "
          f"close gaps; the rest would add second routes and are dropped")

    if args.reservoirs:
        reservoir_distances(fl, start, end, n_nodes, gages)
        return

    snap = snap_gages(gages, fl)
    print('snap match:', snap['match'].value_counts().to_dict(),
          f"| snap distance median {snap['snap_m'].median():.0f} m, max {snap['snap_m'].max():.0f} m")

    graph, gage_node = build_graph(fl, start, end, n_nodes, snap)
    n_comp, comp = connected_components(graph, directed=False)
    snap['component'] = snap['gage'].map(lambda g: comp[gage_node[g]] if g in gage_node else -1)
    main_comp = snap.loc[snap['component'] >= 0, 'component'].mode().iloc[0]
    off = snap[(snap['component'] != main_comp)]
    print(f'{n_comp:,} network components; {len(off)} gages not on the main network'
          + (f": {off['gage'].tolist()}" if len(off) else ''))

    ids = list(gages.index)
    dm = gage_distances(graph, gage_node, ids)
    dm_nb = gage_distances(build_graph(fl, start, end, n_nodes, snap, bridges=False)[0],
                           gage_node, ids)
    closed = int((dm.notna() & dm_nb.isna()).values.sum() // 2)
    shorter = (dm_nb - dm) > 0.01      # should be none: bridges only close gaps
    pairs = [(a, b, round(dm_nb.loc[a, b], 1), round(dm.loc[a, b], 1))
             for a, b in zip(*np.where(np.triu(shorter.values))) for a, b in [(ids[a], ids[b])]]
    print(f'bridges connect {closed} gage pairs that were otherwise unconnected; '
          f'{len(pairs)} connected pairs shortened by a bridge' + (f': {pairs[:20]}' if pairs else ''))
    dm = apply_straight_line_reaches(dm, gages)
    dm.to_csv(OUT_PATH)
    snap.drop(columns='line').to_csv(SNAP_PATH, index=False)
    print(f'wrote {OUT_PATH}\nwrote {SNAP_PATH} ({time.time() - t0:.0f} s)')
    if args.install:
        dm.to_csv(C.DIST_MATRIX_PATH)
        print(f'installed as {C.DIST_MATRIX_PATH}')


if __name__ == '__main__':
    main()

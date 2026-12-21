"""
Big map of the Upper Colorado River Basin (stream gages, diversions, reservoirs) with state borders
and an inset locator map of the conterminous US in the northeast corner.

Same map as the BIG MAP block of scripts/v2/example_basin.py (plots/bigmap.*), as a standalone
script with paths relative to the repo.

    python scripts/v3/bigmap2.py

Reads  shiny-app/ucol_natural/spatial_data/ (UCOL, gages, diversions, reservoirs,
       us_states_20m.parquet = Census cartographic boundary file cb_2023_us_state_20m)
Writes plots/bigmap2.pdf and plots/bigmap2.jpg
Basemap tiles (Esri terrain, USGS hydro) need internet.
"""
from pathlib import Path

import contextily as cx
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pyproj import Transformer

REPO = Path(__file__).resolve().parents[2]
SPATIAL = REPO / "shiny-app" / "ucol_natural" / "spatial_data"
OUT = REPO / "plots" / "bigmap2"

LFS, TFS = 10, 14
CRS = "EPSG:3857"
CU_COLORS = {'irrigation': '#003b02', 'municipal': '#7570b3', 'interbasin': '#e7298a', 'industrial': '#666666'}
CU_LABELS = {'irrigation': 'irrigation', 'municipal': 'municipal', 'industrial': 'industrial',
             'interbasin': 'transbasin', 'intrabasin': 'transbasin'}
NOT_CONUS = {'AK', 'HI', 'PR'}

ucol = gpd.read_parquet(SPATIAL / "UCOL.parquet").to_crs(CRS)
gages = gpd.read_parquet(SPATIAL / "all_UCOL_gages.parquet").to_crs(CRS)
dvrs = gpd.read_parquet(SPATIAL / "ucrb_diversion_master_table.parquet").to_crs(CRS)
# reservoirs: the trigger reservoirs (storage record, > 1,000 af) as yellow points, as in the app
_res = pd.read_csv(SPATIAL / "storage_reservoirs.csv")
res = gpd.GeoDataFrame(_res[['name']], geometry=gpd.points_from_xy(_res.lon, _res.lat), crs=4326).to_crs(CRS)
states = gpd.read_parquet(SPATIAL / "us_states_20m.parquet")
states = states[~states['STUSPS'].isin(NOT_CONUS)]

dvrs['siteUse'] = np.where(dvrs['siteUse'] == 'intrabasin', 'interbasin', dvrs['siteUse'])
dvrs = gpd.sjoin(dvrs, ucol[['geometry']], how='inner', predicate='within')

fig, ax = plt.subplots(1, 1, figsize=(12, 10), layout="constrained")

ucol.plot(ax=ax, facecolor='none', edgecolor='black', linewidth=2.0, zorder=3)
for site_use, color in CU_COLORS.items():
    subset = dvrs[dvrs['siteUse'] == site_use]
    if not subset.empty:
        subset.plot(ax=ax, color=color, marker='o', markersize=15, alpha=0.9, zorder=4,
                    label=f'{CU_LABELS[site_use].capitalize()} diversion')
gages.plot(ax=ax, color='blue', marker='^', markersize=45, edgecolor='darkblue', linewidth=0.5,
           zorder=5, label='Stream Gages')
res.plot(ax=ax, color='#ffd400', marker='o', markersize=40, linewidth=0, zorder=6, label='Reservoir')

# state borders (unioned so shared borders are drawn once and dashes line up), without letting
# them widen the map extent
xlim, ylim = ax.get_xlim(), ax.get_ylim()
gpd.GeoSeries([states.to_crs(CRS).boundary.union_all()], crs=CRS).plot(ax=ax, color='#4d4d4d', linewidth=1.0, linestyle='--', zorder=2)
ax.set_xlim(xlim)
ax.set_ylim(ylim)

cx.add_basemap(ax, source=cx.providers.Esri.WorldTerrain)
cx.add_basemap(ax, source="https://basemap.nationalmap.gov/arcgis/rest/services/"
                          "USGSHydroCached/MapServer/tile/{z}/{y}/{x}")

# north arrow
ax.annotate('N', xy=(0.04, 0.94), xytext=(0.04, 0.87),
            arrowprops=dict(facecolor='black', width=3, headwidth=9),
            ha='center', va='center', xycoords='axes fraction', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='circle,pad=0.2', facecolor='white', edgecolor='black', alpha=0.8))

# scale bar. Web Mercator metres are stretched by 1/cos(lat), so scale to the basin's mid latitude
x_min, x_max = ax.get_xlim()
y_min, y_max = ax.get_ylim()
mid_lat = np.radians(ucol.to_crs(5070).geometry.centroid.to_crs(4326).y.iloc[0])
sb_len = 100_000 / np.cos(mid_lat)
sb_x0 = x_min + (x_max - x_min) * 0.05
sb_y = y_min + (y_max - y_min) * 0.05
ax.plot([sb_x0, sb_x0 + sb_len], [sb_y, sb_y], color='black', linewidth=3, zorder=6)
ax.text(sb_x0 + sb_len / 2, sb_y + (y_max - y_min) * 0.012, '100 km', ha='center', va='bottom',
        fontsize=10, fontweight='bold',
        bbox=dict(boxstyle='square,pad=0.15', facecolor='white', edgecolor='none', alpha=0.7), zorder=6)

# latitude / longitude ticks on the map frame (map is Web Mercator, so meridians and parallels are
# straight lines and each tick only depends on its own coordinate)
to_merc = Transformer.from_crs(4326, CRS, always_xy=True)
lon_ticks = np.arange(-113, -103, 1)
lat_ticks = np.arange(34, 45, 1)
lon_x = to_merc.transform(lon_ticks, np.full(len(lon_ticks), 40.0))[0]
lat_y = to_merc.transform(np.full(len(lat_ticks), -108.0), lat_ticks)[1]
keep_x = (lon_x > x_min) & (lon_x < x_max)
keep_y = (lat_y > y_min) & (lat_y < y_max)
ax.set_xticks(lon_x[keep_x], [f"{abs(v)}°W" for v in lon_ticks[keep_x]])
ax.set_yticks(lat_y[keep_y], [f"{v}°N" for v in lat_ticks[keep_y]])
ax.tick_params(top=True, right=True, labeltop=True, labelright=True, labelsize=9, direction='out',
               length=4)
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)

legend_handles = [
    mpatches.Patch(facecolor='none', edgecolor='black', linewidth=2, label='Upper Colorado Watershed'),
    Line2D([], [], color='#4d4d4d', linewidth=1.0, linestyle='--', label='State border'),
]
for h, l in zip(*ax.get_legend_handles_labels()):
    if l not in [p.get_label() for p in legend_handles]:
        legend_handles.append(h)
ax.legend(handles=legend_handles, loc='upper right', frameon=True, facecolor='white', framealpha=0.9,
          fontsize=LFS)

# inset locator map (conterminous US, Albers) in the southeast corner, small enough to clear Navajo
# Reservoir (~107.6 W, 36.8 N)
inset = ax.inset_axes([0.71, 0.01, 0.28, 0.20])  # equal aspect fits it to the width; anchored SE
inset.set_anchor('SE')
states_alb = states.to_crs(5070)
states_alb.plot(ax=inset, facecolor='#f2f2f2', edgecolor='#808080', linewidth=0.4)
ucol.to_crs(5070).plot(ax=inset, facecolor='#d62728', edgecolor='black', linewidth=0.6, alpha=0.85)
inset.set_xlim(*states_alb.total_bounds[[0, 2]])
inset.set_ylim(*states_alb.total_bounds[[1, 3]])
inset.set_aspect('equal')
inset.set_xticks([])
inset.set_yticks([])
inset.set_facecolor('white')
for spine in inset.spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(0.8)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT.with_suffix('.pdf'))
fig.savefig(OUT.with_suffix('.jpg'), dpi=200)
print(f"wrote {OUT.with_suffix('.pdf')} and .jpg")

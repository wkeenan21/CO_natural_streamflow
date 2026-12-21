import geopandas as gpd
import html
import ipyleaflet as L
import os
import pandas as pd
import plotly.graph_objects as go
from shiny import reactive
from shiny.express import input, render, ui
from shinywidgets import render_widget
import ipywidgets as widgets
import numpy as np
import asyncio
import shinyswatch
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR / "pipeline"))
from naturalize import recompute_irrigation   # same formula the pipeline uses
SPATIAL_DIR = APP_DIR / "spatial_data"

# 1. Load data
ucol = gpd.read_parquet(SPATIAL_DIR / "UCOL.parquet").to_crs(epsg=4326)
gages = gpd.read_parquet(SPATIAL_DIR / "all_UCOL_gages.parquet").to_crs(epsg=4326)
basins = gpd.read_parquet(SPATIAL_DIR / "all_UCOL_basins.parquet").to_crs(epsg=4326)
dvrs = gpd.read_parquet(SPATIAL_DIR / "ucrb_diversion_master_table.parquet").to_crs(epsg=4326)
# trigger reservoirs (storage record, > 1,000 af): the only reservoirs drawn
_res = pd.read_csv(SPATIAL_DIR / "storage_reservoirs.csv")
# record source, last line of the diversion and reservoir popups
SOURCE_NAMES = {'USBR': 'USBR', 'CDSS': 'Colorado DWR', 'UTDWR': 'Utah Division of Water Rights',
                'WYSEO': 'Wyoming State Engineer', 'NMOSE': 'New Mexico Office of the State Engineer',
                'USGS': 'USGS'}

# popup text: 'official ID: official name' (pipeline/site_names.py), our own name, record source;
# no first line for the sites without an official ID
_names = pd.read_csv(SPATIAL_DIR / "site_names.csv", dtype=str, keep_default_na=False)


def popup_labels(kind, keys, own_names, sources):
    s = _names[_names['kind'] == kind].set_index('key')
    out = []
    for key, own, source in zip(keys.astype(str), own_names, sources):
        oid, name = s.loc[key, ['official_id', 'official_name']] if key in s.index else ('', '')
        first = html.escape(': '.join(x for x in (oid, name) if x)) + '<br>' if oid else ''
        out.append(first + html.escape(str(own)) + '<br>' + SOURCE_NAMES.get(str(source).upper(), str(source)))
    return out


dvrs['label'] = popup_labels('diversion', dvrs['shortID'], dvrs['siteName'], dvrs['dataSource'])
_res['label'] = popup_labels('reservoir', _res['name'], _res['name'], _res['source'])
res_points = gpd.GeoDataFrame(_res[['name', 'label']],
                              geometry=gpd.points_from_xy(_res.lon, _res.lat), crs=4326)

# make gage column
gages['gage'] = gages.index
gages.reset_index(inplace=True, drop=True)
basins['gage'] = basins.index
basins.reset_index(inplace=True, drop=True)

# Build search choices mapping: {gage_id: "gage_id - gage_name"}
gages = gages.sort_values(by='name', ascending=True)
gage_choices = {
    str(row['gage']): f"{row['gage']} - {row['name']}" 
    for _, row in gages.iterrows()
}

ts_dir = APP_DIR / 'timeseries'   # written by pipeline/naturalize.py

# per-basin parameters for the basin panel (also written by naturalize.py)
basin_info_path = ts_dir / 'basin_info.csv'
basin_info = (pd.read_csv(basin_info_path, dtype={'gage': str}).set_index('gage')
              if basin_info_path.exists() else pd.DataFrame())
gage_names = dict(zip(gages['gage'].astype(str), gages['name']))

# Global Color Mapping for Diversions / Consumptive Use
CU_COLORS = {
    'irrigation': '#7aab74', 'municipal': '#7570b3', 'interbasin': '#d95f02',
    'industrial': '#666666', 'hydropower': '#1b7837', 'intrabasin': '#e7298a', 'transbasin': '#e7298a',
    'evap': '#ffd400'   # yellow, as the reservoir points on the map
}

# Calculate bounds and center
minx, miny, maxx, maxy = ucol.total_bounds
center_lat = (miny + maxy) / 2
center_lon = (minx + maxx) / 2
bounds = [[miny, minx], [maxy, maxx]]

# Track the selected gage reactively and search status
selected_gage = reactive.Value(None)
search_error_msg = reactive.Value("")
# user-adjusted parameters: {"gage", "cu", "a_ft"} or None (pipeline defaults)
adjust_open = reactive.Value(False)
custom_params = reactive.Value(None)
M_TO_FT = 3.28084


@reactive.effect
@reactive.event(selected_gage)
def _reset_adjustments():
    adjust_open.set(False)
    custom_params.set(None)

# 2. Setup Page Layout
ui.page_opts(title=ui.div(
        ui.div(
            "Upper Colorado River Basin Naturalized Streamflow",
            style="font-size: 1.4rem; font-weight: 700; line-height: 1.2;"
        ),
        ui.div(
            "Author: Will Keenan",
            style="font-size: 0.75rem; font-weight: 400; color: #666666; margin-top: 2px;"
        ),
        style="text-align: left; width: 100%;"
    ), fillable=False, full_width=True, theme=shinyswatch.theme.solar)

# map + hydrograph fill most of the first screen; the basin panel is below (scroll)
with ui.layout_column_wrap(width=1/2, height="calc(100vh - 110px)", min_height="500px"):
    
    # LEFT PANEL: Map
    with ui.card():
        ui.card_header("Select a gage on the map or search by gage ID or name")

        # Top-left search controls using Selectize for autocomplete
        with ui.div(style="margin-bottom: 2px; width: 100%;"):
            ui.input_selectize(
                "gage_search_id", 
                label=None, 
                choices=gage_choices, 
                selected=None,
                width='100%',
                options={
                    "placeholder": "Search for a streamflow gage by name or ID #",
                    "allowEmptyOption": True
                }
            )

        @render.text
        def search_error():
            err = search_error_msg.get()
            return err if err else ""

        @render_widget
        def map():
            # Initialize Base Map 
            osm_layer = L.basemap_to_tiles(L.basemaps.OpenStreetMap.Mapnik)
            osm_layer.name = "Open Street Maps"
            ucol_style = {"color": "black", "opacity": 1, "weight": 2, "fillOpacity": 0.0, "fillColor": "black", 'interactive': False}
            ucol_layer = L.GeoData(
                geo_dataframe=ucol,
                style=ucol_style,
                interactive=False,
                name="Upper Colorado River Basin",
            )
            # style gages and add to map
            gage_style = {"radius": 5, "color": "blue", "fillColor": "grey", "fillOpacity": 0.8, "weight": 1}
            gages_layer = L.GeoData(
                geo_dataframe=gages,
                point_style=gage_style,
                name="Streamflow Gages",
            )
            # style watersheds, diversions, reservoirs
            wshed_style={"color": "blue", "weight": 2, "fillColor": "lightblue", "fillOpacity": 0.25, 'interactive': False}
            diversion_legend_style = {"radius": 4, "fillOpacity": 0.5, "weight": 1, "color": 'gray', 'fillColor':'gray'}
            res_c_style = {"radius": 4, "fillOpacity": 0.5, "weight": 1, "color": '#8a6d00', "fillColor": '#ffd400'}

            m = L.Map(center=(center_lat, center_lon), zoom=6, scroll_wheel_zoom=True, layers=[osm_layer, gages_layer, ucol_layer])

            # Centralized Selection Handler (Map click & Text input)
            def select_gage_by_id(gage_id):
                gage_str = str(gage_id).strip()
                match = gages[gages['gage'].astype(str).str.strip() == gage_str]
                
                if match.empty:
                    search_error_msg.set("invalid gage ID")
                    return False

                search_error_msg.set("")
                row = match.iloc[0]
                gage = row['gage']
                name = row['name']
                lat, lon = row.geometry.y, row.geometry.x

                selected_gage.set({"gage": gage, "name": name})

                if input.gage_search_id() != str(gage):
                    ui.update_selectize("gage_search_id", selected=str(gage))

                # Clear existing Watershed and Diversions layers
                names = list(CU_COLORS.keys())
                names.append('Active Watershed')
                names.append('Reservoirs')
                for layer in list(m.layers):
                    if layer.name in names:
                        m.remove_layer(layer)

                # Watershed Handling
                selected_basin_df = basins[basins['gage'] == gage]
                if not selected_basin_df.empty:
                    watershed_layer = L.GeoData(
                        geo_dataframe=selected_basin_df,
                        style=wshed_style,
                        interactive=False,
                        name="Active Watershed"
                    )
                    m.add_layer(watershed_layer)

                    # Diversions Handling
                    selected_dvrs = gpd.clip(dvrs, selected_basin_df).copy()
                    if not selected_dvrs.empty:
                        for cu_type in selected_dvrs['siteUse'].unique():
                            type_dvrs = selected_dvrs[selected_dvrs['siteUse']==cu_type].copy()

                            color = CU_COLORS[cu_type]
                            
                            diversion_style = {"radius": 4, "fillOpacity": 0.5, "weight": 1, "color": color}
                            diversions_layer = L.GeoData(
                                geo_dataframe=type_dvrs,
                                point_style={"type": "circle"}, 
                                style=diversion_style,
                                interactive=False,
                                name=cu_type
                            )
                            diversions_layer.on_click(div_click)
                            m.add_layer(diversions_layer)

                    # trigger reservoirs in the basin (yellow points)
                    selected_ress_c = gpd.clip(res_points, selected_basin_df).copy()
                    if not selected_ress_c.empty:
                        res_c_layer = L.GeoData(
                            geo_dataframe=selected_ress_c,
                            point_style={"type": "circle"},
                            style=res_c_style,
                            interactive=False,
                            name='Reservoirs'
                        )
                        res_c_layer.on_click(res_click)
                        m.add_layer(res_c_layer)

                m.center = (lat, lon)

                return True

            def div_click(event=None, feature=None, **kwargs):
                if not feature or "properties" not in feature:
                    return

                props = feature.get("properties", {})
                point_name = props.get("label", "Unknown Location")
                coords = feature.get("geometry", {}).get("coordinates", [])

                if len(coords) < 2:
                    return

                lat, lon = coords[1], coords[0]

                for layer in list(m.layers):
                    if isinstance(layer, L.Popup):
                        m.remove_layer(layer)

                popup_content = widgets.HTML(
                    value=f"{point_name}"
                )

                popup = L.Popup(
                    location=[lat, lon],
                    child=popup_content,
                    close_button=True,
                    auto_close=True,
                )
                m.add_layer(popup)

            def res_click(event=None, feature=None, **kwargs):
                if not feature or "properties" not in feature:
                    return

                props = feature.get("properties", {})
                point_name = props.get("label", "Unknown Location")
                coords = feature.get("geometry", {}).get("coordinates", [])

                if len(coords) < 2:
                    return

                lat, lon = coords[1], coords[0]

                for layer in list(m.layers):
                    if isinstance(layer, L.Popup):
                        m.remove_layer(layer)

                popup_content = widgets.HTML(
                    value=f"{point_name}"
                )

                popup = L.Popup(
                    location=[lat, lon],
                    child=popup_content,
                    close_button=True,
                    auto_close=True,
                )
                m.add_layer(popup)

            # Map Click Event Handler
            def gage_click(event=None, feature=None, id=None, **kwargs):
                if feature and 'properties' in feature:
                    gage = feature['properties'].get('gage')
                    if gage:
                        select_gage_by_id(gage)

            gages_layer.on_click(gage_click)

            # Reactive Observer on selectize drop-down change
            @reactive.effect
            @reactive.event(input.gage_search_id)
            def _():
                gage_id = input.gage_search_id()
                if gage_id:
                    select_gage_by_id(gage_id)

            # HTML content representing each layer's style
            legend_html = f"""
            <div style="
                background-color: white; 
                padding: 10px; 
                border-radius: 5px; 
                border: 1px solid #ccc;
                box-shadow: 0 0 5px rgba(0,0,0,0.2);
                font-family: Arial, sans-serif;
                font-size: 12px;
                line-height: 20px;
            ">
                <b style="font-size: 13px;">Legend</b><br/>
                
                <!-- Lines / Polygons -->
                <div style="display: flex; align-items: center; margin-top: 5px;">
                    <span style="display: inline-block; width: 18px; height: 3px; background-color: {ucol_style['color']}; margin-right: 8px;"></span>
                    <span>Upper Colorado Basin</span>
                </div>
                
                <div style="display: flex; align-items: center; margin-top: 4px;">
                    <span style="display: inline-block; width: 16px; height: 12px; border: 2px solid {wshed_style['color']}; background-color: rgba(173, 216, 230, 0.25); margin-right: 8px;"></span>
                    <span>Active Watershed</span>
                </div>


                <!-- Points -->
                <div style="display: flex; align-items: center; margin-top: 4px;">
                    <span style="display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 1px solid {gage_style['color']}; background-color: {gage_style['fillColor']}; margin-right: 11px; margin-left: 3px;"></span>
                    <span>Streamflow Gage</span>
                </div>

                <div style="display: flex; align-items: center; margin-top: 4px;">
                    <span style="display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 1px solid {diversion_legend_style['color']}; background-color: {diversion_legend_style['fillColor']}; margin-right: 11px; margin-left: 3px;"></span>
                    <span>Diversion</span>
                </div>

                <div style="display: flex; align-items: center; margin-top: 4px;">
                    <span style="display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 1px solid {res_c_style['color']}; background-color: {res_c_style['fillColor']}; margin-right: 11px; margin-left: 3px;"></span>
                    <span>Reservoir (storage data)</span>
                </div>
            </div>
            """

            # Create an ipywidgets HTML control and wrap it as a map control
            legend_widget = widgets.HTML(value=legend_html)
            legend_control = L.WidgetControl(widget=legend_widget, position="bottomright")
            
            m.add_control(legend_control)

            return m
    # RIGHT PANEL: Date, Units, Plot & Export
    with ui.card():
        #ui.card_header("Streamflow and Consumptive Use Timeseries")
        
        with ui.div(style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1px; margin-bottom: 1px;"):
            with ui.div(style="display: flex; gap: 1px; flex-grow: 1;"):
                ui.input_date_range(
                    "date_range", 
                    "Select Date Range:", 
                    start="2015-10-01", 
                    end="2020-09-30"
                )
                
                # ui.input_select(
                #     "units", 
                #     "Select Flow Units:", 
                #     choices={"cfs": "cfs", "cms": "cms", "mmd": "mmd (millimeters / day)"},
                #     selected="cfs"
                # )
            
            with ui.div(style="margin-top: 1px;"):
                @render.download_button(
                    label="Download", 
                    filename=lambda: f"USGS-{selected_gage.get()['gage'] if selected_gage.get() else 'data'}_extracted.csv"
                )
                async def download_data():
                    results = get_filtered_data()
                    await asyncio.sleep(0.25)
                    if results is not None:
                        df_filtered, _ = results
                        yield df_filtered.to_csv(index=False)

        @reactive.calc
        def get_filtered_data():
            gage_info = selected_gage.get()
            #unit_choice = input.units()
            unit_choice = 'cfs'
            start_date, end_date = input.date_range()

            if gage_info is None:
                return None
            gage = gage_info["gage"]
            ts_path = ts_dir / f"{gage}.parquet"
            if ts_path.exists():
                df = pd.read_parquet(ts_path)
            elif (ts_dir / f"{gage}.csv").exists():   # older CSV output; remove once parquets exist
                df = pd.read_csv(ts_dir / f"{gage}.csv")
            else:
                return None
            df['date'] = pd.to_datetime(df['date'])
            df.index = df['date']

            # user-adjusted parameters: recompute on the full record (the Glover warm-up uses the
            # first year), keep the pipeline estimate alongside for comparison
            params = custom_params.get()
            if params is not None and params['gage'] == gage and gage in basin_info.index:
                default_nat2 = df['Q_NAT2_cfs'].copy()
                df = recompute_irrigation(df, basin_info.loc[gage, 'irr_cu_factor'],
                                          params['cu'], params['a_ft'])
                df['Q_NAT2_default_cfs'] = default_nat2

            Q_col = f'Q_{unit_choice}'
            first_valid = df[Q_col].first_valid_index()
            last_valid = df[Q_col].last_valid_index()

            if first_valid is not None and last_valid is not None:
                df = df.loc[first_valid:last_valid].copy()
            else:
                df = df.iloc[0:0]
            
            mask = (df['date'] >= pd.to_datetime(start_date)) & (df['date'] <= pd.to_datetime(end_date))
            filtered_df = df.loc[mask].copy()

            first_valid_str = first_valid.strftime('%Y-%m-%d')
            last_valid_str = last_valid.strftime('%Y-%m-%d')

            if filtered_df.empty:
                return filtered_df, (first_valid_str, last_valid_str)

            unit_cols = [col for col in df.columns if col.endswith(f'_{unit_choice}')]
            columns = ['date'] + unit_cols + (['nat_method'] if 'nat_method' in df.columns else [])
            filtered_df = filtered_df[columns]

            return filtered_df, (first_valid_str, last_valid_str)

        @render_widget
        def plot_flows():
            gage_info = selected_gage.get()
            unit = 'cfs' #unit = input.units()
            
            if gage_info is None:
                fig = go.Figure()
                fig.add_annotation(
                    text="Click a stream gage on the map to view its interactive hydrograph.",
                    xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                    font=dict(size=14, color="gray")
                )
                fig.update_layout(xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                  yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                return fig

            df, valid_range = get_filtered_data()
            df = df.copy()
            q_obs = f'Q_unfilled_{unit}'

            if df.empty:
                fig = go.Figure()
                fig.add_annotation(
                    text=f"No data for these dates. Period of record: {valid_range[0]} - {valid_range[1]}",
                    xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                    font=dict(size=14, color="gray")
                )
                fig.update_layout(xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                  yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                return fig
            
            name = gage_info['name']
            gage = gage_info['gage']
            
            fig = go.Figure()
            df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')

            # order it by precedence then reverse it so the labels work
            cu_types = ['irrigation', 'intrabasin', 'evap', 'interbasin', 'transbasin', 'municipal', 'industrial', 'hydropower']
            cu_types = reversed(cu_types)
            cu_labels = {
                'irrigation':'irrigation', 
                'municipal':'municipal', 
                'interbasin':'transbasin exported (outside CRB)', 
                'industrial':'industrial', 
                'hydropower':'hydropower', 
                'intrabasin':'transbasin exported (within CRB)', 
                'transbasin':'transbasin imported',
                'evap':'reservoir evaporation (in storage change)'
            }

            for cu_type in cu_types:
                col_name = f'{cu_type}_{unit}'
                if col_name in df.columns and df[col_name].sum() != 0:
                    if cu_type == 'transbasin':
                        stack_name = 'positive_stack'
                    else:
                        stack_name = 'negative_stack'
                        
                    fig.add_trace(go.Scatter(
                        x=df['date'], y=df[col_name],
                        name=cu_labels[cu_type], mode='lines',
                        line=dict(width=0.5, color=CU_COLORS.get(cu_type, '#cccccc')),
                        stackgroup=stack_name, 
                        fillcolor=CU_COLORS.get(cu_type, '#cccccc'), opacity=0.6,
                        hovertemplate='<b>%{hovertext}</b><br>%{y:.1f} ' + unit + '<extra></extra>',
                        hovertext=[cu_labels[cu_type]] * len(df)
                    ))

            q_nat2 = f'Q_NAT2_{unit}'
            if q_nat2 in df.columns:
                fig.add_trace(go.Scatter(
                    x=df['date'], y=df[q_nat2], name='estimated natural flow', mode='lines',
                    line=dict(color='forestgreen', width=2),
                    hovertemplate='<b>estimated natural flow</b><br> %{y:.1f} ' + unit + '<extra></extra>'
                ))
                if np.all(df[q_nat2].isna()):
                    subtitle=dict(text='NOTE: Not enough data for naturalization at this gage', font=dict(size=12))
                else:
                    subtitle=dict()
                if 'Q_NAT2_default_cfs' in df.columns:
                    p = custom_params.get()
                    fig.add_trace(go.Scatter(
                        x=df['date'], y=df['Q_NAT2_default_cfs'], name='default natural flow estimate',
                        mode='lines', line=dict(color='forestgreen', width=1.5, dash='dot'), opacity=0.6,
                        hovertemplate='<b>default natural flow</b><br> %{y:.1f} ' + unit + '<extra></extra>'
                    ))
                    subtitle = dict(text=(f"Natural flow recomputed with irrigation efficiency {p['cu']:.2f} and "
                                          f"{p['a_ft'] / M_TO_FT:,.0f} m irrigated land to stream "
                                          "(dotted: default estimate)"), font=dict(size=12))
            else:
                subtitle=dict()

            q_scaled = f'Q_NAT2_scaled_{unit}'   # present (on routed days) where hybrid routing ran

            # reservoir storage change (+ = filling). Water-balance days: added to natural flow (solid).
            # Routing days: natural flow is built from upstream gages (scaled) or from them plus the
            # filtered leftover water balance (hybrid), which carries storage change only after filtering.
            # Solid black on both.
            ds_col = f'storage_change_{unit}'
            if ds_col in df.columns:
                ds = df[ds_col]
                method = df['nat_method'] if 'nat_method' in df.columns else pd.Series('water_balance', index=df.index)
                hybrid = q_scaled in df.columns and df[q_scaled].notna().any()
                routed_name, routed_note = (
                    ('reservoir storage change (routed days, filtered)',
                     'enters natural flow only through the filtered local inflow') if hybrid else
                    ('reservoir storage change (routed days, not used)',
                     'not used: natural flow routed from upstream gages'))
                # loop variable is ds_name, not name: name holds the river name used in the plot title
                for m, ds_name, note in (
                        ('water_balance', 'reservoir storage change', 'added to natural flow'),
                        ('routing', routed_name, routed_note)):
                    s = ds.where(method == m)
                    if (s.fillna(0) != 0).any():
                        fig.add_trace(go.Scatter(
                            x=df['date'], y=s, name=ds_name, mode='lines',
                            line=dict(color='black', width=1),
                            hovertemplate=f'<b>reservoir storage change</b> (+ = filling; {note})<br>%{{y:.1f}} '
                                          + unit + '<extra></extra>'
                        ))

            # observed flow last so it is drawn on top of the CU shading (e.g. transbasin imports)
            if q_obs in df.columns:
                fig.add_trace(go.Scatter(
                    x=df['date'], y=df[q_obs], name='observed flow', mode='lines',
                    line=dict(color='royalblue', width=1.5),
                    hovertemplate='<b>observed flow</b><br>%{y:.1f} ' + unit + '<extra></extra>'
                ))

            fig.update_layout(
                title=dict(text=f'{name} (USGS-{gage})', font=dict(size=16), subtitle=subtitle), #, Period of record {valid_range[0]} to {valid_range[1]}
                xaxis=dict(title='Date', showgrid=True, gridcolor='#f0f0f0', automargin=True),
                yaxis=dict(title=f'Streamflow ({unit})', showgrid=True, gridcolor='#f0f0f0'),
                #legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
                margin=dict(l=40, r=40, t=40, b=40),
                xaxis_type='date',
                hovermode="x unified",
                template="plotly_white",
                showlegend=False
            )
            # go again
            return fig
# BOTTOM PANEL: parameters of the selected basin
WATER_BALANCE = 'Water balance'
ROUTED = 'Upstream natural flow, routed and scaled'
METHOD_NOTES = {
    WATER_BALANCE: 'observed flow + consumptive use + reservoir storage change, with lagged '
                   'irrigation return flows',
    ROUTED: 'natural flow of the upstream gages, routed to this gage and scaled up to cover the '
            'ungaged area',
}
HYBRID = 'Upstream natural flow, routed, plus local inflow'
METHOD_NOTES[HYBRID] = ('natural flow of the upstream gages, routed to this gage, plus the inflow from the '
                        'ungaged area: the water balance minus the routed inflows, averaged over 31 days '
                        'except rises well above its noise (storms, early melt), which are kept daily.')
NOT_ESTIMATED = 'Not estimated: unrecorded transfers into this basin make the natural flow unreliable'


def is_hybrid(b):
    return 'routing_mode' in b and b['routing_mode'] == 'hybrid'


def method_text(b):
    """'Water balance', 'Upstream natural flow, routed and scaled' or, with hybrid routing, 'Upstream
    natural flow, routed, plus local inflow' (with water-year counts when a reservoir basin uses both)."""
    if b['method'] == 'not_estimated':
        return NOT_ESTIMATED, None
    routed = HYBRID if is_hybrid(b) else ROUTED
    n_r = int(b['wy_routing']) if 'wy_routing' in b and pd.notna(b['wy_routing']) else 0
    n_w = int(b['wy_water_balance']) if 'wy_water_balance' in b and pd.notna(b['wy_water_balance']) else 0
    if n_r and n_w:
        wy = lambda n: f"{n} water year{'s' if n != 1 else ''}"
        return (f"{routed} ({wy(n_r)}); {WATER_BALANCE} ({wy(n_w)})",
                f"{routed}: {METHOD_NOTES[routed]}. {WATER_BALANCE}: {METHOD_NOTES[WATER_BALANCE]}.")
    m = routed if n_r else WATER_BALANCE
    return m, METHOD_NOTES[m].capitalize() + '.'


def info_item(label, value, note=None):
    return ui.div(
        ui.div(label, class_="text-muted", style="font-size: 0.75rem;"),
        ui.div(value, style="font-size: 1rem; font-weight: 600;"),
        ui.div(note, class_="text-muted", style="font-size: 0.7rem;") if note else None,
        style="min-width: 150px; flex: 1 1 150px;",
    )


with ui.card(fill=False):
    ui.card_header("Basin details")

    @render.ui
    def basin_panel():
        gage_info = selected_gage.get()
        if gage_info is None:
            return ui.div("Select a gage to see how its natural flow was estimated.", class_="text-muted")
        gage = str(gage_info['gage'])
        if gage not in basin_info.index:
            return ui.div("No naturalization details for this gage.", class_="text-muted")
        b = basin_info.loc[gage]

        dist = f"{b['glover_a_ft'] / 3.28084:,.0f} m ({b['glover_a_ft']:,.0f} ft)"
        if pd.notna(b['irrigated_km2']):
            dist_note = f"mean over {b['irrigated_km2']:,.1f} km² irrigated (GMIA-NEXT 2024)"
        else:
            dist_note = "no irrigated land mapped; basin median used"
        cu_note = "share of diverted water consumed by crops; the rest returns to the stream"
        n_w = b['wy_water_balance'] if 'wy_water_balance' in b and pd.notna(b['wy_water_balance']) else 1
        if b['method'] == 'below_reservoir' and n_w == 0 and not is_hybrid(b):
            # every year routed: the estimate comes from the inflow basins and their own parameters
            unused = " (not used here: the estimate comes from the inflow basins)"
            dist_note += unused
            cu_note += unused
        items = [info_item("Drainage area", f"{b['area_km2']:,.0f} km²")]
        if has_irrigation(gage):   # irrigation parameters only where irrigation is diverted
            items += [info_item("Irrigation efficiency", f"{b['irr_cu_factor']:.2f}", cu_note),
                      info_item("Irrigated land to stream", dist, dist_note)]
        items.append(info_item("Diversion sites", f"{int(b['n_diversions'])}"))
        if pd.notna(b['nse_usbr']) and np.isfinite(b['nse_usbr']):
            items.append(info_item("Fit to USBR natural flow (monthly)",
                                   f"NSE {b['nse_usbr']:.2f}, bias {b['pbias_usbr']:+.0f}%"))

        label, note = method_text(b)
        parts = [
            ui.div(ui.span("Method: ", class_="text-muted"), label,
                   ui.div(note, class_="text-muted", style="font-size: 0.75rem;") if note else None,
                   style="margin-bottom: 8px;"),
            ui.div(*items, style="display: flex; flex-wrap: wrap; gap: 12px 24px;"),
        ]
        if b['method'] == 'below_reservoir' and isinstance(b['inflow_gages'], str) and b['inflow_gages']:
            rows = []
            for entry in b['inflow_gages'].split(';'):
                g, span, n = entry.split(':')
                first, last = span.split('-')
                years = f"water year {first}" if n == '1' else f"{n} water years between {first} and {last}"
                rows.append(ui.tags.li(f"{g} – {gage_names.get(g, '')} (used in {years})"))
            rest = ("the rest is the ungaged area's inflow from the water balance." if is_hybrid(b)
                    else "the total is scaled up to cover ungaged area.")
            share = (f"Gaged inflows carry a median {b['median_frac_in']:.0%} of the outflow; {rest}"
                     if pd.notna(b['median_frac_in']) else None)
            parts += [
                ui.div("Inflow gages used", class_="text-muted", style="font-size: 0.75rem; margin-top: 10px;"),
                ui.tags.ul(*rows, style="margin: 2px 0 4px 0; padding-left: 20px; font-size: 0.85rem;"),
                ui.div(share, class_="text-muted", style="font-size: 0.75rem;") if share else None,
            ]
        return ui.div(*parts)

    @render.ui
    def adjust_panel():
        gage_info = selected_gage.get()
        if gage_info is None or str(gage_info['gage']) not in basin_info.index:
            return None
        gage = str(gage_info['gage'])
        b = basin_info.loc[gage]
        if b['method'] != 'standard':
            return ui.div("Adjusting parameters is available for basins above reservoirs only.",
                          class_="text-muted", style="font-size: 0.8rem; margin-top: 10px;")
        if not has_irrigation(gage):
            return ui.div("No irrigation diversions in this basin, so these parameters do not "
                          "change its natural flow.", class_="text-muted",
                          style="font-size: 0.8rem; margin-top: 10px;")
        parts = [ui.input_action_button("adjust_btn", "Adjust Parameters", class_="btn-sm",
                                        style="margin-top: 10px;")]
        if adjust_open.get():
            p = custom_params.get()
            cu = p['cu'] if p else b['irr_cu_factor']
            dist_m = (p['a_ft'] if p else b['glover_a_ft']) / M_TO_FT
            parts.append(ui.div(
                ui.input_numeric("adj_cu", "Irrigation efficiency (0-1)",
                                 value=round(float(cu), 2), min=0, max=1, step=0.01),
                ui.input_numeric("adj_dist_m", "Irrigated land to stream distance (m)",
                                 value=round(float(dist_m)), min=1, step=10),
                ui.div(
                    ui.input_action_button("recompute_btn", "Recompute Natural Flow",
                                           class_="btn-sm btn-primary"),
                    ui.input_action_button("reset_btn", "Reset to defaults", class_="btn-sm"),
                    style="display: flex; gap: 8px; align-items: end; margin-bottom: 1rem;",
                ),
                ui.div(f"Defaults: irrigation efficiency {b['irr_cu_factor']:.2f}, "
                       f"{b['glover_a_ft'] / M_TO_FT:,.0f} m. The recomputed series is plotted and "
                       "included in the download.", class_="text-muted",
                       style="font-size: 0.75rem; width: 100%;"),
                style="display: flex; flex-wrap: wrap; gap: 4px 16px; align-items: end; margin-top: 8px;",
            ))
        return ui.div(*parts)


def has_irrigation(gage):
    path = ts_dir / f"{gage}.parquet"
    if not path.exists():
        return False
    try:
        irr = pd.read_parquet(path, columns=['irrigation_cfs'])['irrigation_cfs']
    except Exception:   # no irrigation column
        return False
    return bool(irr.abs().sum() > 0)


@reactive.effect
@reactive.event(input.adjust_btn)
def _toggle_adjust():
    adjust_open.set(not adjust_open.get())


@reactive.effect
@reactive.event(input.recompute_btn)
def _recompute():
    gage_info = selected_gage.get()
    cu, dist_m = input.adj_cu(), input.adj_dist_m()
    if gage_info is None:
        return
    if cu is None or not 0 <= cu <= 1 or dist_m is None or dist_m <= 0:
        ui.notification_show("Enter an irrigation efficiency between 0 and 1 and a distance above 0 m.",
                             type="warning")
        return
    custom_params.set({"gage": str(gage_info['gage']), "cu": float(cu), "a_ft": float(dist_m) * M_TO_FT})


@reactive.effect
@reactive.event(input.reset_btn)
def _reset_params():
    custom_params.set(None)

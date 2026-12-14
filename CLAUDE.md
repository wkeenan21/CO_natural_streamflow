# CLAUDE.md

## Project goal
Build a dataset of **daily natural (naturalized) streamflow estimates for USGS gages in the
Upper Colorado River Basin (UCRB / "UCOL")**, plus a Shiny app that lets hydrologists and
non-specialists view and export that data. The app and dataset will accompany a journal
publication.

Not everything here is automated, and it shouldn't all be. One-off steps (basin delineation,
gage selection, irrigation mapping, distance matrix, reservoir lists) were run once and their
outputs are reused as static inputs. Only data that changes over time is automated.

## Where the work lives
- **`shiny-app/ucol_natural/`**: the app and its data pipeline. **New work goes here.**
  - `app.py`: Shiny for Python (Express) app. ipyleaflet map (UCOL, gages, basins, diversions,
    reservoirs) and a Plotly hydrograph: observed (`Q_unfilled_*`), estimated natural
    (`Q_NAT2_*`), USBR natural (`Q_NATUSBR_*`), stacked consumptive use; CSV download.
    A "Basin details" card below both panels reads `timeseries/basin_info.csv`.
    Standard-method basins with irrigation have "Adjust Parameters": users set the irrigation CU
    factor (labeled "irrigation efficiency" in the app; same value) and irrigated-land-to-stream distance, and "Recompute Natural Flow" reruns the
    irrigation step (`naturalize.recompute_irrigation`, same formula as the pipeline; reproduces
    the stored Q_NAT2 to < 0.15 cfs with default values) on the full record. The plot shows the
    default estimate dotted; the download carries the recomputed columns plus
    `Q_NAT2_default_cfs`. Below-reservoir basins aren't adjustable yet. The map draws only the
    trigger reservoirs (`storage_reservoirs.csv`) as yellow points. Runs in conda env `for_shiny`.
    Paths are relative to `app.py` (`APP_DIR`). It reads `timeseries/<gage>.parquet`
    and falls back to the old `<gage>.csv` when no parquet exists.
  - `pipeline/`: data pipeline (see below).
  - `spatial_data/`: static inputs (basins, gages, reservoirs, DRI evap reservoir points,
    diversion points, `basin_irrigation_percentages.csv`, `dist_matrix.csv`,
    `usbr_nat_flows.csv`).
  - `timeseries/`: per-gage output read by the app (currently old CSVs; parquets once the
    pipeline has run).
- **`scripts/v2/workflow.py`**: the original interactive workflow (~2,700 lines, run block by
  block). Its naturalization loop has been ported to `pipeline/naturalize.py`; keep
  `workflow.py` as the record of one-off steps (gage search, delineation, attributes) and
  don't refactor it.
- **`scripts/v3/ucrb_diversions.py`**: the USGS diversion download script (Knight & Lopez, USGS),
  adapted into `pipeline/diversions.py`.
- **Out of scope (LSTM project):** `scripts/v1/`, the basin-selection / PREP NH sections at the
  end of `workflow.py`, `scripts/v2/eval.py`. Don't change or build on these unless asked.

## Data pipeline (`shiny-app/ucol_natural/pipeline/`)
```
pip install -r shiny-app/ucol_natural/pipeline/requirements.txt
python shiny-app/ucol_natural/pipeline/update_inputs.py   # daily: download/refresh inputs
python shiny-app/ucol_natural/pipeline/naturalize.py      # build timeseries/<gage>.parquet
```
- `common.py`: all paths and shared helpers (`fix_gage_id`, `fill_discharge_data`,
  `merge_window`). Paths are relative to the file, so scripts run from any folder.
- `update_inputs.py`: USGS streamflow (pygeohydro NWIS, falling back to dataretrieval
  waterdata), diversions (`diversions.py`), DRI reservoir evap. Each is cached in
  `pipeline/data/` (gitignored). After the first full run, only a recent window is
  re-downloaded and merged in (streamflow 120 d, diversions 730 d, evap 365 d). If a site
  fails, its cached copy is used. Flags: `--only`, `--full`, `--plots`,
  `--refresh-evap-reservoirs`. `storage` (`storage.py`, 2026-12-11): daily storage of the 83
  trigger reservoirs, full record each run, from USBR HydroData (no key), CDSS telemetry
  (`CDSS_API_KEY` optional), Utah DWRi (`dvrtview.exe`; the SensorThings API is used only to
  find stations) and the Wyoming State Engineer (`wyseo`, seoflow.wyo.gov BulkExport of a
  'Total Storage' dataset, like `diversions.fetch_wyseo`; site_ids are dataset identifiers, listed
  per station by POST /Data/Data_Location?location=<numeric id>)
  -> `pipeline/data/reservoir_storage_daily_af.parquet`, raw copies in
  `pipeline/data/storage/`. Site table `spatial_data/storage_reservoirs.csv` (one-off,
  `storage.py --build-sites`): every storage station inside UCOL with data after WY1980, merged
  across sources by name token + < 10 km (priority USBR > CDSS > Utah; reviewed overrides in
  `MERGE_SAME` / `MERGE_DIFFERENT`), location = member point nearest an NHD reservoir polygon,
  kept when capacity > 1,000 af. Capacity = largest water-year 95th percentile <= 2x their
  median (raw maxima are spiky). QC (`qc_storage`): outside [0, 1.05 cap], Hampel (31-day window,
  `HAMPEL_WINDOW`; NaN when > 5 MAD and > 2% cap from the median, or > 5% cap (`HAMPEL_CAP_FRAC`)
  whatever the MAD; was 7-day, uncapped, until 2026-12-14, which let Yamcolo's noisy 2010 winter
  telemetry through and gave -67 cfs natural flow at Yampa above Stagecoach; the cap also trims real
  short swings at Crystal and Willow Creek; readings with < 3 neighbours are kept, early USBR records are monthly),
  water years stuck at 0, excursions > 15% cap that reverse within 60 days, CDSS partial days.
  `storage_change_cfs`: gap fill with `C.fill_discharge_data` at 200 days Oct-Apr / 30 days
  May-Sep (CDSS telemetry is off in winter), daily difference (`SMOOTH_DAYS = 1`; naturalize.py smooths). `median_annual_swing`: median
  water-year max - min storage (water years >= 80% present), naturalize.py's reservoir-size test.
  **Wyoming lakes (2026-12-14, hand-added rows, not from `--build-sites`, which would drop them):**
  New Fork Lake, Viva Naughton, Boulder, Fremont and Willow lakes (WY SEO; records start 2011-11,
  2012-10, 2016-04, 2018-10, 2019-09). Points are the WY SEO stations (= NID dams within ~200 m);
  `nhd_dist_m` is 1.7-15 km because the NHD reservoir layer lacks these natural lakes. Their basins
  are NaN before the records start where the lakes swing >= 5% of flow (New Fork nr Big Piney,
  Blacks Fork nr Little America). No other WY/NM source found: NRCS AWDB has High Savery (monthly)
  and Viva Naughton (daily 2013-17 only); NM reservoirs besides Navajo are off-channel or small BIA.
- `diversions.py`: per-source fetchers plus the USGS filter (`divfilter`) and gap fill
  (`fill_missing_diversion_records`). It is tested against the original USGS functions and
  matches to rounding error.
- `naturalize.py`: port of workflow.py's "MERGE DIVERSIONS WITH STREAMFLOW" loop. Basins are
  processed smallest to largest; final `Q_NAT2_cfs` is kept in memory (`nat_store`) for
  reservoir basins downstream. Two methods (2026-12-11), chosen per water year:
  - **Water balance** (every basin): Q_NAT2 = standard method (CU added back, irrigation diversion
    removed, Glover-lagged return flow) + `storage_change_cfs` (sum of the daily storage change
    of the trigger reservoirs in the basin, 0 where a record is missing). **Not floored at 0 since
    2026-12-14** (it was): Q_NAT2 can be negative where the terms don't balance (lagged return flow
    above winter flow, storage noise), and Muskingum routing of inflows is signed too (no clip).
    `nat2_water_balance_cfs` and `nat2_water_balance_unclipped_cfs` are now equal.
    **Smoothing (2026-12-14):** storage change always gets a 15-day centered mean
    (`STORAGE_SMOOTH_DAYS`; daily readings are noisy and one-day swings made negative winter natural
    flow, e.g. Yamcolo at Yampa above Stagecoach). When a basin also has a non-zero
    interbasin/intrabasin/transbasin diversion (`TRANSFER_USES`), those records get the same mean
    (`transfer_smoothing` in nat_results.csv). Routing dam releases to the gage (NHD distance +
    signed Muskingum) was tested at 09237450 and only smoothed (travel ~1 day); not adopted. Why
    smooth transfers: operator-set transfer records
    (pumping, tunnels) are blocky and only cancel the reservoir releases that feed them at a common
    timescale (Willow Creek, Homestake, Upper Blue); a 30-day storage mean everywhere spread
    drawdowns weeks ahead of the transfer blocks. Tested 2026-12-14 and not adopted: a QC that
    removed storage steps > 10x the local change not corroborated by outflow within 5 days
    (removed ~2,000 days, including real releases where recent diversions are monthly-filled).
    `plot_water_balance.py --gages ...` plots every water-balance term per gage
    (`pipeline/data/plots/water_balance_terms.pdf`; `--data-dir` for an `--out-dir` run).
    Trigger reservoirs = `storage_reservoirs.csv` points inside the basin. DRI evaporation is used
    only in basins with a trigger reservoir: each water year's total is spread over its days in
    proportion to the day's share of that year's natural flow (`evap_cfs`; the DRI daily values
    stay in `evap_<name>` in naturalized_full). Basins without triggers have no evap term.
  - **Routing** (reservoir basins: trigger reservoirs' median annual storage swing >= 5% of mean
    annual natural flow (capacity if a reservoir has no full water year; was capacity >= 10% until
    2026-12-14; swing is ~50% of capacity, `storage_swing_pct` in nat_results.csv), or
    "below" + "reservoir" in the name): Q_NAT2 = sum of Muskingum-routed inflow Q_NAT2 / frac_in,
    so each inflow carries its own basin's Glover lag. **frac_in = Σ inflow Q_NAT2 / Σ outlet
    water balance** (`nat2_water_balance_unclipped_cfs`; when there was a floor at 0 it added
    ~22% at Uncompahgre at Delta, where lagged return flow exceeds winter flow) over the overlap days (>= 3 good water years, `MIN_INFLOW_YEARS`; was 10),
    inflow set covering >= 33% of the area, used when frac_in > 0.75 (`FRAC_IN_MIN`; was 0.5).
    Otherwise the shortest-record gage is dropped and the set reselected. frac_in > 1 is allowed
    (riparian ET, channel losses, unaccounted CU).
  - A year without routing is NaN when the trigger reservoirs lacking storage that year (< 80% of
    days, `STORAGE_YEAR_MIN_FRAC`) swing >= 5% of the basin's mean annual natural flow
    (`STORAGE_MISSING_MAX_PCT`); before McPhee, Ridgway and Lake Nighthorse first filled their
    storage change counts as 0, not missing (`FIRST_FILL`). The old short-record NaN rule and
    the NHD-polygon trigger (`RES_INSIDE_FRAC`) are gone.
  Why: at the 13 gages with USBR natural flows the water balance matched USBR monthly as well
  as routing (`scripts/v3/routing_vs_waterbalance_daily.py`), but routing is kept where data
  allow because it is more physically defensible (and smoother below big dams). Per-day method
  in `nat_method` (naturalized_full), water-balance series in `nat2_water_balance_cfs`, per-gage
  counts in nat_results.csv (`wy_routing`, `wy_water_balance`, `wy_nan_storage`,
  `storage_capacity_pct`, `trigger_reservoirs`). Per basin-year frac_in (with
  `frac_in_no_storage`) in `pipeline/data/frac_in.csv`.
  - `NO_NATURAL_FLOW` (2026-12-14): gages processed (observed flow kept) but with all natural-flow
    columns NaN, method `not_estimated` in basin_info, and never used as routing inflows.
    Currently 09015000 (below Shadow Mountain): Adams Tunnel is added back in full but is mostly
    Lake Granby water lifted by the Farr Pumping Plant (no CDSS record), which gave blocky winter
    natural flow of 250-575 cfs and frac_in 1.17 at Granby. Granby (09019500) now uses the water
    balance (summer only: its observed record is mostly May-Sep); Windy Gap routing fell from
    15 to 6 water years. Mainstem downstream changed < 0.5%.
  Outputs: `timeseries/<gage>.parquet` (app columns), `timeseries/basin_info.csv` (app basin
  panel: method, CU factor, Glover distance, inflow gages as `gage:wy1-wy2:n;...`),
  `pipeline/data/naturalized_full/`, `pipeline/data/nat_results.csv`,
  `spatial_data/ucrb_diversion_master_table.parquet`. `--gages` runs a subset.
  Below-reservoir validation: each inflow gage is held out and predicted from the others
  (same dates as `frac_in`, per-year inflow set and `frac_covered`, skipped in years it carries
  < 10% or > 50% of the basin's estimated natural flow, `C.MIN/MAX_VALIDATION_SHARE` in
  common.py; chosen for the old frac_in > 0.5 rule, not revisited for 0.75). NSE/PBIAS/r go to
  `pipeline/data/inflow_validation.csv` (per basin + inflow gage) and
  `inflow_validation_by_year.csv`. Whole-record PBIAS is ~0 by construction (in-sample ratio).
  In-sample is intended (decided 2026-11-13): the method only reconstructs years that have
  data, never predicts unseen years, and one year barely moves frac_in.
- Sensitivity runs (`naturalize.py`) (2026-12-08): `--flood-eff`, `--sprinkler-eff`, `--timescale-mult` (Glover
  a^2*S/T, applied as T/mult) and `--out-dir` (all outputs go there instead of production). Four
  corner runs (timescale 0.1x/10x x flood/sprinkler 0.2/0.6 and 0.6/0.9) are in
  `pipeline/data/sensitivity/ts-<low|high>_ie-<low|high>/`. `plot_sensitivity.py` plots each run's %
  change from production in mean annual volume, mean annual peak and mean annual minimum daily
  Q_NAT2 at the 10 gages of `usbr_median_hydrographs.py` -> `plots/sensitivity_metrics.pdf`
  (values in `pipeline/data/plots/sensitivity_metrics.csv`). "Efficiency" = consumed fraction
  (CU factor), so higher efficiency -> more depletion added back -> higher natural flow.
  One-at-a-time runs (2026-12-09) in `pipeline/data/sensitivity_oat/<ie-low|ie-high|T-1000|T-50000>/`
  (efficiency as above at T = 5,000; T = 1,000 / 50,000 ft2/day via --timescale-mult 5 / 0.1 at
  production efficiency). `plot_sensitivity_oat.py` -> `plots/sensitivity_oat_hydrographs.pdf`:
  median hydrographs, left = efficiency, right = transmissivity (White nr Watson, Bluff, Lees Ferry).
- `plot_inflow_validation.py`: "Ungaged Inflows Leave-One-Out Validation" figure
  (`plots/inflow_validation_by_year.pdf` at the repo root; figure PDFs go to `C.FIGURES_DIR`): median yearly NSE (top left) and percent
  bias (bottom left) per water year with the IQR shaded, and a map (right; bigmap.jpg layers, Esri
  terrain + USGS hydro tiles via contextily, skipped offline) of held-out inflow gages colored by
  median yearly NSE. Numbers in `inflow_validation_by_year_stats.csv`
  and `inflow_validation_by_gage_stats.csv`. Uses `inflow_validation_by_year.csv` filtered to the
  share bounds, WY 1980-2026 and inflow gages with >= 5 scored years, so tightening them needs no naturalize.py rerun. `--hydrographs` adds a daily
  observed-vs-predicted PDF.
- `download_nhd.py` (one-off, run by Will): NHD HR flowlines for UCRB HU4s 1401-1408 from the
  USGS staged HU4 products (GeoPackage, else Shapefile; NHD is retired since 2023-10 but still
  hosted). Keeps every flowline type, labelled `flow_class` (stream_perennial / intermittent /
  ephemeral, canal_ditch, artificial_path, ...), EPSG:5070, 2-D. Writes to
  `pipeline/data/nhd/` (gitignored, large): per-HU4 and combined UCRB geoparquet,
  `basins/<gage>.parquet` clipped to each whole drainage, `basin_flowline_km.csv`.
  Artificial paths include wide mainstem river centerlines, so keep them with perennial streams.
- `irr_dist2stream.py` (one-off, local, ~1 min): replaced the earlier Earth Engine/IrrMapper
  version (`dist2stream.py`, removed 2026-11-13).
  GMIA-NEXT 2024 irrigation probability (`spatial_data/GMIA-NEXT_prob_NAM1_2024_v0.tif`,
  irrigated = prob >= 50%, 2024 taken as representative) and NHD stream_perennial +
  artificial_path by default, `--classes` adds e.g. canal_ditch (saved as
  `pipeline/data/nhd/streams_<tag>.gpkg`). Area-weighted **mean** distance (not RMS) of
  irrigated pixels to the nearest flowline per basin (whole drainage)
  -> `spatial_data/basin_dist2stream_gmia_<tag>.csv` (art-per and art-can-per both run;
  adding ditches cuts the median basin mean distance from 522 to 310 m). Mean, not RMS, on purpose: every irrigated
  acre gets equal weight, which gives the average return-flow response of the basin.
  GMIA-NEXT maps far less irrigated land in Colorado basins than `basin_irrigation_percentages.csv`
  (median ratio ~0.12). **naturalize.py uses the art-per `mean_dist_ft` as the per-basin Glover
  distance** (`C.DIST2STREAM_PATH`; basins with no mapped irrigation get the median), replacing
  the fixed 2,640 ft. `rd['glover_a_ft']` records it in nat_results.csv.
  **Glover kernel (fixed 2026-12-14):** `glover_unit_response` gives each day the volume returned
  between t - 0.5 and t + 0.5 days (erfc of the cumulative Glover return). It used to sample the
  return-rate curve once per day, which at timescales a^2*S/T of a few days or less missed most of
  the return and pushed it into the long tail. At production values the two agree to < 1.4 cfs.
  **Surface return pathway (2026-12-14):** `SURFACE_RETURN_FRAC` (0.5) of irrigation return flow
  returns on the day of diversion (tailwater, ditch spills); the rest goes through Glover
  (`lag_return_flow`, used by naturalize_gage and the app's recompute; was 100% Glover).
  Calibrating the timescale to remove negative natural flow was tested (2026-12-14) and not
  adopted: zero negatives needs timescales under ~5 days (no real lag) in most basins and is
  impossible in 7.
- **MANUAL CHANGES TO INPUTS (2026-11-30). Hand edits, not produced by any script. Keep them
  when inputs are re-copied from the N: drive, and make the same edits there.**
  How intrabasin works: the master table gives the origin (`decLat/decLong`, CU -1) and the
  delivery (`dest_decLat/dest_decLong`); `naturalize.load_diversion_sites` adds a `transbasin`
  twin (+1) at the delivery. A basin containing both ends drops both. When `siteUse` changes,
  the record column is renamed (`div_<shortID>_<siteUse>`), so `diversions_filtered_filled_cfs.parquet`
  was renamed by hand to match; the next `update_inputs.py` run gives the same name.
  1. **Dolores Tunnel** (shortID 147, `div_0147_intrabasin`): irrigation -> intrabasin (Dolores
     export, ~110 cfs mean). The delivery point (37.252006, -108.817627) is on purpose in the San Juan
     near Bluff basin and outside every smaller gaged basin. It isn't where the water is actually
     used. Putting it all in McElmo Creek (where it physically goes) took McElmo's
     natural flow to ~0 most of the year, and we only know the water stays in the San Juan. Raises
     the Dolores below McPhee by ~50 cfs, lowers Bluff by ~100 cfs; cancels at Lees Ferry.
  2. **Basin polygons:** in `spatial_data/all_UCOL_basins.parquet`, Colorado near Cisco (09180500),
     at Potash (09185600) and at Hite (09328960) were missing the upper Dolores (each held only 43%
     of Slick Rock, 09168730). Each was unioned with Slick Rock and sliver holes filled (Cisco 59,930
     -> 62,045 km2; USGS 62,419). Their `basin_irrigation_percentages.csv` and dist2stream rows still
     come from the old polygons.
  3. **South Canal / Gunnison Tunnel** (shortID 605, `div_0605_intrabasin`): irrigation ->
     intrabasin, an export from the Gunnison (inside Gunnison at Delta) delivered just across the
     divide at 38.517203, -107.681251 (Uncompahgre at Delta basin, below Colona). There is
     deliberately **no extra irrigation point** for the delivered water. Below Colona, the Uncompahgre
     ditches (Montrose & Delta, Ironstone, Selig, East, Loutsenhizer...) already divert ~1,530
     cfs in July against ~450 cfs arriving at Colona, so they already carry the tunnel water.
     Another irrigation point would count its CU and return flow twice. That double count was already
     happening at Grand Junction, where South Canal counted as irrigation on top of those ditches.
  4. **Ridgway Reservoir added** to `all_UCOL_reservoirs.parquet` and `..._centroids.parquet`
     (gnis_name 'Ridgway Reservoir', 4.086 km2). NHD HR has it as an unnamed perennial lake, so it was
     missing; the polygon is from NHDWaterbody in `pipeline/data/nhd/raw/NHD_H_1402_HU4_GPKG.zip`.
     Uncompahgre at Colona (09147500) and at Delta (09149500) are now below_reservoir. That ends the
     standard method's winter clipping at Delta, where ~500 cfs of Glover-lagged return flow exceeded
     observed winter flow.
  5. **Loutsenhizer Arroyo (383926107593001) removed from the project**: its flow is mostly
     irrigation return flow, but as an inflow gage it counted as natural flow (pushed Delta's frac_in
     to 1.33). Dropped from gages (parquet + shp), basins, dist_matrix, irrigation percentages,
     dist2stream CSVs, `attributes/all_UCOL_attributes.csv`, the streamflow cache and timeseries;
     281 gages written. Steps 4-5 were made 2026-11-30 on a trial basis. The pre-change files are in
     the session scratchpad (`before_ridgway/`), not in the repo, so use git to undo.
  6. **Great Cut Dike** (shortID 223, CDSS 7104676, `div_0223_intrabasin`), 2026-12-03: irrigation ->
     intrabasin. It takes Dolores Project water from McPhee to the Dove Creek and Towaoc-Highline
     canals, mostly on the San Juan side. As irrigation, only its CU was added back in the Dolores,
     so the Dolores below McPhee was too low in dry years (USBR's McPhee balance: inflow - release
     - dS - evap = Dolores Tunnel + Great Cut Dike from WY2011 on). Delivery point at Pleasant View, CO
     (37.5878, -108.7726), inside San Juan near Bluff and no smaller gaged basin. **New irrigation
     point shortID 1359** (`div_1359_irrigation`, same WDID, 37.5878, -108.77) next to it applies the
     delivered water, unlike South Canal (step 3): no other diversion there carries it. So Bluff gets
     import minus CU, and Lees Ferry gets only the CU (export and import cancel). `div_1359_irrigation`
     was added to `diversions_filtered_filled_cfs.parquet` as a copy of the 223 record. The next
     `update_inputs.py` run downloads it under its own siteName. From WY1986 to WY2010 the two canals fall 40-120 cfs short of USBR's
     McPhee balance (Great Cut Dike jumps ~110 -> ~190 cfs in 2011); not resolved. Pre-change
     files are in the session scratchpad (`before_great_cut/`).
  7. **Blue River below Dillon and the UCRB outline** (2026-12-11): in `all_UCOL_basins.parquet`,
     09050700 was missing part of its watershed (11% of Blue River near Dillon, 09046600, lay outside
     it); unioned with 09046600, one 0.0007 km2 sliver hole filled (830 -> 866 km2). `UCOL.parquet`
     is now the union of all 284 sub-basin polygons (279,993 -> 280,090 km2) so every sub-basin lies
     inside it; the 09380000 (Lees Ferry) row in `all_UCOL_basins.parquet` got the same polygon. 09050700's
     `basin_irrigation_percentages.csv` and dist2stream rows still come from the old polygon.
  8. **Feeder canals into off-channel trigger reservoirs** (2026-12-14): irrigation -> intrabasin,
     delivery point at the reservoir: Jackson Gulch inlet canal (1035, `div_1035_intrabasin`, -> Jackson
     Gulch Reservoir 37.401860, -108.273420), Steinaker feeder canal (1215 -> Steinaker Reservoir
     40.514560, -109.532750) and BSW feeder pipe (1149 -> Big Sand Wash Reservoir; its existing
     dest_decLat/Long kept). As irrigation, the feeder water was added back, added again as the
     reservoir's storage gain, and 30-70% of it was subtracted as lagged return flow, though it sits
     in the reservoir (Mancos near Towaoc: feeder 6,200 af/yr vs storage gains 4,900 af/yr, r = 0.88).
     Now basins holding both ends drop the feeder and storage change carries the water. BSW is a real
     transfer: Duchesne at Duchesne / at Myton / above Uinta add it back as an export, Uinta at
     Randlett subtracts it as an import. Found from the master table `notes` column (Lopez et al.).
     Not changed: canals that only partly fill a reservoir (Canal C -> Big Sand Wash, Farnsworth ->
     Twin Pots, Cleveland -> Huntington, Ouray Park -> Bullock/Cottonwood) and reservoirs that are not
     triggers (Grass Valley, Lily Lands, Cone, Gurley, Summit, Webber). Duchesne Feeder Canal (1164) is
     13 km below Starvation and not its feeder (Knight Diversion 1187, already intrabasin, is).
     Caveat: Jackson Gulch releases go to fields with no recorded outlet canal, so the consumptive use
     of its stored water is no longer added back at the Mancos (Steinaker has its service canal 1216,
     Big Sand Wash its outlet canals). Column renamed by hand in `diversions_filtered_filled_cfs.parquet`
     and the `combined_diversion_*` files. Pre-change files in the session scratchpad
     (`before_feeders/`). **The N: copy of the master table lacks edits 1, 3, 6 (and point 1359) and 8.**
- **Required inputs not in the repo yet:** `pipeline/inputs/diversions/` needs
  `ucrb_diversion_master_table.csv` and the `nmose_`, `utdwr_`, `cuwcd_` and
  `wyseo_historical_data/` folders, copied from
  `N:\Research\Kampf\Private\KeenanW\CO_natural_streamflow\data\diversion\input`.
- **API keys come from environment variables:** `API_USGS_PAT`, `CDSS_API_KEY`,
  `DRI_EVAP_API_KEY`. Never hard-code keys.

## Status (end of 2026-10-22 session)
Done on `cc`: moved v1 folders into `scripts/v1/`; added this file; built the pipeline; switched
the app to parquet and relative paths. 2026-10-22: fixed the below-reservoir leave-one-out
validation, added the 5% share rule, validation CSVs and `plot_inflow_validation.py`
(stub-tested only; Q_NAT2/Q_NAT3 unchanged). Validation stays in-sample (see above).
2026-10-23: added `download_nhd.py` (Will has run it for Lee's Ferry) and `dist2stream.py`
(Earth Engine; later replaced by `irr_dist2stream.py` and removed).

**Next steps**
1. Will: copy the diversion inputs, set the API keys, and run `update_inputs.py` then
   `naturalize.py` locally. Fix whatever breaks: the downloads, spatial joins, parquet writing
   and the below-reservoir path haven't been run yet. Then compare the new parquets with the
   old CSVs and delete the CSVs.
2. Decide how to treat recent diversions. The USGS fill sets the end of a partly reported
   year to 0 (a fully missing year gets monthly means), so late-reporting sites show zero
   diversions for recent weeks, and natural flow equals observed flow there. The app should
   at least flag recent values as provisional.
3. Fix `shiny-app/ucol_natural/requirements.txt` (still the Shiny template; `shared.py` is
   a template leftover too).
4. Slim the timeseries data (drop columns the app never uses).
5. Add a nightly GitHub Action: keys in repo Secrets, outputs published to a Release asset or
   cloud storage, **not committed to git** (the repo history is already ~3 GB).
6. Deployment plan: archive a frozen dataset plus code on Zenodo/HydroShare (DOI) for the
   paper; host the app on Posit Connect Cloud.
7. **To do (paper):** write up the manual input changes (steps 1-8 under "MANUAL CHANGES TO
   INPUTS") in the supporting information: the Dolores Tunnel, South Canal and Great Cut Dike
   reclassified as exports with their delivery points, the extra Great Cut Dike irrigation point,
   the basin polygon fixes, Ridgway Reservoir, the Loutsenhizer Arroyo removal and the feeder canals into off-channel reservoirs (step 8), each with why.

**Known issues, kept as-is because changing them changes results (ask before changing):**
- (Fixed 2026-12-08) Muskingum routing calculated velocity from mean flow in cfs; it now uses
  cms as `v = a*Q^b` expects (travel times ~4.2x longer than before; volumes and frac_in
  essentially unchanged).
- (Fixed 2026-12-08) The old DEM-derived `dist_matrix.csv` (`scripts/v2/flow_routing.py`)
  routed the upper Dolores out of McPhee into McElmo Creek (filled DEM spills there): 966 km
  Dolores at Dolores -> Slick Rock. `spatial_data/dist_matrix.csv` is now built by
  `pipeline/nhd_dist_matrix.py --install` (NHD HR flowlines, downstream-directed, short
  dam-outlet pipelines as gap-closing bridges; NaN for pairs not on one flow path). Chinle Creek
  at Chinle (09379025) -> near Mexican Water has no NHD flow path and uses the 89.7 km straight
  line (`STRAIGHT_LINE_REACHES`). The DEM matrix is in git history.
- As in the USGS script, NMOSE sites are read from raw downloads, so their historical records
  are not merged in.
- Exposed API keys: a USGS key is in `scripts/v2/flow_routing.py` and
  `calibrate_return_flow.py`, and a DRI key is in `scripts/v2/evap.py`. They need rotating
  and removing.

## Data and paths
- Old scripts (`scripts/v2`) are Windows-first, run from the repo root, and read from
  `N:\Research\Kampf\...` (lab drive) and `G:\My Drive\natural_streamflow_colab` (LSTM).
  Don't "fix" those paths. New code uses `pathlib` relative to the file.
- Gage IDs are strings and must keep leading zeros (e.g. `'09010500'`); use `fix_gage_id`.
- Projected CRS for areas and spatial joins: EPSG:5070. The app uses EPSG:4326; the USGS
  diversion tables use 26912.
- Water year = Oct 1 – Sep 30. Data start 1979-10-01; output starts 1981.

## Timeseries columns
Unit suffix `_cms` / `_cfs` / `_mmd`. Key columns: `Q_cfs` (observed, gap-filled),
`Q_unfilled_cfs` (observed), `Q_CU_cfs` (total consumptive use), `<type>_cfs` per CU type
(irrigation, municipal, interbasin, industrial, hydropower, intrabasin, transbasin, evap),
`storage_change_cfs` (trigger-reservoir storage change added to Q_NAT2, + = filling),
`Q_NAT_cfs`, **`Q_NAT2_cfs` (main product; below reservoirs built from Muskingum-routed
inflows)**, `Q_NATUSBR_cfs`. `Q_NAT3_cfs` (routed version) was merged into `Q_NAT2_cfs` on
2026-10-28; the old CSVs still have it. The app depends on these names, so a rename must update `naturalize.py`
and `app.py`.

## Environment
- Will uses Windows, conda env `gis_env`, PyCharm.
- Cloud Claude sessions may be unable to install packages (PyPI blocked), so test
  non-spatial logic with stubs and leave full runs to Will.

## Working rules
- Make focused, minimal edits. Port logic faithfully, and flag any scientific changes
  rather than making them silently.
- Don't run full downloads or the full naturalization without asking.
- Work on the `cc` branch; `main` is the pre-Claude baseline (it has one later commit,
  `go`, with post-loop analysis in workflow.py that isn't on `cc`).
- Commit as Will (`wkeenan21`), with the Claude co-author trailer.

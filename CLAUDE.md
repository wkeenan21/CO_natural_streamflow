# CLAUDE.md

## Project goal
Build a dataset of **daily natural (naturalized) streamflow estimates for USGS gages in the
Upper Colorado River Basin (UCRB / "UCOL")**, plus a Shiny app that lets hydrologists and
non-specialists view and export that data. The app and dataset will accompany a journal
publication.

Not everything here is automated, and it shouldn't all be. One-off steps (basin delineation,
gage selection, irrigation mapping, distance matrix, reservoir lists) were run once and their
outputs are reused as static inputs. Only data that changes over time is automated.

**Updated once a year, on or after October 1 (2026-12-21, Will).** Data end at September 30 of the last complete
water year (`common.end_date()`), whatever day the scripts run; the current, incomplete water year is never
downloaded, processed or shown in the app. There is no daily or nightly update. WY2027 data (Oct-Dec 2026) were
deleted from the caches, outputs and `timeseries/` on 2026-12-21; the dataset covers WY1981-2026.

## Where the work lives
- **`shiny-app/ucol_natural/`**: the app and its data pipeline. **New work goes here.**
  - `app.py`: Shiny for Python (Express) app. ipyleaflet map (UCOL, gages, basins, diversions,
    reservoirs) and a Plotly hydrograph: observed (`Q_unfilled_*`), estimated natural
    (`Q_NAT2_*`), reservoir storage change as a solid black line (2026-12-18) (`storage_change_cfs`,
    `nat_method`; USBR natural flow is no longer drawn, 2026-12-15), stacked consumptive use; CSV download.
    A "Basin details" card below both panels reads `timeseries/basin_info.csv`: method "Water Balance"
    or "Routing" (with water-year counts when a basin uses both, `wy_routing` / `wy_water_balance`; no
    method caption or inflow-gage list since 2026-12-21); irrigation efficiency and distance only where irrigation is diverted.
    Consumptive use and storage change are drawn only on days with observed or natural flow (2026-12-21; Big Sandy
    showed CU alone); the plot subtitle warns when the displayed natural flow goes below zero.
    The "Adjust Parameters" button and `naturalize.recompute_irrigation` were removed 2026-12-22 (Will), as was the
    "Fit to USBR" item; app.py no longer imports the pipeline. When a gage is selected the map draws every reservoir the
    pipeline uses in its basin as a yellow point (2026-12-22, Will): the 83 with storage (`storage_reservoirs.csv`) and the
    13 GRanD reservoirs without (`unmonitored_reservoirs.csv`, written by naturalize.py; popup source "GRanD (no storage
    data)"). Diversion and reservoir popups (2026-12-21) show
    `official ID: official name` above our own name, from `spatial_data/site_names.csv` (`pipeline/site_names.py`, one-off;
    rerun after adding sites). The ID is the one the record is downloaded with (CDSS: the WDID, not the telemetry
    abbreviation). 79 Wyoming sites without an online record have no official ID and show our name only. The last line is
    the source agency. Runs in conda env `for_shiny`.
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
python shiny-app/ucol_natural/pipeline/update_inputs.py   # once a year, on or after Oct 1: download/refresh inputs
python shiny-app/ucol_natural/pipeline/naturalize.py      # build timeseries/<gage>.parquet
```
- `common.py`: all paths and shared helpers (`fix_gage_id`, `fill_discharge_data`,
  `merge_window`). Paths are relative to the file, so scripts run from any folder.
- `update_inputs.py`: USGS streamflow (pygeohydro NWIS, falling back to dataretrieval
  waterdata), diversions (`diversions.py`), DRI reservoir evap. Each is cached in
  `pipeline/data/` (gitignored). After the first full run, only a recent window is
  re-downloaded and merged in (`C.LOOKBACK_DAYS`, 730 d for streamflow, diversions and evap, so an annual run
  picks up USGS approvals and late diversion records). If a site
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
  median (raw maxima are spiky). **QC (`qc_storage`, reworked 2026-12-15):** CDSS partial days
  (dropped at download); outside [0, 1.05 cap]; water years stuck at 0; zero dropouts (runs of exact
  0 entered straight from > 10% cap, e.g. Williams Fork May-Sep 2010); **USBR sites use USBR's
  published delta storage** (HydroData datatype 47, `C.STORAGE_DS_PATH`, `apply_delta_storage`) for
  the day-to-day change where it exists: it equals the storage difference except at level shifts
  USBR removed (Navajo 2021-10-01: storage -47,500 af, delta storage -519 af); 34 of 42 USBR
  reservoirs have it (not the C-BT / east-slope 100xxx ids: Dillon, Green Mountain, Ruedi, Williams
  Fork, Homestake, Shadow Mountain, Willow Creek); **excursions** (`drop_excursions`): a jump between
  readings, measured from the local rate (31-reading centered median jump), beyond the 97.5th
  percentile of the site's own jumps (`EXC_QUANTILE`; 0.99 missed Upper Blue's spikes, 0.95 removed
  real Yamcolo wiggles), that returns (opposite, 0.5-2x) within 60 days with storage held at the
  offset in between (plateau test, from the day the step completes); consecutive same-sign jumps
  merged; two passes; **level shifts** (`remove_level_shifts`): a one-day step with no return,
  > 10x that threshold and > 10% cap, taken out by shifting later storage (70 at 33 reservoirs, e.g.
  Strawberry 1985-05-17 +318,926 af where the pools joined, Big Sandy 2001, Rifle Gap 2001-02).
  **Dropped 2026-12-15:** the Hampel filter (31-day median, 5 MAD / 2-5% cap): it missed multi-day
  bumps (they raise their own threshold; Yamcolo Jan 2024), deleted real fast drawdowns next to gaps
  (its window turns one-sided; Upper Blue emptying 782 -> 0 af in Oct-Nov 2023) and trimmed real short
  swings; and capacity-based excursions (> 15% cap), which missed most spikes.
  `storage.storage_change_cfs`: QC'd storage, **every gap inside the record linearly interpolated**, daily
  difference, no smoothing. **Strict excursions (2026-12-17, Will):** `EXC_QUANTILE` 0.95, `EXC_MAX_DAYS`
  15 (removes the Yamcolo winter excursions above Stagecoach; 3 left some; 90 removed 63,616
  reservoir-days, much of it plausibly real; 15 removes 23,457),
  return 1/3-3x (`EXC_RETURN_RATIO`), plateau 0.33-2x on 70% (`EXC_PLATEAU`); level shifts keep 0.975
  (`LEVEL_SHIFT_QUANTILE`). Most removed: Crystal 1,129, Morrow Point 735, Currant Creek 696.
  Level shifts now skip a step that comes back by half within `EXC_MAX_DAYS` or undoes one in the
  `EXC_MAX_DAYS` before it (left to the excursion test; shifting one side of a spike left a permanent
  offset, Yamcolo 2020-03), and blank (not shift) a step that comes back within
  `LEVEL_RETURN_READINGS` (5) readings across a gap (a dropout before a gap: shifting it kept the
  recovery as a fake gain, Yamcolo WY2002 / WY2010 ramps of ~50 cfs).
  **Order changed 2026-12-17: level shifts are removed before excursions**, so the excursion test only
  blanks days, which are interpolated: the net storage change is unchanged at every reservoir (checked;
  with excursions first, blanking changed which level shifts were found and left one side of paired
  steps). **USBR delta storage values > `DS_MAX_CAP_FRAC` (0.25) x capacity in a day are ignored**
  (errors on days without storage: Crawford 2009-01 +1,118,475 and +16,067,428 af; Fruitgrowers, Rifle
  Gap, Jackson Gulch). **Hand-made bad periods (`storage.BAD_PERIODS`, 2026-12-17, Will)** are blanked
  before any other QC: Cascade Reservoir (Electra Lake) 2015-11-13..2019-02-08 (record returns from a gap
  17,188 af lower, flat ~4,300-4,900 af with no spring fill 2016-18, jumps back +12,759 af in two February
  days; no release seen at the Animas: Durango - Tall Timber 75 cfs vs 77 median; the level-shift test
  only sees consecutive-day steps, so the drop across the gap gave Animas at Durango Q_NAT2 down to
  -128 cfs on 22 days); Steamboat Lake 2020-10-07..2021-05-22 (22,196 -> 14,655 af across a 17-day gap,
  +7,795 af back on 2021-05-22/23, which the level-shift test removed; Elk nr Milner stayed 76-84 cfs).
  **Hand-made known level shifts (`storage.KNOWN_LEVEL_SHIFTS`, 2026-12-17, Will):**
  steps across gaps (the level-shift test only sees consecutive days); the step, less the local rate over the
  gap, is taken out of every earlier reading so current values stay. New Fork Lake 2013-11-19 (13,105 af on
  11-15 -> 6,819 af after a 3-day gap; New Fork River nr Big Piney stayed 310-365 cfs, a release would add
  ~790 cfs; Green River nr La Barge Q_NAT2 went to -260 cfs). A general test over 2-7 day gaps would flag
  35 steps at 19 reservoirs, some likely errors (Williams Fork +78,388 af 2018-05-16, Homestake +42,659 af
  2008-08-26, Joes Valley -47,952/+46,962 af 1984-09) and some likely real (Paonia May fills 1983-85):
  not adopted, candidates for this list. Known, not changed: level-shift removal still drives QC'd storage below 0 or
  above 1.1x capacity at ~18 reservoirs (Big Sand Wash -8,144 af, Crawford, Silver Jack; Homestake to
  90,515 af from its 2008 zero dropouts, Rifle Gap sustained 2000-02 steps); storage change is
  unaffected by an offset but some removed steps may be real.
  **Routed to each gage (2026-12-17, Will; `naturalize.ROUTE_STORAGE`, `route_storage_change`):** each
  trigger reservoir's storage change is Muskingum-routed (hourly, x = 0.2) over its NHD flow path to the
  gage (`spatial_data/reservoir_gage_dist.csv`, `nhd_dist_matrix.py --reservoirs`; 12 reservoirs whose
  centerline piece drains nowhere, e.g. off-channel ones and Navajo/McPhee/Taylor Park, snap to the
  nearest flowline that reaches their basin gage). **One travel time per reservoir-gage pair
  (2026-12-29, Will; in production):** K = L / v, v = 0.5 Q^0.4 (cms), Q = the gage's median
  observed flow. Before, high- and low-flow days had their own K and storage change spiked for a day at each switch.
  Test, 110 gages: day-to-day jumps > 20% of natural flow 23,132 -> 16,441 (on switch days 3,520 -> 353); negative
  water-balance days 9,836 -> 9,961 (Price at Woodside +141), negative volume 21,427 -> 19,352 af/yr; median K 1.5 d
  (was 1.6 low / 1.0 high). Reservoirs
  < `DS_ROUTE_MIN_KM` (5 km) from the gage are not routed (Willow Creek below Willow Creek Reservoir).
  **Noise smoothing (`smooth_small_changes`, 2026-12-17, Will), mass-conserving:** a quiet day is one
  whose storage change is within 5% of the reservoir's 0.95 quantile of |dS| of its own 7-day centered
  mean (noise around a trend, not around 0: winter dS is a steady drawdown / fill, Granby -500 cfs,
  Ruedi -30, Vallecito +50-130, so a |dS| < 5% trigger missed nearly all January days). Each quiet day
  not yet in a block starts one (the run of quiet consecutive days within +-3 days), set to its mean;
  blocks never merge (<= 7 days; merged blocks chained to 100-5,100 days) and stop at days off their
  trend, so release changes are kept. Volume unchanged exactly. Winter mean |day-to-day change|:
  Ruedi 8.5 -> 4.1 cfs, Granby 78 -> 55, Vallecito 25 -> 18, median reservoir 4.8 -> 4.0; summer
  12.3 -> 12.1. Shadow Mountain unchanged (its threshold is 3 cfs and its +-25-125 cfs spikes are all
  off-trend). Tried first and not adopted: |dS| < 5% replaced by the mean of nearby small days (not
  mass-conserving, up to 1,121 af); merged blocks; spreading each small day over +-3 days (no effect).
  Test figure: session scratchpad `trend_ds_winter.png`.
  **Replaced 2026-12-18 (Will) by the resolution filter** (`naturalize.ds_resolution_filter`,
  `storage_resolution_cfs`; `smooth_small_changes` deleted): storage records move in fixed level steps, so each
  reservoir's resolution q = 5th percentile of its non-zero |daily change| (af, since 2010; Powell 804 cfs, Granby 36,
  Shadow Mountain 6.7, Stateline 1.5). Deviations of dS from its 15-day running median beyond 3q (rises and drops) for
  >= 2 days are kept daily (extended while the deviation keeps its sign); the rest is a 15-day running mean (volume
  conserving; edge drift only, Powell 1,640 af over the record). Runs after qc_storage, interpolation and
  (since 2026-12-29) adding evaporation, before routing. Prototype at 4 gages (`scripts/v3/ds_resolution_filter.py`, `plots/QC/ds_resolution_filter*`):
  winter day-to-day change of water-balance Q_NAT2 Granby 40 -> 28 cfs, Lees Ferry 1,787 -> 1,058, Price at Woodside
  12.9 -> 8.5, East Fork Smiths Fork 1.2 -> 0.7 (Stateline's real swings kept). Tested and not adopted: the filter on
  raw storage instead of qc_storage (level shifts and dropouts are hundreds of q, so it keeps them: Lees Ferry negative
  volume 1,115 -> 8,300 af/yr); dropping the hybrid's leftover filter once dS is filtered (Lees Ferry routed-day
  roughness 856 -> 1,399 cfs, the leftover carries flow, diversion and routing-timing noise too). Known: ~10 small
  reservoirs report storage so finely that q ~ 0 and nothing is filtered (M&S, Midview, Lapoint, Overland).
  Pre-change outputs in `pipeline/data/prod_before_dsfilter/`.
  Production (2026-12-17): negative days 31,535 -> 31,494 (106 gages), means within -0.02..+0.05%;
  winter |day-to-day change| of Q_NAT2: Fryingpan nr Ruedi 7.3 -> 3.8 cfs, Colorado nr Granby 52 -> 41,
  Los Pinos at La Boca 22.8 -> 21.5. Pre-change outputs in `prod_before_trend/`. 711 pairs, median K
  1.6 d low / 1.0 d high (ratio ~1.7: v ~ Q^0.4 damps the flow difference). `storage_change_cfs` is
  the routed sum, `storage_change_raw_cfs` the same-day sum, `storage_routing` in nat_results.csv
  (reservoir:km:K low/high). Coverage (water years >= 80% present, `storage_present`, used by the
  NaN-year rule and `median_annual_swing`) still counts gaps only up to 200 days Oct-Apr / 30 days
  May-Sep (CDSS telemetry is off in winter), so long gaps still mark years missing.
  `median_annual_swing`: median water-year max - min storage, naturalize.py's reservoir-size test.
  Tests behind these choices (Navajo, Upper Blue, Yamcolo, 2026-12-15): `plots/QC/`.
  **Temporarily off (2026-12-16, Will, to troubleshoot with the actual dS in the app):** the
  excursion test (`storage.DROP_EXCURSIONS = False`; back on, strict, 2026-12-17) and the negative-day block smoothing of storage
  change and paired transfers (`naturalize.NEG_SMOOTHING = False`). Range, stuck-zero, zero-dropout,
  USBR delta storage, level shifts, linear interpolation and the fixed 7-day mean of the four
  `SMOOTH_DIVERSIONS` still run. Outputs from that setting: negative days 28,518 -> 33,502; Strawberry at Pinnacles 3,115 -> 5,194,
  Homestake Creek at Gold Park mean +9%. **Production since 2026-12-17:** strict 3-day excursions (level
  shifts first) + routed storage change: negative days (Q_NAT2 < 0, `plot_negative_flow.py`) 33,835 ->
  32,115 at 111 gages (was 114); means -0.8..+0.8%; day-to-day roughness Strawberry at Pinnacles
  164 -> 78 cfs, Price at Woodside 58 -> 34; negative days Price at Woodside 2,323 -> 1,903, La Boca
  631 -> 544, Bedrock 640 -> 556. Pre-change outputs in the session scratchpad (`prod_before_dsroute/`).
  Then (promoted 2026-12-17) 15-day excursions, the level-shift exceptions, no routing < 5 km and the
  small-change smoothing: 31,535 negative days at 106 gages; Yampa above Stagecoach 90 -> 41.
  Pre-change outputs in `prod_before_dsroute2/`. **K / x calibration tested at Price at Woodside
  (Scofield, 196 km) and not adopted:** release events (7-day release change > 90th percentile, 124
  events; 56 outside Apr-Jun) give correlations < 0.14 between routed release and high-passed Woodside
  flow at any K 0.25-20 d / x 0-0.49, ~0 on validation years (the Price valley ditches take most
  releases); the pure-lag correlation peaks at ~6 days, near the low-flow K (6.7 d). Doubling both K
  cuts negative days 1,659 -> 1,525 (x 0.4) but raises negative volume 3,937 -> 4,855 af/yr: the Jul-Oct
  negatives there are a volume imbalance (release vs recorded diversions), not timing.
  Routing dS to the gage tested at 09127000 (30 km) and 09224700 (~200 km, WY2013-18): neither
  reduced negative days (`plots/QC/routed_dS_*.pdf`).
  **Wyoming lakes (2026-12-14, hand-added rows, not from `--build-sites`, which would drop them):**
  New Fork Lake, Viva Naughton, Boulder, Fremont and Willow lakes (WY SEO; records start 2011-11,
  2012-10, 2016-04, 2018-10, 2019-09). Points are the WY SEO stations (= NID dams within ~200 m);
  `nhd_dist_m` is 1.7-15 km because the NHD reservoir layer lacks these natural lakes. Their basins
  are NaN before the records start where the lakes swing >= 5% of flow (New Fork nr Big Piney,
  Blacks Fork nr Little America). No other WY/NM source found: NRCS AWDB has High Savery (monthly)
  and Viva Naughton (daily 2013-17 only); NM reservoirs besides Navajo are off-channel or small BIA.
- **Storage timing (2026-12-29, Will; `naturalize.center_storage_change`, `DAILY_MEAN_SOURCES`):** USBR's daily storage is
  the reading at ~midnight at the end of the day (18 of 22 dams checked against CDSS sub-daily telemetry; Rifle Gap looks
  like a daily mean, Dillon ~7:00 the next day; not changed). CDSS and Utah publish daily means, so their storage change
  ran ~12 h behind the gages (USGS daily flow is midnight to midnight standard time, checked at 09041400). For CDSS, Utah
  and WY SEO each day's storage change is now the average of today's and tomorrow's, over the whole record, after QC
  (averaging storage before QC mixed -9999 codes and dropouts into good days) and before evaporation. WY SEO is assumed
  to be a daily mean, over a UTC day (so ~7 h of lag may remain; not confirmed, server unreachable). Midnight readings
  were tested and not adopted: too little of the record has them. Wolford (Apr-Nov 2019-26), day-to-day change of
  natural flow on release-change days: 36.7 cfs before, 25.1 averaged, ~28 with midnight readings
  (`plots/QC/storage_timing_wolford.pdf`). In production.
- **Excursion jumps last at most 3 days (2026-12-29, Will; `storage.EXC_MAX_STEP`):** a sensor error jumps to a wrong level
  within 3 days, stays there, then jumps back. Before, several days of fast snowmelt filling counted as one jump and real
  filling was blanked (Wolford 2020-05-10..25). Days blanked 23,140 -> 15,565 (Apr-Jun 14,946 -> 8,284). 4 days blanks
  Wolford 2020 again; 2 days lets more errors through; a size cutoff (4% of capacity) worked better but was dropped for
  simplicity. Added to `BAD_PERIODS`: Vega 2004-04-18 and 2004-05-05..06, Wolford 2003-06-22..26. Then, in
  the second rerun below: Homestake 2008-03-27..04-19 and
  2012-03-03..29 (Eagle below Gypsum -3,336 cfs, Dotsero -1,583), Groundhog 2012-11-26..12-25, Yamcolo 2012-07-24..09-03,
  Upper Blue 1994-09-14..30. Jump thresholds come from the whole record, so these also change a few other days at the same
  reservoirs. `storage.REAL_STEPS` keeps Upper Blue's real drop of 1997-06-13/14, which the level-shift test then half removed. Known errors still missed: some small Oaks Park and Currant Creek days.
  **Production rerun 2026-12-29** (evaporation order, storage timing, 3-day limit): negative days 29,992 -> 29,832, means
  within -0.05..+0.38% on shared days, 686 days gained (WY1981 below Moon Lake), Lees Ferry NSE 0.9785 -> 0.9788.
  Figure of the steps:
  `scripts/v3/plot_storage_cleaning.py` -> `plots/storage_cleaning_steps.pdf` (Groundhog -> Dolores at Dolores, WY2026).
  **Second production rerun 2026-12-29** (five more bad periods, one routing travel time, `REAL_STEPS`): negative days
  29,832 -> 29,507, negative volume 47,755 -> 42,314 af/yr, means within -0.63..+0.15%, methods and coverage unchanged,
  USBR fit unchanged (Lees Ferry NSE 0.9788). Eagle below Gypsum minimum -3,336 -> -76 cfs, Dotsero -1,583 -> -124.
  Worse: Price at Woodside +144 negative days, Oaks Park 2023-09-09 -319 -> -423 cfs.
  **Third rerun 2026-12-29:**
  Homestake 2008-07-23..08-25 added to `BAD_PERIODS`. It read 0.05 af (not exactly 0, so `drop_zero_dropouts` skipped it);
  the drop was removed as a level shift, but the return came after an out-of-range day (109,389 af), and that test only sees
  consecutive days, so +42,659 af was kept: a false flood of up to ~10,000 cfs on 2008-08-25..28 from Homestake Creek to Lees
  Ferry in every earlier version (14 gages; Homestake Creek WY2008 mean 143 -> 84 cfs). Nothing else changed.
  Outputs from before these reruns are only in git (`eede9e1`, timeseries/). Not done: count readings < 1 af as zero in `drop_zero_dropouts`
  (would also affect M&S Reservoir 2025-02). Also doubtful: Vega 2008-05-23 +8,656 af.
- **Adams Tunnel gaps filled from its flow stations (2026-12-22, Will; `diversions.GAP_FILL_STATIONS`,
  `fill_from_stations`):** days CDSS's diversion record (WDID 5104634) lacks are taken from CDSS surface-water stations
  ADATUNCO (USBR), then ADANETCO (DWR); reported diversions are never replaced. r 0.995, median difference 0.2 cfs on
  16,185 shared days; all 781 missing days filled (780 + 1), so the rule in the next bullet now blanks none.
  Production rerun 2026-12-22 (with the no-fallback rule and the mean <= 0 fix below): 12,595 gage-days lost, 3,296 gained
  (Windy Gap +751, Kremmling and Dotsero +711, Granby +543), means within 0.15%. Most lost: North Fork Gunnison below
  Paonia 4,095, Lake Fork below Moon Lake 2,623, Dolores nr Slick Rock 1,474, Blacks Fork nr Millburne 1,453. Only the
  Adams column was changed in the diversion tables: reprocessing every record from the cached downloads shifts many
  others slightly (total <= ~0.1% in most years, 0.5% in 2026; cause not confirmed), so expect that at the next
  annual update. Pre-change files in `pipeline/data/prod_before_nofallback/`.
- **Unreported diversion days = unknown natural flow (2026-12-17, Will; `naturalize.GAP_MISSING_DIVERSIONS`,
  `load_diversion_gap_days`):** for the listed records, days with no value in the raw download (WY1980 to today)
  make Q_NAT / Q_NAT2 NaN in every basin holding the site (`diversion_gap_days` in nat_results.csv), instead of
  the gap fill's 0. Adams Tunnel (div_0078, 859 days): 2002-11-01..2003-10-31, 1987-09-13..10-12, Mar-Apr 1990,
  Nov 2019, after 2025-10-31. Read as 0 it gave Granby / Windy Gap Q_NAT2 down to -455 cfs for 135 days in
  Nov 2002 - Mar 2003 (Granby drew down ~90,000 af), and Nov 2025 - Jan 2026, through Kremmling and Dotsero.
  Reported zeros (Dec 2006, Nov 1990) are kept. Found with the negative-event search (session scratchpad
  `neg_events.py` / `neg_events2.py`; tables `pipeline/data/plots/negative_events*.csv`,
  `negative_volume_by_gage.csv`: events in months where the gage goes negative in <= 25% of years, >= 3 days,
  >= 50 af; 128 of 279 had a diversion record far below its usual level).
- `donor_reservoir_evap.py` (2026-12-17, Will; donor method tested and **not adopted**; its depth download, polygon areas
  and SRTM elevations are used by `elev_curve_evap.py`): evaporation for the 45 trigger
  reservoirs without DRI = daily DRI gross depth (`E_hs`, mm; `--download` gets it with daily `area_m2` into
  `pipeline/data/evap/depth/`; E_volume = E_hs x area_m2) of one donor DRI reservoir x the target's NHD area (largest
  reservoir polygon within 1 km, else NHDWaterbody within 1.5 km, else / when < 1/3 of it an area-capacity fit).
  Donor = min sqrt((dz/100 m)^2 + (dlog10 area/0.5)^2); target elevation = SRTM median over the polygon (Earth Engine;
  SRTM is 36 m below DRI's ELEV_M at DRI reservoirs). Leave-one-out over the 38 DRI reservoirs (`donor_loo*.csv`,
  `plots/donor_evap_loo.pdf`): median daily NSE 0.62, monthly 0.71, |error in mean annual volume| 8.7% (p90 18.5%),
  17.7% with NHD instead of DRI area; elevation only 0.57 / 0.67 / 6.6%, area only 0.52 / 0.62 / 8.7%. Fails where the
  seasonal shape differs (Nighthorse <- Big Sandy monthly NSE -1.5, Taylor Park <- Shadow Mountain -0.85). DRI depths
  are 849-1,302 mm/yr everywhere; the earlier "impossible" depths came from dividing E_volume by the wrong area.
  `plots/dri_evap_doy.pdf`: day-of-water-year curves per DRI reservoir (3-harmonic fit, median R2 0.71 daily / 0.92
  monthly; annual total -22 mm/yr per 100 m elevation, r -0.78).
- `grand_storage.py` (2026-12-21, Will; exploratory, not used by naturalize.py): reservoir storage per basin from GRanD,
  independent of our storage records, to choose a regulation threshold. Dams from Global Dam Watch v1.0 on Earth Engine
  (GRAND_ID > 0 = GRanD; 62 GRanD dams in UCOL) -> `spatial_data/grand_dams_ucol.parquet`; per basin GRanD capacity /
  mean annual Q_NAT2 (`grand_dor_pct`), the same for our trigger reservoirs and for all GDW dams
  -> `spatial_data/basin_grand_storage.csv`. HydroATLAS `dor_pc_pva` (in attributes/) was rejected: GRanD-only, and
  as extracted it gives tributary gages mainstem storage (Roan Creek 1,483 Mm3) and 0 below dams (Taylor Park, Dillon).
  49 GRanD dams match a trigger reservoir within 3 km (median capacity ratio 0.98); 13 have no storage record in any
  of our sources, untracked >= 5% of flow at 12 basins (Stagecoach 62.5% at Yampa below Stagecoach, Narraguinnep at
  McElmo Creek, Elkhead Creek, Johnson at Fremont nr Bicknell, Bottle Hollow at Uinta at Randlett, Onion Valley/Gould
  at Smith Fork nr Lazear). GRanD lacks Ridgway, Wolford Mountain, Crystal and Currant Creek.
- `elev_curve_evap.py` (2026-12-17, Will; **in production**: `naturalize.EVAP_CURVE`, run by `update_inputs.py` evap
  after `donor_reservoir_evap.download_depth` (DRI E_hs + area_m2 to `data/evap/depth/`, 30-day window after the first run);
  `--loo` reruns the test and figure): evaporation for the 41 trigger reservoirs without DRI (natural lakes Fremont, Willow,
  Boulder, New Fork excluded: `EVAP_CURVE_SKIP`; their evaporation would happen without the dam), added to storage change
  like DRI. The method: a
  3-harmonic day-of-water-year curve of DRI E_hs whose 7 coefficients are each linear in elevation (fitted over the DRI
  reservoirs), plus the daily anomaly (E - own curve) of the nearest DRI reservoir by distance, floored at 0, x the
  target's NHD area -> `elev_curve_evap_cfs.parquet`, `elev_curve_targets.csv`. Leave-one-out (`elev_curve_loo*.csv`,
  `plots/elev_curve_evap_loo.pdf`), medians: daily NSE 0.72, monthly 0.70, |mean annual volume error| 5.2% (p90 12.5%),
  single water year 7.2%, no reservoir with monthly NSE < 0 (worst Powell 0.25); curve alone 0.53 / 0.67 / 5.3%;
  normalized mean shape x elevation total 0.54 / 0.65 / 5.3%; donor 0.62 / 0.71 / 8.7% with two failures. With NHD
  area the annual error is ~18-20% for every method (area dominates). 11 targets lie above the highest DRI reservoir
  (Stateline, 2,817 m; Upper Blue 3,567 m), so their curves are extrapolated.
  Production (2026-12-17): 107,900 af/yr over the 45 (41 used); means -0.03..+9.5% (76 gages > 0.1%): San Rafael nr Castle
  Dale +9.5%, Muddy Cr below Wolford +7.4%, Granby +6.3% (evaporation 7.8 -> 39.1 cfs), Lees Ferry +0.5%; negative days
  23,075 -> 21,691 (Muddy below Wolford 1,125 -> 507, Granby 313 -> 135). Pre-change outputs in `prod_before_curve/`.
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
    **Storage-change smoothing (2026-12-15):** storage change is used daily and unsmoothed, except at
    each reservoir's **nearest downstream gage** (smallest basin containing it among gages with flow,
    not `NO_NATURAL_FLOW`; `storage_qc_gages`): where the water balance there is <= 0, each run of
    such days starts a block to `NEG_SMOOTH_DAYS` (7) - 1 days after its end (overlapping blocks
    merge) and that reservoir's storage change is set to the block mean, so its volume is unchanged
    (`negative_blocks`, `block_mean`). The smoothed series is stored back and every larger basin uses
    it as is (QC once per reservoir, not per gage). Raw sum in `storage_change_raw_cfs`;
    `storage_qc_reservoirs`, `storage_neg_days_smoothed`, `storage_days_changed`,
    `neg_days_after_smoothing` in nat_results.csv. Transfers no longer get a blanket mean; those taken
    out of a trigger reservoir are block-smoothed with it on the same days (manual change 9).
    First run: 29,442 negative days at 57 QC gages smoothed (56,072 days changed), 24,700 still <= 0
    (long deficits: the 7-day block only fixes short spikes); vs the 15-day-mean run: means within
    -3.9..+1.4% (median 0), USBR monthly KGE unchanged (max |change| 0.02), negative days 29,457 ->
    31,056, negative volume 140,685 -> 212,195 af/yr, day-to-day roughness > 1.5x at 34 gages
    (positive-day storage noise now passes: Taylor Park, Scofield, Granby / Windy Gap where Adams
    Tunnel and Windy Gap pumping are unsmoothed; Vallecito noise gives new negatives at Los Pinos at La
    Boca and, routed, at San Juan at Bloomfield / Bolack 2019-25).
    History: 30-day storage mean everywhere until 2026-12-14; then 15-day storage + transfers in
    transfer basins; then 15-day storage everywhere with transfers alike (blocky operator-set
    transfer records only cancel the releases feeding them at a common timescale). Tested and not
    adopted: routing dam releases to the gage (09237450, 09368000: travel ~1 day at Shiprock from
    measured releases; calibrating K on storage change only measures noise smoothing); a QC that
    removed storage steps > 10x the local change not corroborated by outflow within 5 days
    (2026-12-14, removed ~2,000 days, including real releases).
    `plot_water_balance.py --gages ...` plots every water-balance term per gage
    (`pipeline/data/plots/water_balance_terms.pdf`; `--data-dir` for an `--out-dir` run).
    Monitored reservoirs (naturalize.py; older notes here say "trigger reservoirs", dropped 2026-12-22, Will) =
    `storage_reservoirs.csv` points inside the basin. **DRI evaporation is part of storage change since 2026-12-17
    (Will, `load_storage_evap`)**: each DRI reservoir's daily evaporation (cfs) is added to its nearest monitored
    reservoir's storage change (all 38
    match by name) before the resolution filter and routing (order swapped 2026-12-29, Will: it was added after the
    filter, which put unsmoothed daily evaporation back in; May-Oct day-to-day change of storage change -2.7% over 71
    reservoirs, volume unchanged), so a drawdown that is only evaporation
    nets to ~0 and evaporation is routed with the reservoir. `storage_change_cfs` includes it; same-day
    sum in `evap_in_storage_cfs`, reservoirs in `evap_reservoirs` (nat_results.csv); app timeseries `evap_cfs` =
    -evap_in_storage_cfs, display only (yellow consumptive-use band since 2026-12-17; not in Q_CU_cfs, not subtracted
    again). Triggers without DRI get the elevation curve (`EVAP_CURVE`, see `elev_curve_evap.py`). The old method was removed from the code 2026-12-22: each water year's DRI total spread over its days by the day's share of that
    year's natural flow (`evap_cfs`). Test (4 gages): same evaporation volume, mean Q_NAT2 unchanged,
    negative days Taylor below Taylor Park 18 -> 12, Fryingpan nr Ruedi 17 -> 16. Old bug removed with it: a water year's
    whole evaporation was spread over only the days with flow (Price nr Scofield WY2024 95.8 -> 50.9 cfs).
    **Production 2026-12-17** (this + winter forward fill + Chaco no fill + Cascade bad period + manual
    change 12): negative days 31,494 -> 27,748, gages with negatives 106 -> 101; Strawberry nr Duchesne
    3,122 -> 1,915, Pinnacles 4,921 -> 4,068, Price at Woodside 1,876 -> 1,456, La Boca 529 -> 272, Animas
    at Durango 22 -> 0; rises: Little Snake nr Dixon 370 -> 666 (forward fill holds 2-3 cfs drought fall
    flow in WY1990/92 against ~8 cfs lagged return flow; linear ramped to the 300-400 cfs spring readings),
    Muddy Cr above Antelope 11 -> 31. Chaco Wash mean 8.5 -> 17.2 cfs (mean of measured days only).
    Pre-change outputs in the session scratchpad `prod_before_evap/`.
  - **Routing** is tried in every basin-year that holds a reservoir (2026-12-22, Will), monitored or GRanD without a
    storage record, from the water year after its dam was built, unless the unmonitored-capacity rule makes the year NaN.
    Natural lakes count here. The water balance is used where there is no inflow set (no inflow gage with good data, or
    < 33% of the area gaged) or the set's frac_in <= 0.75. frac_in is one value per inflow set, not per year; a gage
    switches method between years only when its inflow set changes (44 switches; 31 before). Replaced: median annual
    swing >= 5% of flow, or "below" + "reservoir" in the name (`storage_swing_pct` is still in nat_results.csv,
    diagnostic only). Effect: routed basin-years 1,539 -> 1,884, 13 gages newly route, NaN years unchanged (796), means
    within 0.03%, USBR fit unchanged, peaks slightly lower at small-storage gages (San Miguel, Maybell: ~-3%).
    Pre-change outputs in `pipeline/data/prod_before_routing_rule/`; sensitivity runs and figures were not redone.
    Q_NAT2 = sum of Muskingum-routed inflow Q_NAT2 / frac_in,
    so each inflow carries its own basin's Glover lag. **frac_in = Σ inflow Q_NAT2 / Σ outlet
    water balance** (`nat2_water_balance_unclipped_cfs`; when there was a floor at 0 it added
    ~22% at Uncompahgre at Delta, where lagged return flow exceeds winter flow) over the overlap days (>= 3 good water years, `MIN_INFLOW_YEARS`; was 10),
    inflow set covering >= 33% of the area, used when frac_in > 0.75 (`FRAC_IN_MIN`; was 0.5).
    Otherwise the shortest-record gage is dropped and the set reselected. frac_in > 1 is allowed
    (riparian ET, channel losses, unaccounted CU).
  - **Hybrid routing (in production since 2026-12-18, Will; `naturalize.hybrid_local_filter`; no switch, the scaled-only path was removed 2026-12-18):** on routed
    water years Q_NAT2 = G + filtered leftover instead of G / frac_in. G = Σ Muskingum-routed inflow Q_NAT2
    (unscaled); leftover = `nat2_water_balance_unclipped_cfs` − G (the ungaged area's inflow + noise);
    `hybrid_local_filter`: sigma = robust SD of the leftover's day-to-day changes per calendar month;
    rises >= 3 sigma (`HYBRID_K`) above its 31-day running median (`HYBRID_WIN`) for >= 2 days are events,
    kept daily (extended to where they meet the median); everything else, dips included, is a 31-day
    running mean (volume conserving). **Water balance missing (no flow at the outlet gage, unreported
    diversion) -> NaN (2026-12-22, Will; was the frac_in-scaled value, 17,393 days at 31 gages).** Smallest basin first, so
    routed inflows are themselves hybrid. frac_in still picks the routed years (> 0.75). Extra columns in naturalized_full:
    `Q_NAT2_scaled_cfs` (old routing, also in timeseries/, not drawn in the app),
    `G_routed_inflow_cfs`, `local_inflow_raw_cfs`, `local_inflow_cfs`, `local_inflow_event`;
    nat_results: `routing_mode`, `hybrid_event_days`, `hybrid_neg_days`, `scaled_neg_days`,
    `routed_days_no_water_balance` (NaN days; replaced `hybrid_fallback_days` 2026-12-22); basin_info: `routing_mode` (app method label "Upstream natural flow, routed,
    plus local inflow"). Why: frac_in scaling gave the ungaged area the gaged headwaters' seasonal shape
    (Greendale: routing 650 cfs below USBR in Mar-Apr, water balance within 60) and missed storms and early
    melt below the inflow gages (Lees Ferry Oct 2010, Blacks Fork above Smiths Fork Apr 2019). Accepted cost:
    negative natural flow where the leftover is negative for months (Uncompahgre at Delta dry years,
    Blacks Fork above Smiths Fork, Blue below Dillon WY1989-93); dips are always smoothed, so inflow peaks
    that the outlet doesn't see are kept (Blacks Fork WY2019 peak ~1,930 vs water balance ~1,200 cfs).
    Prototype, tests and figures: `scripts/v3/hybrid_local_inflow.py` (leave-one-out,
    `plots/hybrid_loo_validation.pdf`), `plot_hybrid_method.py`, `plot_hybrid_components.py`,
    `routing_vs_waterbalance_hydrographs.py --methods`. Pre-hybrid outputs in `pipeline/data/prod_before_hybrid/`.
  - **Unmonitored-capacity rule (2026-12-21, Will; `UNMONITORED_MAX_PCT` = 10):** any water year, routed or not
    (the hybrid leftover carries missing storage change), is NaN when the capacity of reservoirs without storage
    data that year is >= 10% of the basin's mean annual natural flow (record mean of the water balance, before
    NaN). Unmonitored = monitored reservoirs without storage that year (< 80% of days, `STORAGE_YEAR_MIN_FRAC`;
    before McPhee, Ridgway and Lake Nighthorse first filled they count as present, `FIRST_FILL`) + the 13 GRanD
    reservoirs with no storage record in any source (`load_unmonitored_reservoirs`: GRanD dams in
    `grand_dams_ucol.parquet` > 3 km from every monitored reservoir; Stagecoach, Narraguinnep, Elkhead Creek,
    Johnson, Kenney/Taylor Draw, Gould, Gurley, Pelican Lake, Long Park, Recapture Creek, Texasgulf Tailings,
    Williams Creek, Bottle Hollow), from the water year after GRanD's YEAR_DAM, at GRanD capacity;
    `unmonitored_reservoirs` in nat_results.csv. A basin whose mean natural flow is <= 0 fails with any
    unmonitored capacity (2026-12-22; it used to skip the test, so McElmo Creek above Trail Canyon was estimated and
    routed in the low-efficiency sensitivity run, blanking Bluff and Lees Ferry after WY1993). Replaced the swing rule (trigger reservoirs
    lacking storage in a non-routed year swinging >= 5% of flow). Chosen over "tracked capacity / total
    capacity > 0.9", which ignores flow and blanked whole records where the unmonitored reservoirs are small
    relative to the river (Whiterocks, Piedra, Yampa nr Maybell, San Miguel at Uravan; estimate 7,323 vs
    8,111 gage-years). A reservoir counts only from the water
    year after its dam was built (`reservoir_dam_years`: GRanD YEAR_DAM of the nearest GRanD dam within 3 km, 50 of
    83, + `DAM_YEAR_MANUAL` Wolford Mountain 1995). The natural lakes (`EVAP_CURVE_SKIP`: Fremont,
    Boulder, Willow, New Fork) never count. Capacity stays record-based (`storage.capacity`, option 2, Will):
    GRanD's is far below the records at Morrow Point (42,157 vs 117,217 af), Fontenelle, McPhee, Navajo, Big Sand
    Wash, Powell, so it would make QC delete real storage; GRanD capacity is used only for the 13 without records.
  Why: at the 13 gages with USBR natural flows the water balance matched USBR monthly as well
  as routing (`scripts/v3/routing_vs_waterbalance_daily.py`), but routing is kept where data
  allow because it is more physically defensible (and smoother below big dams). Per-day method
  in `nat_method` (naturalized_full), water-balance series in `nat2_water_balance_cfs`, per-gage
  counts in nat_results.csv (`wy_routing`, `wy_water_balance`, `wy_nan_storage`,
  `storage_capacity_pct`, `reservoirs`; the last was `trigger_reservoirs` until 2026-12-22). Per basin-year frac_in (with
  `frac_in_no_storage`) in `pipeline/data/frac_in.csv`.
  - `NO_NATURAL_FLOW` (2026-12-14): gages processed (observed flow kept) but with all natural-flow
    columns NaN, method `not_estimated` in basin_info, and never used as routing inflows.
    Also (2026-12-17, Will) 09285900 (Strawberry at Pinnacles: ~60 cfs observed vs ~350 cfs each of
    Syar export, aqueduct imports and storage change; ~2,100 negative days) and 09216050 (Big Sandy at Gasson
    Bridge: Big Sandy Reservoir summer releases exceed observed flow + recorded diversions, 10,100 af/yr
    negative, 16% of mean flow); Strawberry nr Duchesne then uses the water balance every year (Currant
    Creek alone covers too little area to route). Currently 09015000 (below Shadow Mountain): Adams Tunnel is added back in full but is mostly
    Lake Granby water lifted by the Farr Pumping Plant (no CDSS record), which gave blocky winter
    natural flow of 250-575 cfs and frac_in 1.17 at Granby. Granby (09019500) now uses the water
    balance (summer only: its observed record is mostly May-Sep); Windy Gap routing fell from
    15 to 6 water years. Mainstem downstream changed < 0.5%.
  Outputs: `timeseries/<gage>.parquet` (app columns), `timeseries/basin_info.csv` (app basin
  panel: method, CU factor, Glover distance, inflow gages as `gage:wy1-wy2:n;...`),
  `pipeline/data/naturalized_full/`, `pipeline/data/nat_results.csv`,
  `spatial_data/ucrb_diversion_master_table.parquet`. `--gages` runs a subset.
  **Leave-one-out inflow validation removed 2026-12-22 (Will)**: it tested the old frac_in scaling. The last
  `inflow_validation*.csv` stay in `pipeline/data/` (production before the routing-rule change); no run updates them.
  **USBR natural flows removed from naturalize.py 2026-12-22 (Will)**: no `Q_NATUSBR_cfs`, NSE or PBIAS in its outputs.
  The comparison figures add them with `scripts/v3/usbr_flows.py` (`add_usbr`, same daily values).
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
- `plot_inflow_validation.py`: "Ungaged Inflows Leave-One-Out Validation" figure, from the last validation CSVs (test removed 2026-12-22)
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
  (`lag_return_flow`, was 100% Glover).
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
     **Superseded 2026-12-21, see step 15:** delivery point now in the McElmo Creek basin, with an irrigation point.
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
     (`before_feeders/`). **The N: copy of the master table lacks edits 1, 3, 6 (and point 1359), 8, 11 (and point 1360), 12, 13, 14 (and point 1361) and 15 (and points 1362-1364).**
  9. **Smoothing transfers taken out of reservoirs** (2026-12-15; a code rule, not an input edit, so
     nothing to change on N:). Tunnel records swing day to day (Adams Tunnel ~32 cfs/day in Aug-Nov)
     and don't cancel the storage change of the reservoir feeding them, so natural flow jumped up and
     down (Windy Gap late summer, Upper Blue late fall). Each interbasin/intrabasin intake within 3 km
     (`PAIR_DIST_M`) of a trigger reservoir (its NHD polygon when the trigger point is within 500 m of
     one, else the point) is paired with the nearest one (`transfer_reservoir_pairs`, 19 intakes at 15
     reservoirs: Adams -> Shadow Mountain, Roberts Tunnel -> Dillon, Hoosier ditch + tunnel -> Upper
     Blue, Willow Creek feeder, Homestake, Dolores Tunnel + Great Cut Dike -> McPhee, South Canal ->
     Crystal, Knight -> Starvation, Strawberry, Currant Creek, Upper Stillwater, Ivanhoe, Vega, Green
     Mountain, Fruitgrowers). At the reservoir's nearest downstream gage the paired records get the
     same `NEG_SMOOTH_DAYS` block mean on the same days as its storage change (where natural flow
     there is <= 0); intrabasin twins (deliveries) alike; the smoothed record is used by every later
     basin (`transfers_smoothed` in nat_results.csv). Four intakes at reservoirs with no storage record
     get a fixed 7-day centered mean in every basin (`SMOOTH_DIVERSIONS`): Independence Pass tunnel
     (308, Grizzly), Windy Gap pump pipeline (709), Leon tunnel canal (356, Leon Park), Rich ditch (902,
     Chapman). Volume unchanged. Preview vs the previous run: Windy Gap negative days 612 -> 471 and
     Aug-Nov mean |daily change| 77.7 -> 69.1 cfs; Granby 646 -> 483; Willow Creek 129 -> 44. A 7-day
     mean of Adams alone (tried first) made Windy Gap worse (612 -> 682 negative days): Adams and
     Granby/Shadow Mountain storage change partly cancel (r = -0.41 in daily changes).
  10. **Excluded gages removed from the gage layer** (2026-12-15): 09014050 (Grand Lake outlet),
     09060799 (Colorado at Catamount Bridge) and 09019000 (Colorado below Lake Granby), the
     `naturalize.EXCLUDED_BASINS`, were dropped from `spatial_data/all_UCOL_gages.parquet` and `.shp`
     (284 -> 281) so the app map no longer shows gages without output. They stay in
     `all_UCOL_basins.parquet`, `dist_matrix.csv` and the other tables. `update_inputs.py` no longer
     downloads their flow. Pre-change files in the session scratchpad (`before_gage_exclusion/`).
  11. **Cimarron Canal** (shortID 89, CDSS 6200560, `div_0089_intrabasin`), 2026-12-16: irrigation ->
     intrabasin. Bostwick Park Project canal: it carries Silver Jack releases from the Cimarron River to
     Bostwick Park (delivery point 38.5236, -107.7206, inside Uncompahgre at Delta and not the Cimarron
     or Gunnison at Delta basins). As irrigation, ~50% of its water (73% of the Cimarron basin's
     irrigation diversions) was assumed to return above Cimarron River at Cimarron (09127000), which
     gave negative natural flow there on 154 Aug-Sep days in WY2020-25 (Q 21 + diversions 121 - return
     flow 57 + Silver Jack dS -97 = -11 cfs). **New irrigation point shortID 1360**
     (`div_1360_irrigation`, same WDID, 38.5236, -107.72) applies the delivered water, like 1359 for
     Great Cut Dike (no other diversion point in Bostwick Park). `div_1360_irrigation` added to
     `diversions_filtered_filled_cfs.parquet` as a copy of the 89 record; 89's column renamed there and
     in the `combined_diversion_records_*` CSVs. Tested first and not adopted: Muskingum routing of
     Silver Jack dS 30 km to 09127000 (K 11.5 h; negative days 154 -> 157; `plots/QC/routed_dS_silver_jack_09127000.pdf`).
     Pre-change files in the session scratchpad (`before_cimarron/`). Not on N: yet.
  12. **Hoosier ditch ended 2010-12-31** (shortID 107, `div_0107_interbasin`, CDSS 3604683, Con Hoosier Sys
     Blue River Ditch), 2026-12-17: `endDate` 12/31/2010 in the master table, `combined_diversion_sites.csv`,
     and 107 set to 0 from 2011 in `diversions_filtered_filled_cfs.parquet` and the `combined_diversion_records_*`
     CSVs. The ditch carries Blue River water and Upper Blue releases to the Hoosier Tunnel (108, 0.5 km away).
     Before 2011 CDSS put the tunnel's flow in 107's record (108 already starts 2011-01-01 for that reason);
     from 2011 both were counted: 107 never exceeds 108 (WY2012-25), and in Sep-Dec, when only Upper Blue
     releases run, the two are identical (r = 1.0, ~2,000 af each vs Upper Blue's ~2,000 af drawdown), so
     exports were twice the storage drop (Blue River at Blue River October exports 37 -> 18 cfs; mean
     Q_NAT2 42.7 -> 40.0 cfs). WY2026: 107 > 108 on 153 days (tunnel record incomplete), left as is.
     Pre-change files in the session scratchpad (`before_hoosier/`). Not on N: yet.
  13. **Strawberry Aqueduct delivery points** (2026-12-17): Upper Stillwater tunnel (1225), Vat (1229) and Win (1235)
     delivered to Strawberry Reservoir (40.217241, -111.104192); moved to Currant Creek Reservoir (40.35215,
     -111.05889), as Hades, Docs and Rhodes. Their water reaches Strawberry through the Currant Creek tunnel
     (1158, ~75,600 af/yr = the ~76,300 af/yr delivered into Currant Creek), so Strawberry River at Pinnacles
     imported ~67,000 af/yr twice (estimate since WY1991: mean Q_NAT2 24 -> 115 cfs, negative days 3,873 ->
     2,025, Jun-Sep -73 -> +61 cfs). Near Duchesne holds both ends either way (unchanged). Remaining summer
     negatives at both: Strawberry drawdown ~= Syar export (1217, checked: no correlation with Pinnacles flow,
     so not river releases), and no irrigation diversion records anywhere in the 2,378 km2 basin. Only the
     master table changed (column names unchanged). Pre-change file in `before_stillwater/`. Not on N: yet.
     Production (2026-12-17, with the New Fork Lake level shift): Pinnacles mean 21.7 -> 113.5 cfs, negative
     days 4,068 -> 2,096; **Currant Creek nr Fruitland (09288000) mean 124.6 -> 53.2 cfs, negative days
     31 -> 844**: it had the mirror error (the Currant Creek tunnel export, 76,400 af/yr, added back with
     only ~9,400 af/yr of the aqueduct imports that feed it; 125 cfs = ~305 mm/yr from 364 km2, now ~130).
     Imports (~68,900) and the tunnel export now balance by volume, but not day to day (Currant Creek
     Reservoir storage change is ~0-3 cfs), so Jul-Aug natural flow (~25-35 cfs) goes negative on ~170 days
     each month over 36 years. All runs: negative days 27,748 -> 26,630 (98 gages); La Barge Nov 2013
     minimum -260 -> +191 cfs. Pre-change outputs in `prod_before_newfork/`.
  14. **Navajo Indian Irrigation Project (NIIP) canal** (shortID 1131, USBR 451, `div_1131_intrabasin`), 2026-12-21:
     irrigation -> intrabasin. Main canal out of Navajo Reservoir (~175,500 af/yr); delivery point 36.589925, -108.057787
     (San Juan at Bolack Ranch basin, outside San Juan near Archuleta and at Bloomfield). As irrigation, 45% of its water
     (~110 cfs mean, ~260 cfs in Jul-Aug) was assumed to return above Archuleta (09355500). **New irrigation point shortID
     1361** (`div_1361_irrigation`, same USBR record, 36.589925, -108.05667, 100 m away) applies the delivered water, like
     1359 and 1360. Tried first the same day: delivery at Cutter Reservoir (36.69062, -107.68258), which returned the
     water above Bloomfield (median frac_in there 1.18, now 1.01). Test (San Juan basins only): Archuleta mean Q_NAT2
     1,432 -> 1,540 cfs, negative days 152 -> 2, PBIAS vs USBR +1.9 -> +9.2%, NSE 0.990 -> 0.980; Bloomfield 798 -> 927 cfs,
     negative days 75 -> 0; Farmington to Four Corners unchanged.
  15. **Irrigation points for the Dolores and Sheley tunnels and the Fruitland Canal** (2026-12-21), found by checking every delivery point:
     - Dolores Tunnel (147): delivery moved from 37.252006, -108.817627 to 37.45188, -108.5516, 100 m from the Town of Cortez
       supply point (1091), in the McElmo Creek basin, with **new irrigation point shortID 1362** 100 m west of it. The
       town is supplied from the tunnel, so the irrigation record is **tunnel minus Cortez, floored at 0**
       (`diversions.DERIVED_RECORDS`, applied after filling on every update; 78,200 - 3,000 = 75,200 af/yr since WY1991).
       Before, this consumptive use was missing at Bluff and Lees Ferry. McElmo Creek natural flow goes negative for
       months a year: accepted (Will), the creek is mostly return flow. (37.375, -108.62 with the full tunnel record was
       tried first the same day, same basins.)
     - Sheley Tunnel (1143): **new irrigation point shortID 1363** (`div_1363_irrigation`, same UTDWR record, station 2885,
       100 m from its delivery at Ken's Lake) for Spanish Valley. Mill Creek at Moab 10.0 -> 12.0 cfs. Ken's Lake is not a
       trigger reservoir, so its storage delay is ignored.
     - Fruitland Canal (190): **new irrigation point shortID 1364** (`div_1364_irrigation`, same CDSS record, WDID 4000549)
       100 m from its delivery at Gould Reservoir, for Fruitland Mesa (Smith Fork nr Lazear basin). Gould is not a trigger
       reservoir, so its storage delay is ignored.
     - Not changed, still open: North Ditch (1195, to Huntington North Reservoir) has no recorded use of its water.
     For steps 14-15 the records of 1361-1364 are copies (1362 less Cortez) in `diversions_filtered_filled_cfs.parquet`, the
     `combined_diversion_records_*` CSVs and the raw folders until the next `update_inputs.py` run. Not on N: yet.
     **Production rerun 2026-12-21** (steps 14-15, gap-limit fix with the 183-day winter limit, data to WY2026): negative days
     30,057 -> 39,429 (97 gages), of which McElmo Creek 8,559 (two gages) and Hunter Creek at Aspen +558 (held winter flow
     below the lagged return flow). Means: McElmo above Trail Canyon 50 -> 10 cfs, near the state line 71 -> 37; Bloomfield
     +17%, Archuleta +7.6%, Smith Fork nr Lazear +9%, Bluff +2.2%; seasonal gages -5..-42% because held winter days
     are now included. PBIAS vs USBR: Archuleta +9.2%, Bluff +11.8%, Lees Ferry +7.1 -> +7.4%, others within 1 point.
     Known: Uinta at Randlett (09301500) lost its 5 years (WY2021-26 record): Lapoint Reservoir and Chepeta Lake (records
     start Jan 2026) have no full water year, so their capacity stands in for their swing and together exceeds 5% of flow;
     before, their swing came from the 2.5 months of WY2027. Pre-change inputs, caches and outputs (still with
     WY2027) in `pipeline/data/prod_before_niip/`.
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
   diversions at the end of the last water year, and natural flow equals observed flow there. With
   the annual update this affects the newest water year when it is pulled right on October 1; the
   next year's run replaces it (730-day window). The app should at least flag that year as provisional.
3. (Done 2026-12-21) `shiny-app/ucol_natural/requirements.txt` lists the app's packages, pinned to the versions tested with
   Python 3.13 (`shared.py`, `styles.css` are still template leftovers). `shiny-app/build_deploy.py` copies only the files
   app.py reads (allowlist, 292 files, 200 MB) to `shiny-app/deploy/ucol_natural/` (gitignored) for upload with
   `rsconnect deploy shiny shiny-app/deploy/ucol_natural --name cloud --override-python-version 3.13`. If app.py reads a
   new file, add it to `FILES`. The rebuild keeps `rsconnect-python/`, the record of which app to update. Trial host:
   Posit Connect Cloud free plan; not uploaded. **Don't make the app public yet, not even for testing (2026-12-21, Will).**
4. Slim the timeseries data (drop columns the app never uses).
5. Add a GitHub Action that runs once a year (October 1, or later in the fall so late records are in): keys in repo Secrets, outputs published to a Release asset or
   cloud storage, **not committed to git** (the repo history is already ~3 GB).
6. Deployment plan: archive a frozen dataset plus code on Zenodo/HydroShare (DOI) for the
   paper; host the app on Posit Connect Cloud.
7. **To do (paper):** write up the manual input changes (steps 1-15 under "MANUAL CHANGES TO
   INPUTS") in the supporting information: the Dolores Tunnel, South Canal, Great Cut Dike, Cimarron Canal and
   NIIP canal reclassified as exports with their delivery points, the extra Great Cut Dike, Bostwick Park, NIIP, Montezuma Valley, Spanish Valley and Fruitland Mesa irrigation points,
   the basin polygon fixes, Ridgway Reservoir, the Loutsenhizer Arroyo removal and the feeder canals into off-channel reservoirs (step 8) and the smoothing of transfers taken out of
   reservoirs (step 9), each with why.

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
Unit suffix `_cms` / `_cfs` / `_mmd`. Key columns: `Q_cfs` (observed, gap-filled: `common.fill_discharge_data`,
Oct-Apr gaps <= 183 days (182 until 2026-12-21; 183 = Oct 1 - Mar 31 in a leap year), May-Sep gaps <= 6 days, missing days only (until 2026-12-21 the reading before the gap was counted too, so limits were one day short); **since 2026-12-17 (Will) winter gaps are forward-filled**, holding
the last reading until the gage comes back on, `naturalize.FLOW_WINTER_FILL = 'ffill'`; summer gaps stay linear;
storage still interpolates linearly. Vs linear, from the streamflow cache: 54,201 winter gage-days at 155 gages,
mean flow -31..+20% (|change| > 2% at 18 gages, mostly seasonal gages that restart on the spring rise: Trail Creek
-31%, Hurd Creek -27%, Fraser at Tabernash -8%, Little Snake nr Dixon -4%). Caveat: a gap that starts on a storm peak
holds the peak (San Juan at Bolack 6,850 cfs for 14 days from 2026-10-23; Chaco Wash 56 cfs for 130 days, WY1982).
Chaco Wash (09367680, ephemeral) is never filled (`naturalize.NO_FILL_GAGES`, 2026-12-17, Will): 684 measured days
kept, 2,240 before),
`Q_unfilled_cfs` (observed), `Q_CU_cfs` (total consumptive use), `<type>_cfs` per CU type
(irrigation, municipal, interbasin, industrial, hydropower, intrabasin, transbasin, evap),
`storage_change_cfs` (reservoir storage change, evaporation included, added to Q_NAT2, + = filling),
`Q_NAT_cfs`, **`Q_NAT2_cfs` (main product; below reservoirs built from Muskingum-routed
inflows)**. `Q_NATUSBR_cfs` was removed 2026-12-22. `Q_NAT3_cfs` (routed version) was merged into `Q_NAT2_cfs` on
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

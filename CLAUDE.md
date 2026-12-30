# CLAUDE.md – Brakeometer / ride temperature project

Background for Claude Code. The project measures **brake-disc temperature on a bicycle**, records it on
a **Garmin Edge 530**, and analyses it in Python. The long-term goals are estimating braking energy,
using it to measure **CdA and Crr** more accurately (Chung / virtual-elevation method with braking
included), and optimising braking on a loop. A journal paper is planned (likely *Sports Engineering*).

The owner works on **Windows + PowerShell**, writes British English (colour, metres), and prefers
**object-oriented** Python and **Plotly** for interactive plots.

## System overview

```
PT100 / TMP007 ──► ESP32 ──BLE notify 1 Hz──► Connect IQ data field (Edge 530) ──► FIT file
                                                                                    │
     Garmin Connect ◄── sync ◄──────────────────────────────────────────────────────┘
          │ Personal API (or manual "Export Original")
          ▼
   Python: ridetemp (explore temps) · brakeometer (energy balance, CdA/Crr)
```

## This repository (`ridetemp`)

| File | What it is |
|---|---|
| `ridetemp.py` | `Ride` class: load a FIT file (path **or bytes**), select a region, plot, map, summarise, export |
| `aero.py` | Chung virtual elevation: `Weather` (Open-Meteo via `openmeteo-requests`), `air_density`, `AeroParams`, `ChungAnalysis` |
| `brakeheat.py` | Inverse heat model: `DiscModel`, `Cooling`, `BrakeHeatEstimator` → Q_brake(t) into the disc |
| `laps.py` | `LapDetector` (passes through a start/finish point), `lap_table` (per-lap rider/brake energy, powers, braking score), `rider_energy_kJ` |
| `streamlit_app.py` | Streamlit app built on `Ride` (+ `BrakeEnergySection` using `brakeheat`) |
| `map_hover_link.js` | Browser-side chart → map hover marker, and keeps chart zoom across reruns (mounted by `MapHoverLink`) |
| `terrain.py` | `TerrainElevation(source)`: DEM elevation along the GPS track (OpenTopoData EU-DEM 25 m/SRTM 30 m, Open-Meteo GLO-90) |
| `garmin_api.py` | `GarminPersonalAPI`: Personal API key → token → activity list → original FIT file |
| `ride_temperatures.ipynb` | Jupyter version (`ride.explore()` with ipywidgets) |
| `sample_ride.fit` | **Synthetic** ride (known physics, no personal data) for testing |
| `pyproject.toml` (+ `uv.lock`), `README.md` | dependencies live in pyproject (there's no requirements.txt) |

Run: `py -m streamlit run streamlit_app.py` (the bare `streamlit` command often isn't on PATH here).

### `ridetemp.Ride`
* `Ride.from_fit(path_or_bytes, disc="ext_temp", ambient="int_temp", name=None)`
* `Ride.from_fits(gps_file, temp_file, disc, ambient, offset_s, max_gap_s)` – GPS/speed/power/elevation/laps
  from one FIT (Garmin), temperatures from another (e.g. an Android app) on the Garmin's timestamps:
  `sync_fields` interpolates linearly, NaN across gaps > max_gap_s or outside the temp recording;
  `sensor_ok` nearest-sample. `offset_s` is added to the temp file's clock; `estimate_clock_offset`
  cross-correlates 1 s speed over ±300 s (needs speed in both). All `temperature_fields` of the temp file
  come across (replacing same-named Garmin fields). `read_fit` now also keeps the standard record
  `temperature` field (phone apps may write it there). Tested with a hand-written minimal FIT (timestamp,
  speed, temperature; 2 s, clock −7 s): offset found exactly (r 0.997), 100 % matched, ≤ 0.7 K.
* `df` columns: `timestamp`, `t_min` (elapsed min), `dist_km`, `speed_kmh`, `power`, `lat`, `lon`,
  `altitude`, `disc_raw`, `amb_raw` (°C before offsets), plus every FIT/developer field.
  Temperatures are blanked where `sensor_ok == 0`.
* `window(x, xrange, disc_offset, amb_offset)` adds `disc_C`, `amb_C`. `x` is `"time"` (min),
  `"distance"` (km) or `"clock"` (xrange still in minutes).
* `plot(...)` – temps on the left axis, speed/power on extra right axes. `map(...)` – route coloured by
  disc / ambient / rise / speed / power / q_brake (needs a `q_brake_W` column, added by the app); `basemap=False` draws metres/km **east/north of the start**
  (`local_xy`, equirectangular). `map_frame(...)` returns exactly the marker rows (marker *i* = row *i*),
  which the app relies on for map selections.

### `brakeheat` (energy into the disc from the lagging spoke sensor)
* Forward model on θ = T − T_amb: lumped **braking ring** (gets Q) + n spokes as a **1-D heat equation /
  fin** (finite volumes; hub end held at ambient – the aluminium hub is a heat sink) + **sensor
  first-order lag** τ_s. Cooling
  `h(v) = h_still + (h_30 − h_still)(v/30 km/h)^n` on ring and spokes (h_still = natural convection + radiation).
* Exact ZOH steps Φ(v), Γ(v) via `expm`, cached per 0.1 m/s (`StepTable`). 1 s grid.
* Inverse: moving horizon (600 s windows, keep 400 s), y = y_free + G q, **NNLS** with first-difference
  smoothing (λ relative to ‖G‖²). `constrain=True` fixes q = 0 while stationary (v < 0.3 m/s, ±1 s
  margin) – a held brake at a standstill does no work.
* `FreeCooling` (sensor trace only, no thermal model): fits the ride's own free-cooling rate −θ'/θ vs speed,
  dropping falls that are too slow (brake dragging, possibly while pedalling – so pedal power can't tell);
  heat is allowed only where the next 5 s rise or fall slower than 0.6 × that rate. `block_cooling` (default on)
  forces q = 0 elsewhere → no heat leaking into the tails; the smoothing doesn't penalise the step to zero there.
* `calibrate()` fits h_still, h_30, sensor_mm: soft-L1 `least_squares` (dogbox – trf stalls on the sensor bound),
  heat only outside free cooling, λ ≤ 1e-3, two starting sensor positions. The mask is what makes **h_30
  identifiable**; with the stationary-only constraint it ran away (300–500, energy ×3–6). Synthetic (known
  parameters, sensor 1/5/12 mm): parameters within ~5 %, energy within ~0.5 %. Real rides (`test_data/`, git-ignored):
  Run 1 0.5 mm / 57 / 144, Run 2 0.5–0.9 mm / 26 / 133 – h_still is the least certain (few stops).
  Energy is very sensitive to h and sensor position (±30 % h → −28/+63 % energy) but not to ring mass.
  h_still input and calibration range 1/2–500 W/m²K. Defaults (owner's choice): 160 mm stainless rotor, sensor 12 mm, τ_s 1 s,
  h_still 40, h_30 124 W/m²K, smoothing λ 0.1 (→ peak lag ≈ 17 s at 20 km/h, 27 s stationary). Constant
  ambient defaults to the ride's coolest disc reading.
* `AmbientFromDisc(max_fall_C_per_min=0.5)`: ambient from the disc itself – 1 s grid, Savitzky–Golay slope
  over 61 s, settled where −thr ≤ slope ≤ +0.05 °C/min (runs ≥ 20 s, not across gaps > 5 s); one point per
  60 s of settled run (mean temp); `curve()` = PCHIP through the points, flat outside. App: ambient mode
  `"disc"` (**default**, "From settled disc", threshold `bh_amb_rate`, in the parameters file), dots on the braking chart,
  falls back to the constant with no points. Synthetic ride, ambient drifting 10→13 °C: curve error median
  0.02 K, max 0.11 K; sample ride 7 points, energy 60.4 vs 60.7 kJ with the ambient sensor.
* `events()` compares disc energy with the drop in ½mv² + mgh to the lowest point in the event
  (`disc_share` ≈ 0.7 for a front disc on a hard stop). Peak powers are smeared ~5–10 s; energies are robust.
* The repo's `sample_ride.fit` has an almost lag-free disc trace (calibration puts the sensor at ~1 mm).

### `aero` (CdA/Crr by virtual elevation – user-chosen values, or least-squares fit of the unfixed ones)
* dh = [η·P − ½ρCdA·v_air|v_air|·v − Crr·m·g·v − P_brake]·dt − ½m_eff·Δ(v²), all ÷ m·g; VE starts at the
  measured altitude at the region start. Mid-step speeds, exact kinetic-energy change (works at v = 0).
* P_brake = brakeheat `q_W` (front disc) ÷ `front_share` (labelled **Fudge factor** in the app, 1e-6 – 1e6,
  step 0.05, default 0.7). VE without braking is shown alongside.
* Wind: Open-Meteo hourly 10 m wind at the ride's mean position (**rounded to 0.01° before sending**),
  interpolated as a vector, × `wind_factor`, projected on the smoothed GPS heading (positive = headwind).
  `historical-forecast-api` (2022+, high-res) with ERA5 `archive-api` fallback; or `Weather.manual`.
* ρ **every second at the recorded elevation** (`air_at`): surface pressure moved hypsometrically from the
  weather elevation (`Elevation()`, e.g. 342 m vs ride 120 m; manual weather = sea level) with the layer's
  mean temperature; weather T moved with the 6.5 K/km lapse rate (`Weather.lapse`, off for manual) unless the
  ambient sensor is used; water vapour carried as vapour pressure ∝ p (not RH), capped at saturation.
  Matches the ISA exactly 0–1000 m; the old version (no lapse, RH carried) was +0.5 % at 120 m vs 342 m.
  No elevation → weather elevation (app warns).
* `ChungAnalysis.prepare(...)` → `ChungInputs` (1 s grid, weather, ρ, 10 m headwind, front Q) once;
  `evaluate(inputs, params)` → `ChungResult`; `run` = both. `fit(inputs, free)`: scipy `least_squares` (trf,
  bounds `FIT_PARAMS` = the app's input ranges) on VE − altitude; `front_share` is fitted as its reciprocal
  (linear in VE); drops `front_share` without braking data and `eta` without power. Returns `ChungFit` (params,
  se from the Jacobian – optimistic, residuals correlated –, corr, before/after, at_bound).
* `ChungAnalysis.fit` defaults to `method="segments"` (**the app defaults to `"elevation"`**, owner's choice): error in the elevation *change* over 60 s stretches (quarter-length
  steps, residuals ÷ √overlap; se from the scatter between stretches, realistic) instead of VE itself
  (`"elevation"`, the bounds/se description above), whose slow drift CdA and Crr imitate equally well. `bounds`
  {name: (lo, hi)}; `prior` {name: (expected, σ)} (segments only, weighed against the scatter of a stretch);
  `skip_braking` drops stretches with disc heat; `tradeoff()` = best CdA per fixed Crr. 20 synthetic rides on
  Run 1's speeds (truth 0.38 / 0.006, 15 W power noise, 7 s altimeter lag): CdA sd 0.114 → 0.035, Crr sd
  0.0052 → 0.0016; uncorrected lag biases CdA +0.07.
* `AltimeterLag`: the Edge's barometric altitude trails the road (~7 s on Run 1). `from_passes` (same spot in
  opposite directions, no power/CdA involved; Run 1 7.4 s, mismatch 1.5 → 0.33 m), else `from_energy` (best 20 s
  stretch fit; Run 1 6 s, Run 2 10 s). Run 1 with lag 7 s: CdA 0.35 ± 0.05, Crr 0.0076 ± 0.0025, fudge 0.72.
* Synthetic loop test (elevation method): true params → VE RMS 0.3 m; CdA ±10 % → ±30 m drift; no braking → +13 m drift.
  Fit from CdA 0.25: CdA alone → 0.320 (true 0.32); CdA+Crr → 0.315 / 0.0053 (true 0.005; correlation
  −0.9999 on that narrow speed range). `sample_ride.fit`'s power isn't physically consistent – fits there are
  meaningless (VE RMS 20–40 m).
* `AeroParams.power_scale` (k): η·k·P in the balance. `PowerMeterCalibrator(ClimbCriteria(...)).run(inp, params)`
  → `PowerCalibration` (`climbs` table, `factor` = mean, `se` = std/√n of the `ok` climbs). Climbs: ascents of
  the 15 s-smoothed elevation (valley→top, 2 m hysteresis), flat ends trimmed (gradient over ±25 m < min), then
  the longest stretch averaging ≥ min grade (max-width ramp on h − g·d); rejected if too short, too fast, too
  windy (mean 10 m wind), a stop (< 1 m/s) or mean power < 20 W. factor = [Σ(P_aero+P_roll+P_brake) + ΔKE +
  m·g·Δh (measured, ±3 s mean)] / (η·T) ÷ mean raw meter power – independent of power_scale. Synthetic hilly ride
  Defaults (owner's choice): > 300 m, > 9.5 %, < 30 km/h, < 10 m/s. With the earlier 200 m / 3 %: synthetic hilly ride
  (meter 5 % low, 3 % noise, energy-exact simulator): 1.048 ± 0.006 (2 climbs; 150 m hill and 2 % drag
  rejected); VE RMS 17.5 → 0.8 m with it applied; CdA ±12 % → factor ±1.4 % (gravity 88–98 % of the work).

### `streamlit_app.py` structure
* `Settings` (dataclass) – sidebar values.
* `Region` – selected range stored **canonically in elapsed minutes**, with zoom history and a
  `version` counter in `st.session_state`. `to_axis`/`from_axis` convert to the plotted axis.
  `nudge(edge, ±1)` moves the start/end by one recorded sample (not added to history).
* *Temperatures from a second FIT file* (`temp_two`, uploader `temp_fit_upload`, `temp_offset_s`,
  `temp_max_gap_s`) under the source: works with any source; *Use ±N s* applies the speed-based offset
  estimate (callback); disc field defaults to the temp file's first candidate when `ext_temp` is absent;
  the match share is shown (warning < 50 %). Cached `_load_two` / `_clock_offset`.
* `FitSource` with `UploadSource`, `GarminSource`, `SampleSource` – `render()` returns `(bytes, name)` or None.
  `GarminSource` keeps the API client, activity table, selection and downloaded files in session state
  (key and token in memory only – never written to disk).
* Braking is computed in `settings_section` (after the offsets, before the map's *Colour by*) via
  `BrakeEnergySection.compute()` → `self.brake_res`, which adds `ride.df["q_brake_W"]` for the map;
  `render(res, err)` later draws the section from that result.
* `BrakeEnergySection` – model widgets (`bh_*` session keys, changed only in callbacks: *Calibrate on
  selected region*, *Reset*). Calibration iterates whichever of h_still, h_30, sensor_mm have their *Fix* box
  (`bh_fix_*`, in DEFAULTS so they're saved in the parameters file) unticked; a result within 2 % of a
  `CALIBRATABLE` bound gives a warning. h_30 input range 1–500 (= calibration bound). "Place sensor for this lag"
  was removed, inversion on the whole ride via cached
  `_estimate_brake_heat`, region slice for plots/metrics/events.
* `AeroSection` – sidebar inputs (`ae_*` keys; mass is the shared sidebar `mass_kg`), weather via cached
  `_fetch_weather`, Chung on the selected region using the braking result returned by
  `BrakeEnergySection.render()`. Fit: `ae_fix_<param>` checkboxes, *Fit* / *Undo fit* buttons whose callbacks
  write the `ae_*` inputs. Ranges `ae_<param>_centre` / `_pm` (`range_defaults()`, parameters-file group
  `aero_fit_ranges`), used as hard limits or expected value ± 1σ (`ae_range_mode`); `ae_fit_method`, `ae_seg_s`,
  `ae_skip_brake`, `ae_alt_lag` (applied in `AeroSection.prepare` only, so also in the climb calibration)
  (`ae_fit_prev` for undo, `ae_fit_out` = summary shown under the buttons).
  Power meter: sidebar `ae_power_scale` (0.5–2), section `power_calibration()` under the fit: thresholds
  `ae_cal_len_m/_grade_pct/_speed_kmh/_wind_ms`, `ae_cal_scope` (ride/region), climbs in a `data_editor` with
  *Use* ticks, mean ± SE, CdA ±10 % sensitivity, *Use … as multiplier* (callback reads `ae_pm_cal_factor`).
  The multiplier also scales rider energy in the braking score and lap table (`BrakeEnergySection.power_scale`).
* `WindArrows` – sidebar *Wind arrows* (`map_wind`): 8 arrows evenly along the region on the map (tile:
  `Scattermap` in lat/lon; tile-free: metres/km via `meta.xy_unit_m`), pointing where the 10 m wind blows
  **to**, wind at the time each point was passed (`AeroSection.weather()`, same source as Chung, cached),
  length ∝ speed (max 15 % of the region size), cyan over a white halo; annotation with the vector-mean
  wind. Traces are appended after the route/marker traces, so map selections (curve 1) are unaffected.
  Offline → caption, map without arrows.
* `MapHoverLink` – hovering any time-series chart moves a marker on the route map. Hover events never
  reach Python, so it's `map_hover_link.js` as an **`st.components.v2`** component (runs in the page, no
  iframe; registered once via `st.cache_resource`). Charts opt in with `layout.meta.ride_link` =
  `"series"` / `"map"`; the tile-free map also sets `meta.xy_unit_m`. Uses Plotly internals:
  `_fullLayout.map._subplot.map.project()` (MapLibre) and axis `l2p`/`_offset`. Clock-axis hover x is a
  UTC wall-time string. Verified in headless Edge (Playwright) for all axes and both map modes.
* Chart zoom across reruns: `st.plotly_chart`'s element id hashes the figure spec, so any data change
  (new CdA, h_still…) **mounts a new chart** and `uirevision` can't keep the zoom. Instead charts set
  `layout.meta.zoom_id` (`RideTempApp.zoom_id(chart)` = chart|ride|region.version|x axis); the JS saves the x
  ranges on `plotly_relayout`, and on a new chart with the same id calls `window.Plotly.relayout` with them
  plus each y axis fitted to the visible points (`calcdata`). Double-click forgets it. The component is now
  mounted whenever a ride is shown (route data empty without a map). Verified in headless Edge.
* Layout: with *Keep map beside the charts* (default) the page below the region controls is
  `st.columns([3, 2])`; the map sits in `container(key="sticky_map")` and CSS makes that **column**
  `position: sticky` (`:has(.st-key-sticky_map)`, wide screens only, ≥ 900 px). `Ride.map(width_px=…)` sets the
  tile map's zoom from the panel size (Web-Mercator fit, 420 px for the side panel).
* A running Streamlit server reruns `streamlit_app.py` on change but can keep **old imported modules**
  (`ridetemp`, …) → `AttributeError`/`TypeError` on new API. Restart the server / reboot Streamlit Cloud.
* Braking events part also has: **braking score** for the region = all-brakes energy ÷ rider energy (all
  brakes = front disc ÷ the Chung fudge factor `ae_front_share`; rider energy at the cranks, gaps > 5 s count
  as 0); **Laps** – `Ride.laps` (FIT `lap` messages → start_min/end_min; default source when ≥ 2) or
  auto-detect (`lap_*` keys: start/finish `lap_ref` = **auto** (default) / region start / ride start, radius,
  leave-by distance, shortest lap). `LapDetector.track` resamples GPS to 1 s (gaps ≤ 15 s filled – smart
  recording), passes = runs within radius between excursions beyond leave-by, boundary at closest approach,
  passes < shortest lap apart merged. **Same direction only** (`lap_same_dir`, default on): heading at each
  pass from the track ±5 s; passes in the half-plane of the first pass vs the rest, the larger group is kept
  – an out-and-back lap otherwise counts twice (synthetic: 9 half-laps → 4 laps of 225 s; the auto point lands
  mid-road, so the first out-leg / last back-leg are partial and not counted). Loops unaffected (5/5). `auto_point` tries points every 40 m along the route (≤ 400) and keeps
  the one with the most laps, then the most even lap times (cached `_auto_lap_point`). The old default
  (region start = ride start for the full ride, usually home – off the loop) found 0–1 laps; auto finds all
  5 on a home→loop→home synthetic ride at 1–8 s sampling, 40 laps in 0.13 s. `st.data_editor` with a *Show* tick per lap (key hashes the lap set) → lap chart: lap time,
  mean pedal power, mean all-brakes power (right axis). Synthetic 5-lap loop: laps found exactly, disc
  energy per lap matches ½·m·0.7·Δv².
* `ParameterFile` – sidebar *Save parameters (.json)* / *Load parameters (.json)* (uploader under section 1,
  `on_change` callback writes session state). `groups()` maps JSON groups (`fit_fields`, `sensor_offsets`,
  `rider`, `disc_model` = `bh_*` DEFAULTS, `aero` = `ae_*` DEFAULTS, `aero_fit_fixed`) to session keys; values
  are cast to the default's type, smoothing snapped to `SMOOTHING`. A loaded `amb_const` sets `bh_amb_keep` so
  the per-ride "coolest reading" default doesn't overwrite it. Widgets these keys belong to take their defaults
  from session state (no `value=`/`index=`), otherwise Streamlit warns when a file sets them first.
* The plain temperature chart (`trace_section`) is drawn **only when there is no braking result** (section 5
  off, no disc data or inversion failed) – otherwise the braking chart shows the same data and is the page's
  first chart: `dragmode="select"` + `on_select` → `on_trace_select(key)` (box x-range; `window` only for the
  trace chart, whose point_index maps to plotted rows). **Double-click → full ride**: charts with
  `meta.full_on_dblclick` get a JS handler that calls `setTriggerValue("full_ride", …)`; `MapHoverLink.mount`
  passes `on_full_ride_change=region.reset`. In select mode Plotly emits `plotly_deselect` (not
  `plotly_doubleclick`) for a double-click, so both are handled (600 ms debounce). Python can't see the
  double-click any other way: a redrawn chart has no selection, so `on_select` never fires.
* Component JS is registered once per server (`st.cache_resource`): **restart the server** after editing
  `map_hover_link.js`.
* Terrain elevation (`elevation_section`, after loading, both one- and two-file): sidebar `elev_dem` tick +
  `elev_source` (`terrain.SOURCES`, default `"eudem25m,srtm30m"` = OpenTopoData with SRTM fallback outside
  Europe), cached `_terrain(lat, lon, source)`; replaces `ride.df["altitude"]` (device value kept as
  `altitude_device`), so everything downstream uses it; errors → warning and the FIT altitude. Parameters file
  group `elevation`. `TerrainElevation.profile`: samples the track every 25 m of GPS distance, 100 points per
  request (OpenTopoData POST, ≥ 1.05 s apart, retries on 429; Open-Meteo GET), 50 m moving average,
  interpolated back by distance. Open-Meteo returns whole metres from the nearest 90 m cell (stepped).
  **Sends the full-precision route to the service** – only when ticked (default off). `sample_ride.fit`'s
  elevation is invented, so it disagrees with the terrain (+89 m mean, VE RMS 20 → 144 m) – don't judge by it.
* `RideTempApp` – one method per page section; selection handlers `on_trace_select` / `on_map_select`.

Streamlit gotchas used deliberately:
* Change widget values only in **callbacks** (`on_click`, `on_change`, `on_select`); setting a widget's
  state after it's created raises an error.
* Chart and slider keys include `region.version`, so a zoom gives fresh widgets and clears old selections.
* `point_index` in a plot selection indexes the rows **as plotted** – compute the window the same way
  the plot does (`ride.window(s.x, region.to_axis(s.x), …)`).
* Map tiles (OpenStreetMap / MapLibre) need internet and WebGL; the tile-free map works anywhere.

## Garmin Connect Personal API (official, launched Oct 2026)
* Key: Garmin Connect web → Settings → Personal API token (30 d – 1 yr). Read from env
  `GARMIN_API_KEY` or `~/.garmin_personal_api_key`. **Never commit it.**
* Token: `POST https://personal.connectapi.garmin.com/personalapitoken-service/personal-api/personal-api-key/token`
  with `Authorization: ApiKey <key>` and **`Accept: */*`** – asking for `application/json` gives **HTTP 406**.
  The response is the **bare JWT text** (not JSON); expiry from its `exp` claim (≈24 h, no refresh tokens).
* Data calls: `Authorization: Bearer <token>`.
  * `GET /activitylist-service/activities/search/activities?start=&limit=`
  * `GET /download-service/files/activity/{id}` → **ZIP** containing the original FIT file.
* Known Garmin issue: token endpoint sometimes returns HTTP 500 from cloud hosts; usually temporary.
* Unofficial login libraries (garth, python-garminconnect) broke in March 2026 – don't use them.

## Data format (shared by firmware, Connect IQ and Python)
* BLE service `ec350001-efa2-4e6e-801f-3b967c9de247`, characteristic `ec350002-efa2-4e6e-801f-3b967c9de247` (notify).
* Payload 4 bytes, little-endian, 1 Hz: `int16 ext ×100`, `int16 int ×100`; `0x7FFF` = invalid.
* FIT developer fields in every `record` message (same message as GPS):
  `0 ext_temp` (float °C), `1 int_temp` (float °C), `2 sensor_ok` (uint8; 0 = no packet for > 5 s).
* With the MAX31865 build: RTD 1 = **front disc** → `ext_temp`, RTD 2 = **ambient air** → `int_temp`.

## Hardware & firmware (ESP32, Arduino, NimBLE-Arduino)
* **TMP007** (IR): I2C SDA 21, SCL 22, addr 0x40, `TMP007_CFG_4SAMPLE` (~1 s). Object temp → `ext_temp`, die → `int_temp`.
* **2 × MAX31865 + PT100** (Adafruit lib): shared SPI CLK 18, SDO 19 (MISO), SDI 23 (MOSI);
  CS 5 (RTD 1) and CS 4 (RTD 2) – the owner's board may lack GPIO 5, so check `CS_RTD1` in the sketch.
  `RREF 430.0`, `RNOMINAL 100.0`, `RTD_WIRES` must match the board's solder jumpers (library treats 2- and
  4-wire identically; only the 3-wire config bit changes). 50 Hz filter on. Faults → sent as invalid.
* Advertising: flags + 128-bit service UUID + short name **"BleSens"** all in the **main advert**
  (30 bytes). The Edge scans passively and never sees scan-response data.
* The disc sensor sits on a **rotor arm (spoke)**, not the braking track → lag and attenuation.

## Connect IQ data field (Monkey C, Edge 530)
* `BleSensorApp.mc`, `BleSensorView.mc` (SimpleDataField, FitContributor), `SensorBle.mc` (BLE).
* Manifest permissions `BluetoothLowEnergy`, `FitContributor`; `minApiLevel` 3.1.0; product `edge530`;
  `resources/drawables` must define `LauncherIcon`.
* Gotchas found on the device: `ByteArray.decodeNumber(format, {:offset, :endianness})` (2 args);
  `onProfileRegister` may never fire → start scanning after 3 s anyway; Edge 530 BLE can stall until
  the device is power-cycled; set Data Recording to **1 s**.
* Sideloaded apps' fields are **in the FIT file** but not charted in Garmin Connect (needs a store/beta upload).
* Debug log: `Garmin\Apps\LOGS\<APPNAME>.TXT` (create the empty file); crashes in `CIQ_LOG.YML`.

## Brakeometer analysis (separate Streamlit app/package, may live in another folder)
* Energy balance each second: rider·η = m_eff·v·dv/dt + m·g·dh/dt + ½ρCdA·v_air|v_air|·v + Crr·m·g·v + P_brake.
  Wind from Open-Meteo (10 m wind × wind factor, projected on GPS heading); ρ from ambient temp, RH, pressure.
* **Two-node disc model** (ring + sensor on arm): `C_r dθr/dt = f·P − G(θr−θs) − h_r(v)θr`,
  `C_s dθs/dt = G(θr−θs) − h_s(v)θs`. Calibration ride (stops from 20/30/40 km/h + cooling) fits
  f, G, C_s, h_r by matching the measured sensor trace (exact 2×2 matrix-exponential steps); on rides the
  model is inverted with Savitzky–Golay derivatives. G, C_s and h_s trade off – judge by energy agreement.
* Virtual elevation with braking: VE = h₀ + A − CdA·B − Crr·C − (1/f)·D is linear → least squares.
  Calibration and CdA/Crr fits are iterated. Synthetic tests recover CdA/Crr within ~2 %.

## Testing
* Use `sample_ride.fit` (synthetic) – never test with or commit real rides (they contain home location).
* Streamlit: `streamlit.testing.v1.AppTest` for headless runs; mock `requests.Session` for the Garmin API.
* Notebook: `jupyter nbconvert --to notebook --execute`.

## Don't
* Commit API keys, tokens, real `.fit`/`.csv` files, or `.venv/` (see `.gitignore`).
* Use `use_container_width` (deprecated) – use `width="stretch"`.
* Change the BLE payload or FIT field IDs without updating firmware, Connect IQ app and Python together.

# ridetemp – disc & ambient temperature from Garmin FIT files

* `ridetemp.py` – the `Ride` class: load a FIT file, select a region, plot, map, export
* `streamlit_app.py` – web app built on `ridetemp` (classes `RideTempApp`, `Region`, `Settings`, and the
  ride sources `UploadSource`, `GarminSource`, `SampleSource`)
* `brakeheat.py` – braking energy into the disc: inverts the heat equation along the spoke (the sensor
  lags the braking track by ~30 s) with speed-dependent cooling to recover Q_brake(t)
* `aero.py` – aerodynamic drag by Chung's virtual-elevation method, with wind and air density from Open-Meteo
  and the braking losses from `brakeheat`
* `terrain.py` – elevation along the GPS track from an open terrain model (EU-DEM / SRTM / Copernicus)
* `garmin_api.py` – `GarminPersonalAPI`: Personal API key → token → activity list → original FIT file
* `ride_temperatures.ipynb` – the same in Jupyter (`ride.explore()`)
* `sample_ride.fit` – synthetic ride to try it on

```bash
uv sync            # or: pip install .   (dependencies are in pyproject.toml)
py -m streamlit run streamlit_app.py
```

**Zooming in the app:** drag across the first chart (the braking-energy chart, or the temperature plot when braking is off), or box/lasso-select points on the map –
both plots zoom to that region; double-click the first chart to go back to the full ride. Use the Region slider for fine adjustment, **◀ Back** to undo and
**Full ride** to reset. Tick *Fixed colour scale* to keep map colours comparable while zooming. *Wind arrows* shows where the 10 m
wind (from the weather source in section 6) blew at the time you passed each point; longer = stronger.

**Linked map marker:** move the cursor along any of the time-series charts and a marker follows along
the route on the map (with or without map tiles). The map stays in view on the right while you scroll;
untick *Keep map beside the charts* (sidebar → Map) for full-width charts with the map at the bottom.
*Colour by* (sidebar → Map) switches the route colours between disc temperature, ambient, disc − ambient,
speed, power and **Q_brake** – the braking power into the disc from the inverse heat model.

Field names default to `ext_temp` (disc) and `int_temp` (ambient); change them in the sidebar.

## Loading rides straight from Garmin Connect

Sidebar → **Source: Garmin Connect**. Paste your Personal API key (Garmin Connect web → Settings →
Personal API token) and press **Connect**. To avoid pasting it each time, set the environment variable
`GARMIN_API_KEY` or save the key in `~/.garmin_personal_api_key` – the app then uses it automatically.
The key and token are kept only in your browser session, never written to disk by the app.

Filter the activity table by name, type (cycling types are pre-selected), date range and distance, then
click a row to load it. **Load more** fetches older activities. Downloaded files are kept for the session,
so switching back to a ride is instant.

## Braking energy (inverse heat model)

The **🔥 Braking energy into the disc** section (sidebar → *5 · Braking energy*) estimates the heat put
into the disc, Q_brake(t), from speed and the spoke temperature. The rotor is modelled as a braking ring
plus spokes (1-D heat equation with convective cooling that rises with speed, and natural convection
when stopped), and the sensor's lag is included. The model is inverted with non-negative, smoothed least
squares; braking heat is forced to zero whenever the bike is stationary, and (*No heat while disc is cooling*)
wherever the measured temperature is falling as fast as the ride's own free cooling at that speed.

1. Set the rotor geometry in *Disc, sensor & cooling model* (defaults: 160 mm stainless, 6 arms).
2. Enter the sensor's distance from the braking track and the cooling coefficients you know, and tick
   **Fix** next to any of h_still, h_30 and the distance that you're sure of.
3. Select a stretch with several braking events and the cooling after each (or the whole ride), then press
   **Calibrate on selected region** – this iterates the unfixed ones of h_still, h_30 and the distance from
   track until the model follows the cooling after each event without any heat. h_still needs slow riding or
   stops with a warm disc. You're warned if a value ends at the limit of its range. The total energy depends strongly on these, so they matter more than the exact geometry.
4. Read off energies per region and per braking event. *Disc / (ΔKE+ΔPE)* should be roughly 0.6–0.8 for
   a front disc on a hard stop. Peak powers are smeared by the lag; energies are reliable.

**Ambient** (under *Inversion & ambient*): **From settled disc** (default), the ambient sensor or a constant.
**From settled disc**:
whenever the disc sensor is falling no faster than *Settled if falling ≤* (default 0.5 °C/min, slope over
61 s) and isn't rising, the disc is taken to be at air temperature. Each minute of settled time gives one
ambient measurement (a dot on the braking chart), and a smooth curve through the dots is the ambient used.
A lower threshold gives fewer, more accurate points (a disc still cooling at 0.5 °C/min is a little above
air temperature). With no settled stretches the constant is used.

## Elevation from a terrain model

Tick **Elevation from terrain model** under *1 · Ride* to replace the altimeter in the FIT file(s) with the
elevation of an open digital elevation model along your GPS track – everywhere: charts, virtual elevation,
climb calibration and air density. Choose the model:

* **EU-DEM 25 m** (SRTM 30 m outside Europe) from OpenTopoData – the most detailed; the free service allows
  one request of 100 points a second (the route is sampled every 25 m, so ~1 s per 2.5 km) and 1000 a day.
* **SRTM 30 m** from OpenTopoData.
* **Copernicus GLO-90** from Open-Meteo – quick, but 90 m cells give a stepped profile.

The profile is smoothed over 50 m and cached per ride. The sidebar shows how far it is from the FIT
altitude. This sends the route's GPS points to the chosen service. Terrain models are surface models:
bridges, cuttings, tunnels and tree cover can appear as bumps or dips, so a good barometric altimeter is often
better over short distances – the terrain model doesn't drift with the weather, though.

## Temperatures from a second FIT file

If the temperatures were recorded by another device – e.g. an Android app – tick **Temperatures from a
second FIT file** under *1 · Ride* and upload that file. GPS, speed, power and elevation stay from the main
file (e.g. the Garmin); the temperature fields are matched onto its timestamps (interpolated, not across
gaps longer than *Max gap*). If the two clocks differ, set *Clock offset* (added to the temperature file's
times) – when the temperature file also has speed, the app suggests the offset that lines the two speed
traces up (**Use ±N s**). The share of GPS records that got a temperature is shown underneath.

## Braking score and laps

Under *Braking events in region*: the **braking score** – energy dissipated by all brakes ÷ energy delivered
by the rider over the selected region (all brakes = front disc energy ÷ the fudge factor in section 6).

**Laps**: the laps recorded in the FIT file (lap button / auto-lap), or auto-detected from GPS as passes
through a start/finish point – found automatically (the point on the route passed most often, so it works
even when the ride starts away from the loop), or the start of the selected region (select a region
starting on your own start line) or of the ride. *Same direction only* (on by default) counts a pass only
when you go through the point the same way as most passes, so an out-and-back lap isn't counted twice. The table gives lap time, distance, speed, rider and braking energy, time-averaged pedal
and braking power and the braking score per lap; tick *Show* to choose which laps appear in the chart of
lap time and mean powers against lap number.

## Parameters file (.json)

Sidebar → *7 · Parameters file* → **Save parameters (.json)** writes everything you've set up for a bike and
its sensors: FIT disc/ambient fields, sensor offsets, rider + bike mass, the disc/sensor/cooling model
(including calibrated h_still and sensor position, smoothing, ambient choice), the Chung inputs (CdA, Crr,
η, wheel inertia, wind factor, fudge factor, weather source and manual weather) and the fit tick boxes. For
the next ride, use **Load parameters (.json)** under *1 · Ride* (before or after loading the FIT file). The
ride name, start time and selected region are recorded in the file for reference but not applied.

## Aerodynamic drag (Chung virtual elevation)

Needs a power meter. Sidebar → *6 · Aerodynamics (Chung)*: enter CdA, Crr, drivetrain efficiency, wheel
inertia, wind factor (wind at rider height ÷ 10 m wind) and the **fudge factor** (braking power = Q_brake ÷
fudge factor; start from the front disc's share of braking, ≈ 0.7); rider + bike
mass is in section 5. The app rebuilds the road profile from the power balance with your values; adjust them
until the **virtual elevation** follows the measured elevation (on a lap, until it ends where it started).
Rising away means CdA/Crr are too low; sinking means too high.

Or let it fit them: in the section, tick **Fix** for every value you know (by default η, wheel inertia, wind
factor and fudge factor are fixed), select a region and press **Fit**. The unticked values are written into the
sidebar; *Undo fit* restores the previous ones. The table gives ±1σ and warns when a value stops at its limit.

CdA and Crr trade off against each other, so:

* **Estimate lag** first: barometric altimeters report hills several seconds late, which biases both.
* **Centre and ±** under each value (e.g. CdA 0.40 ± 0.18) limit the fit. Use them as *hard limits*, or as an
  *expected value ± 1σ* (per stretch only) that the fit leaves only as far as the data justifies (e.g. Crr from a tyre test).
* **Fit to**: the *whole elevation trace* (default), or the *elevation change per stretch* of about a minute.
  The whole trace drifts slowly, and either value can imitate that; per stretch avoids it. A trustworthy
  per-stretch result hardly changes between 30 and 90 s.
* **Leave out braking** (per stretch only) checks CdA and Crr without relying on the fudge factor.
* The **trade-off table** shows the best CdA for each Crr. If the fit error hardly changes, fix Crr.
* On the road, ride some laps slowly (15–20 km/h) and some fast, without braking.

**Power-meter calibration.** Sidebar *Power meter ×* multiplies the meter's readings (true power = × reading)
in the Chung analysis and the braking score; type it in, or let the app work it out from steep climbs. Under
*Power-meter calibration on climbs* it finds every climb longer than 300 m, steeper than 9.5 % on average, slower
than 30 km/h on average and with less than 10 m/s of 10 m wind (all adjustable; whole ride or only the selected
region), with no stops. On each it compares the crank power the model needs – gravity (from the measured
elevation), drag, rolling, braking and speed change, ÷ η, with your CdA and Crr – with the meter's average:
factor = model ÷ meter. The factors of the ticked climbs are averaged, with the standard error of the mean
(std/√n); **Use … as multiplier** puts it in the sidebar. *Gravity (%)* shows how much of the work went into
height – the higher, the less the result depends on CdA, and *CdA ±10 %* shows how much it does. The
multiplier and the thresholds are saved in the parameters file.

Wind, temperature, humidity and pressure come from Open-Meteo for the ride's time and mean position (rounded
to ~1 km before sending); choose *Manual* to enter them yourself, e.g. offline. Braking power from the disc
model is taken out of the balance – the dashed line shows the result without it.

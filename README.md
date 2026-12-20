# ridetemp – disc & ambient temperature from Garmin FIT files

* `ridetemp.py` – the `Ride` class: load a FIT file, select a region, plot, map, export
* `streamlit_app.py` – web app built on `ridetemp` (classes `RideTempApp`, `Region`, `Settings`, and the
  ride sources `UploadSource`, `GarminSource`, `SampleSource`)
* `garmin_api.py` – `GarminPersonalAPI`: Personal API key → token → activity list → original FIT file
* `ride_temperatures.ipynb` – the same in Jupyter (`ride.explore()`)
* `sample_ride.fit` – synthetic ride to try it on

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

**Zooming in the app:** drag across the temperature plot, or box/lasso-select points on the map –
both plots zoom to that region. Use the Region slider for fine adjustment, **◀ Back** to undo and
**Full ride** to reset. Tick *Fixed colour scale* to keep map colours comparable while zooming.

Field names default to `ext_temp` (disc) and `int_temp` (ambient); change them in the sidebar.

## Loading rides straight from Garmin Connect

Sidebar → **Source: Garmin Connect**. Paste your Personal API key (Garmin Connect web → Settings →
Personal API token) and press **Connect**. To avoid pasting it each time, set the environment variable
`GARMIN_API_KEY` or save the key in `~/.garmin_personal_api_key` – the app then uses it automatically.
The key and token are kept only in your browser session, never written to disk by the app.

Filter the activity table by name, type (cycling types are pre-selected), date range and distance, then
click a row to load it. **Load more** fetches older activities. Downloaded files are kept for the session,
so switching back to a ride is instant.

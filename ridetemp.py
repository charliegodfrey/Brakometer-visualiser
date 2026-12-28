"""ridetemp – explore disc and ambient temperature from a Garmin FIT file in Jupyter.

Quick start (in a notebook):

    from ridetemp import Ride
    ride = Ride.from_fit("my_ride.fit")       # disc = ext_temp, ambient = int_temp by default
    ride.explore()                             # interactive plot + map with sliders

Or without widgets:

    ride.plot(x="distance", xrange=(5, 12), speed=True, power=True, disc_offset=-0.4)
    ride.map(xrange=(5, 12))

Requires: fitparse, pandas, numpy, plotly>=5.24, ipywidgets (for explore()).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from fitparse import FitFile
from fitparse.records import DevField

SEMICIRCLE_TO_DEG = 180.0 / 2**31
X_LABELS = {"time": "Elapsed time (min)", "distance": "Distance (km)", "clock": "Time of day"}

DISC_COLOUR = "#d62728"
AMB_COLOUR = "#1f77b4"
SPEED_COLOUR = "#2ca02c"
POWER_COLOUR = "#7f7f7f"
ELEV_COLOUR = "#8c564b"


# ---------------------------------------------------------------- loading
def read_fit(path: str | Path | bytes) -> pd.DataFrame:
    """All 'record' messages of a FIT file as a DataFrame (one row per record), including any
    Connect IQ developer fields (e.g. ext_temp, int_temp, sensor_ok)."""
    return read_fit_messages(path)[0]


def read_fit_messages(path: str | Path | bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(records, laps). laps: one row per 'lap' message (laps the rider recorded with the lap button,
    or auto-lap): start (UTC), elapsed_s, timer_s, distance_m."""
    rows, laps = [], []
    src = io.BytesIO(path) if isinstance(path, (bytes, bytearray)) else str(path)
    for msg in FitFile(src).get_messages(["record", "lap"]):
        v = {f.name: f.value for f in msg}
        if msg.name == "lap":
            if v.get("start_time") is not None and v.get("total_elapsed_time") is not None:
                laps.append({"start": v["start_time"], "elapsed_s": v["total_elapsed_time"],
                             "timer_s": v.get("total_timer_time"), "distance_m": v.get("total_distance")})
            continue
        if v.get("timestamp") is None:
            continue
        row = {
            "timestamp": v["timestamp"],
            "lat": v.get("position_lat"),
            "lon": v.get("position_long"),
            "speed": v.get("enhanced_speed", v.get("speed")),
            "power": v.get("power"),
            "distance": v.get("distance"),
            "altitude": v.get("enhanced_altitude", v.get("altitude")),
            "cadence": v.get("cadence"),
            "heart_rate": v.get("heart_rate"),
            "temperature": v.get("temperature"),          # the device's own (standard FIT) temperature
        }
        for f in msg.fields:
            if isinstance(f.field, DevField) and f.name not in row and isinstance(f.value, (int, float)):
                row[f.name] = f.value
        rows.append(row)
    if not rows:
        raise ValueError(f"No record messages in {path}")

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    for c in df.columns:
        if c != "timestamp":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["lat"] *= SEMICIRCLE_TO_DEG
    df["lon"] *= SEMICIRCLE_TO_DEG
    laps = pd.DataFrame(laps, columns=["start", "elapsed_s", "timer_s", "distance_m"])
    if len(laps):
        laps["start"] = pd.to_datetime(laps["start"], utc=True)
        laps = laps.sort_values("start").reset_index(drop=True)
    return df, laps


# ---------------------------------------------------------------- syncing two recordings
def _seconds(ts: pd.Series) -> np.ndarray:
    return (pd.to_datetime(ts, utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()


def sync_fields(base: pd.DataFrame, other: pd.DataFrame, fields, offset_s: float = 0.0,
                max_gap_s: float = 5.0) -> pd.DataFrame:
    """Columns `fields` of `other` (e.g. a phone app's temperature recording) on `base`'s timestamps
    (e.g. the Garmin's GPS records). other's clock + offset_s = base's clock. Values are interpolated
    linearly between the two neighbouring samples of other, but left empty where those are more than
    max_gap_s apart or the base time is outside other's recording; flag-like fields (sensor_ok) take the
    nearest sample instead."""
    tb = _seconds(base["timestamp"])
    to = _seconds(other["timestamp"]) + offset_s
    out = pd.DataFrame(index=base.index)
    for f in fields:
        s = pd.to_numeric(other[f], errors="coerce").to_numpy(float)
        ok = np.isfinite(s)
        t, v = to[ok], s[ok]
        if len(t) < 2:
            out[f] = np.nan
            continue
        j = np.clip(np.searchsorted(t, tb), 1, len(t) - 1)           # t[j-1] <= tb < t[j] (inside)
        t0, t1 = t[j - 1], t[j]
        inside = (tb >= t[0]) & (tb <= t[-1]) & (t1 - t0 <= max_gap_s)
        if f == "sensor_ok":
            near = np.where(tb - t0 <= t1 - tb, v[j - 1], v[j])
            vals = near
        else:
            vals = np.interp(tb, t, v)
        out[f] = np.where(inside, vals, np.nan)
    return out


def estimate_clock_offset(base: pd.DataFrame, other: pd.DataFrame, max_shift_s: int = 300) -> tuple[float, float]:
    """Clock offset (s) to add to `other`'s timestamps so its speed trace lines up best with `base`'s,
    by cross-correlating 1 s speed series over ±max_shift_s. → (offset_s, correlation); NaN if either
    file has no speed or they don't overlap."""
    def series(d):
        d = d[["timestamp", "speed"]].dropna()
        if len(d) < 30:
            return None
        t = _seconds(d["timestamp"])
        grid = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1)
        return grid, np.interp(grid, t, d["speed"].to_numpy(float))
    a, b = series(base), series(other)
    if a is None or b is None:
        return np.nan, np.nan
    (ta, va), (tb, vb) = a, b
    best = (np.nan, -np.inf)
    for lag in range(-max_shift_s, max_shift_s + 1):
        lo, hi = max(ta[0], tb[0] + lag), min(ta[-1], tb[-1] + lag)
        if hi - lo < 60:
            continue
        x = va[int(lo - ta[0]):int(hi - ta[0]) + 1]
        y = vb[int(lo - lag - tb[0]):int(hi - lag - tb[0]) + 1]
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        if x.std() == 0 or y.std() == 0:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if r > best[1]:
            best = (float(lag), r)
    return best if np.isfinite(best[1]) else (np.nan, np.nan)


def _haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------- Ride
@dataclass
class Ride:
    """One ride. `df` has: timestamp, t_min (elapsed minutes), dist_km, speed_kmh, power,
    lat, lon, disc_raw, amb_raw (°C, before offsets) plus every other FIT field."""
    df: pd.DataFrame
    name: str = "ride"
    disc_field: str | None = None
    amb_field: str | None = None
    disc_offset: float = 0.0
    amb_offset: float = 0.0
    laps: pd.DataFrame | None = None     # recorded laps: start_min, end_min, distance_m (see read_fit_messages)
    _widgets: dict = field(default_factory=dict, repr=False)

    # ---------- construction
    @classmethod
    def from_fit(cls, path: str | Path | bytes, disc: str | None = "ext_temp", ambient: str | None = "int_temp",
                 drop_stale: bool = True, name: str | None = None) -> "Ride":
        """Load a FIT file.
        disc / ambient: names of the developer fields holding the disc and ambient temperatures
        (see `Ride.temperature_fields(path)` if yours are named differently; None to skip).
        path may also be the raw bytes of a FIT file (then give `name`).
        drop_stale: blank temperatures where the data field flagged sensor_ok == 0."""
        raw, laps = read_fit_messages(path)
        return cls._from_raw(raw, laps, disc, ambient, drop_stale,
                             name or (Path(path).stem if not isinstance(path, (bytes, bytearray)) else "ride"))

    @classmethod
    def from_fits(cls, gps_path, temp_path, disc: str | None = "ext_temp", ambient: str | None = "int_temp",
                  offset_s: float = 0.0, max_gap_s: float = 5.0, drop_stale: bool = True,
                  name: str | None = None) -> "Ride":
        """GPS, speed, power, elevation (and laps) from one FIT file – e.g. the Garmin – and the
        temperatures from another – e.g. a phone app's – synced by timestamp (see sync_fields).
        offset_s is added to the temperature file's clock. Every candidate field of the temperature
        file (temperature_fields) and its sensor_ok is brought across, replacing same-named ones."""
        raw, laps = read_fit_messages(gps_path)
        traw = read_fit(temp_path)
        fields = cls.temperature_fields(traw) + (["sensor_ok"] if "sensor_ok" in traw else [])
        synced = sync_fields(raw, traw, fields, offset_s, max_gap_s)
        raw = pd.concat([raw.drop(columns=[f for f in fields if f in raw]), synced], axis=1)
        nm = name or (Path(gps_path).stem if not isinstance(gps_path, (bytes, bytearray)) else "ride")
        return cls._from_raw(raw, laps, disc, ambient, drop_stale, nm)

    @classmethod
    def _from_raw(cls, raw: pd.DataFrame, laps: pd.DataFrame, disc, ambient, drop_stale, name) -> "Ride":
        d = raw.copy()
        t0 = d["timestamp"].iloc[0]
        d["t_min"] = (d["timestamp"] - t0).dt.total_seconds() / 60
        laps = pd.DataFrame({"start_min": (laps["start"] - t0).dt.total_seconds() / 60,
                             "end_min": (laps["start"] - t0).dt.total_seconds() / 60 + laps["elapsed_s"] / 60,
                             "distance_m": laps["distance_m"]}) if len(laps) else None

        # Distance: FIT distance (wheel sensor or GPS), else GPS, else integrate speed
        if d["distance"].notna().sum() > 1:
            dist_m = d["distance"].interpolate(limit_direction="both")
        elif d["lat"].notna().sum() > 1:
            lat, lon = d["lat"].interpolate(limit_direction="both"), d["lon"].interpolate(limit_direction="both")
            step = _haversine_m(lat.shift(), lon.shift(), lat, lon).fillna(0)
            dist_m = step.cumsum()
        else:
            dt = d["timestamp"].diff().dt.total_seconds().fillna(0)
            dist_m = (d["speed"].fillna(0) * dt).cumsum()
        d["dist_km"] = (dist_m - dist_m.iloc[0]) / 1000
        d["speed_kmh"] = d["speed"] * 3.6

        for want, col in (("disc", disc), ("amb", ambient)):
            if col and col in d:
                s = d[col].astype(float)
                if drop_stale and "sensor_ok" in d:
                    s = s.where(d["sensor_ok"] != 0)
                d[f"{want}_raw"] = s
            else:
                if col:
                    print(f"Note: field '{col}' not found. Available: {cls.temperature_fields(raw)}")
                d[f"{want}_raw"] = np.nan

        return cls(df=d, name=name, disc_field=disc if disc in raw else None,
                   amb_field=ambient if ambient in raw else None, laps=laps)

    @staticmethod
    def temperature_fields(path_or_df) -> list[str]:
        """Developer fields in the file (candidate temperature fields)."""
        df = read_fit(path_or_df) if isinstance(path_or_df, (str, Path, bytes, bytearray)) else path_or_df
        std = {"timestamp", "lat", "lon", "speed", "power", "distance", "altitude", "cadence",
               "heart_rate", "sensor_ok"}
        return [c for c in df.columns if c not in std and df[c].notna().any()]

    # ---------- helpers
    @property
    def has_power(self) -> bool:
        return bool(self.df["power"].notna().any() and (self.df["power"].fillna(0) > 0).any())

    @property
    def has_speed(self) -> bool:
        return bool(self.df["speed"].notna().any())

    @property
    def has_altitude(self) -> bool:
        return bool(self.df["altitude"].notna().sum() > 1)

    @property
    def has_gps(self) -> bool:
        return bool(self.df["lat"].notna().any())

    def _xcol(self, x: str) -> str:
        return {"time": "t_min", "distance": "dist_km", "clock": "timestamp"}[x]

    def x_limits(self, x: str = "time") -> tuple[float, float]:
        col = self.df["t_min" if x == "clock" else self._xcol(x)]
        return float(col.min()), float(col.max())

    def window(self, x: str = "time", xrange: tuple[float, float] | None = None,
               disc_offset: float | None = None, amb_offset: float | None = None) -> pd.DataFrame:
        """The selected part of the ride with offsets applied (columns disc_C, amb_C).
        For x='clock', xrange is still given in elapsed minutes."""
        d = self.df
        if xrange is not None:
            col = d["t_min"] if x == "clock" else d[self._xcol(x)]
            d = d[(col >= xrange[0]) & (col <= xrange[1])]
        d = d.copy()
        d["disc_C"] = d["disc_raw"] + (self.disc_offset if disc_offset is None else disc_offset)
        d["amb_C"] = d["amb_raw"] + (self.amb_offset if amb_offset is None else amb_offset)
        return d

    def summary(self, x: str = "time", xrange=None) -> pd.DataFrame:
        """Min / mean / max of the main channels in the selected window."""
        w = self.window(x, xrange)
        cols = {"disc_C": "Disc °C", "amb_C": "Ambient °C", "speed_kmh": "Speed km/h", "power": "Power W"}
        out = {lab: w[c].agg(["min", "mean", "max"]) for c, lab in cols.items() if w[c].notna().any()}
        res = pd.DataFrame(out).T.round(2)
        res.loc["Window", ["min", "max"]] = [round(w["t_min"].min(), 2), round(w["t_min"].max(), 2)]
        return res.rename(index={"Window": "Window (min)"})

    # ---------- plots
    def plot(self, x: str = "time", xrange: tuple[float, float] | None = None, speed: bool = True,
             power: bool = True, disc: bool = True, ambient: bool = True,
             disc_offset: float | None = None, amb_offset: float | None = None,
             power_smooth_s: int = 1, elevation: bool = False, height: int = 520,
             show: bool = True) -> go.Figure:
        """Temperatures vs time/distance, with optional speed, power and elevation on extra right-hand axes.
        x: 'time' (elapsed min), 'distance' (km) or 'clock' (time of day).
        xrange: (start, end) in minutes or km. power_smooth_s: rolling average window."""
        w = self.window(x, xrange, disc_offset, amb_offset)
        xv = w[self._xcol(x)]
        fig = go.Figure()
        if disc and w["disc_C"].notna().any():
            fig.add_trace(go.Scatter(x=xv, y=w["disc_C"], name="Disc °C", line=dict(color=DISC_COLOUR, width=2)))
        if ambient and w["amb_C"].notna().any():
            fig.add_trace(go.Scatter(x=xv, y=w["amb_C"], name="Ambient °C", line=dict(color=AMB_COLOUR, width=2)))

        right_axes = []
        if speed and self.has_speed:
            right_axes.append(("speed", "Speed (km/h)", w["speed_kmh"], SPEED_COLOUR))
        if power and self.has_power:
            p = w["power"]
            if power_smooth_s > 1:
                p = p.rolling(power_smooth_s, center=True, min_periods=1).mean()
            right_axes.append(("power", "Power (W)", p, POWER_COLOUR))
        if elevation and self.has_altitude:
            right_axes.append(("elevation", "Elevation (m)", w["altitude"], ELEV_COLOUR))

        layout = dict(
            height=height, hovermode="x unified", template="plotly_white",
            title=f"{self.name} – temperatures" + (f" ({x} {xrange[0]:.1f}–{xrange[1]:.1f})" if xrange else ""),
            xaxis=dict(title=X_LABELS[x], domain=[0, 1 - 0.07 * max(len(right_axes) - 1, 0)]),
            yaxis=dict(title="Temperature (°C)"),
            legend=dict(orientation="h", y=-0.18),
            margin=dict(l=60, r=70 + 70 * max(len(right_axes) - 1, 0), t=50, b=40),
        )
        for i, (key, title, series, colour) in enumerate(right_axes):
            ax = f"y{i + 2}"
            fig.add_trace(go.Scatter(x=xv, y=series, name=title, yaxis=ax,
                                     line=dict(color=colour, width=1.3), opacity=0.8))
            spec = dict(title=dict(text=title, font=dict(color=colour)), tickfont=dict(color=colour),
                        overlaying="y", side="right", showgrid=False, tickmode="auto")
            if i > 0:
                spec.update(anchor="free", position=1.0, autoshift=True)
            layout[f"yaxis{i + 2}"] = spec
        fig.update_layout(**layout)
        if show:
            fig.show()
        return fig

    def local_xy(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """East and north distance (m) of each row from the ride's first GPS point."""
        start = self.df.dropna(subset=["lat", "lon"]).iloc[0]
        r = 6371000.0
        lat0 = np.radians(start["lat"])
        x = r * np.cos(lat0) * np.radians(frame["lon"].values - start["lon"])
        y = r * np.radians(frame["lat"].values - start["lat"])
        return x, y

    MAP_COLOURS = {"disc": "Disc °C", "ambient": "Ambient °C", "rise": "Disc − ambient (K)",
                   "speed": "Speed km/h", "power": "Power W", "q_brake": "Q_brake W"}
    # q_brake needs a 'q_brake_W' column in df (braking power into the disc, added by the app from brakeheat)

    def map_frame(self, x: str = "time", xrange=None, colour_by: str = "disc",
                  disc_offset: float | None = None, amb_offset: float | None = None):
        """Rows drawn as coloured markers on the map (in marker order), their colour values
        and the colour label. Marker i on the map is row i of the returned frame."""
        w = self.window(x, xrange, disc_offset, amb_offset).dropna(subset=["lat", "lon"])
        if colour_by == "q_brake":
            series = w["q_brake_W"] if "q_brake_W" in w else pd.Series(np.nan, index=w.index)
        else:
            series = {"disc": w["disc_C"], "ambient": w["amb_C"], "rise": w["disc_C"] - w["amb_C"],
                      "speed": w["speed_kmh"], "power": w["power"]}[colour_by]
        keep = series.notna()
        return w[keep], series[keep], self.MAP_COLOURS[colour_by]

    def map(self, x: str = "time", xrange: tuple[float, float] | None = None, colour_by: str = "disc",
            disc_offset: float | None = None, amb_offset: float | None = None,
            cmin: float | None = None, cmax: float | None = None, colorscale: str = "plasma",
            point_size: int = 6, height: int = 560, style: str = "open-street-map",
            basemap: bool = True, xy_units: str | None = None, width_px: int = 1000,
            show: bool = True) -> go.Figure:
        """Route map coloured by disc temperature (colour_by='disc'), ambient ('ambient'),
        disc − ambient ('rise'), speed or power. The selected window is highlighted on top of
        the full route in grey.
        basemap=False draws the route on plain axes in metres/km east and north of the start
        (no map tiles, works offline). xy_units: 'm', 'km' or None (automatic).
        width_px: roughly how wide the map will be drawn, so the tile map's zoom fits the route."""
        if not self.has_gps:
            raise ValueError("This ride has no GPS positions.")
        w, c, label = self.map_frame(x, xrange, colour_by, disc_offset, amb_offset)
        ok = pd.Series(True, index=w.index)
        full = self.df.dropna(subset=["lat", "lon"])
        if not basemap:
            # Local east/north distances from the start of the ride (equirectangular projection,
            # accurate to well under 0.1 % over the size of a ride).
            zw = w if len(w) else full                    # nothing to colour (e.g. no disc data): fit the route
            wx_m, wy_m = self.local_xy(zw)
            span_m = max(np.ptp(wx_m), np.ptp(wy_m)) if len(zw) else 0.0
            unit = xy_units or ("km" if span_m > 2000 else "m")     # metres when zoomed in
            k = 1000.0 if unit == "km" else 1.0
            fx, fy = (a / k for a in self.local_xy(full))
            wx, wy = (a / k for a in self.local_xy(w))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fx, y=fy, mode="lines",
                                     line=dict(color="#9e9e9e", width=3), hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=wx, y=wy, mode="markers",
                marker=dict(size=point_size, color=c[ok], colorscale=colorscale, cmin=cmin, cmax=cmax,
                            colorbar=dict(title=label)),
                customdata=np.stack([w.loc[ok, "t_min"], w.loc[ok, "dist_km"], c[ok]], axis=-1),
                hovertemplate="%{x:.0f} " + unit + " E, %{y:.0f} " + unit + " N<br>"
                              "%{customdata[0]:.1f} min · %{customdata[1]:.2f} km ridden<br>"
                              + label + ": %{customdata[2]:.1f}<extra></extra>"
                              if unit == "m" else
                              "%{x:.2f} km E, %{y:.2f} km N<br>"
                              "%{customdata[0]:.1f} min · %{customdata[1]:.2f} km ridden<br>"
                              + label + ": %{customdata[2]:.1f}<extra></extra>"))
            # zoom to the selected window (with a margin); the full route stays visible around it
            zx, zy = (a / k for a in self.local_xy(zw))
            x0, x1, y0, y1 = zx.min(), zx.max(), zy.min(), zy.max()
            pad = 0.15 * max(x1 - x0, y1 - y0, 20 / k)
            fig.update_layout(height=height, template="plotly_white", showlegend=False,
                              title=f"{self.name} – {label}", meta=dict(xy_unit_m=k),  # metres per axis unit
                              xaxis=dict(title=f"East of start ({unit})", range=[x0 - pad, x1 + pad],
                                         zeroline=False),
                              yaxis=dict(title=f"North of start ({unit})", range=[y0 - pad, y1 + pad],
                                         scaleanchor="x", scaleratio=1, zeroline=False))
            if show:
                fig.show()
            return fig
        fig = go.Figure()
        fig.add_trace(go.Scattermap(lat=full["lat"], lon=full["lon"], mode="lines",
                                    line=dict(color="#9e9e9e", width=3), name="full route", hoverinfo="skip"))
        fig.add_trace(go.Scattermap(
            lat=w.loc[ok, "lat"], lon=w.loc[ok, "lon"], mode="markers", name=label,
            marker=dict(size=point_size, color=c[ok], colorscale=colorscale, cmin=cmin, cmax=cmax,
                        colorbar=dict(title=label)),
            customdata=np.stack([w.loc[ok, "t_min"], w.loc[ok, "dist_km"], c[ok]], axis=-1),
            hovertemplate="%{customdata[0]:.1f} min · %{customdata[1]:.2f} km<br>"
                          + label + ": %{customdata[2]:.1f}<extra></extra>"))
        # zoom to the selected window (the whole route if nothing in it can be coloured, e.g. no disc data)
        zw = w if len(w) else full
        lat0, lat1 = zw["lat"].min(), zw["lat"].max()
        lon0, lon1 = zw["lon"].min(), zw["lon"].max()
        # Web-Mercator zoom z shows 512·2^z px per 360° of longitude; fit both directions, with a margin
        coslat = np.cos(np.radians((lat0 + lat1) / 2))
        dlon, dlat = max(lon1 - lon0, 1e-4), max(lat1 - lat0, 1e-4) / coslat
        plot_h = max(height - 40, 100)
        zoom = float(np.clip(np.log2(min(width_px / dlon, plot_h / dlat) * 360 / 512) - 0.45, 3, 17))
        fig.update_layout(map=dict(style=style, zoom=zoom, center=dict(lat=(lat0 + lat1) / 2, lon=(lon0 + lon1) / 2)),
                          height=height, margin=dict(l=0, r=0, t=40, b=0), showlegend=False,
                          title=f"{self.name} – {label}")
        if show:
            fig.show()
        return fig

    # ---------- interactive
    def explore(self, x: str = "time", map_colour_by: str = "disc"):
        """Interactive explorer (needs ipywidgets): x-axis choice, region slider, speed/power
        toggles, sensor offsets, and a temperature-coloured map of the selected region."""
        import ipywidgets as W
        from IPython.display import display

        x_dd = W.ToggleButtons(options=[("Time", "time"), ("Distance", "distance"), ("Clock", "clock")],
                               value=x, description="X axis")
        lo, hi = self.x_limits(x)
        rng = W.FloatRangeSlider(value=(lo, hi), min=lo, max=hi, step=max((hi - lo) / 1000, 0.01),
                                 description="Region", readout_format=".2f", continuous_update=False,
                                 layout=W.Layout(width="95%"))
        unit = W.Label("min")
        sp = W.Checkbox(value=self.has_speed, description="Speed", disabled=not self.has_speed, indent=False)
        pw = W.Checkbox(value=self.has_power, description="Power" + ("" if self.has_power else " (none)"),
                        disabled=not self.has_power, indent=False)
        psm = W.BoundedIntText(value=1, min=1, max=120, description="Power avg (s)",
                               style={"description_width": "initial"}, layout=W.Layout(width="160px"))
        doff = W.FloatText(value=self.disc_offset, step=0.1, description="Disc offset °C",
                           style={"description_width": "initial"}, layout=W.Layout(width="200px"))
        aoff = W.FloatText(value=self.amb_offset, step=0.1, description="Ambient offset °C",
                           style={"description_width": "initial"}, layout=W.Layout(width="220px"))
        show_map = W.Checkbox(value=self.has_gps, description="Map", disabled=not self.has_gps, indent=False)
        map_by = W.Dropdown(options=[("Disc temp", "disc"), ("Ambient temp", "ambient"),
                                     ("Disc − ambient", "rise"), ("Speed", "speed"), ("Power", "power")],
                            value=map_colour_by, description="Colour by", layout=W.Layout(width="230px"))
        tiles = W.Checkbox(value=True, description="Map tiles", indent=False,
                           tooltip="Untick to draw the route without a background map (works offline)")
        reset = W.Button(description="Full ride", icon="expand")
        out_plot, out_map, out_stats = W.Output(), W.Output(), W.Output()
        busy = {"on": False}

        def draw(*_):
            if busy["on"]:
                return
            self.disc_offset, self.amb_offset = float(doff.value), float(aoff.value)
            xr = tuple(rng.value)
            out_plot.clear_output(wait=True)
            with out_plot:
                self.plot(x=x_dd.value, xrange=xr, speed=sp.value, power=pw.value, power_smooth_s=psm.value)
            out_stats.clear_output(wait=True)
            with out_stats:
                display(self.summary(x_dd.value, xr))
            out_map.clear_output(wait=True)
            if show_map.value:
                with out_map:
                    self.map(x=x_dd.value, xrange=xr, colour_by=map_by.value, basemap=tiles.value)

        def on_axis(change):
            lo_, hi_ = self.x_limits(change["new"])
            unit.value = "km" if change["new"] == "distance" else "min"
            busy["on"] = True                            # don't redraw for every intermediate change
            try:
                rng.max = max(hi_, rng.max)
                rng.min = lo_
                rng.value = (lo_, hi_)
                rng.max = hi_
                rng.step = max((hi_ - lo_) / 1000, 0.01)
            finally:
                busy["on"] = False
            draw()

        def on_reset(_):
            rng.value = (rng.min, rng.max)

        x_dd.observe(on_axis, names="value")
        reset.on_click(on_reset)
        for wdg in (rng, sp, pw, psm, doff, aoff, show_map, map_by, tiles):
            wdg.observe(draw, names="value")

        controls = W.VBox([
            x_dd,
            W.HBox([rng, unit, reset]),
            W.HBox([sp, pw, psm, doff, aoff]),
            W.HBox([show_map, map_by, tiles]),
        ])
        display(controls, out_plot, out_stats, out_map)
        draw()
        self._widgets = dict(x=x_dd, range=rng, speed=sp, power=pw, power_avg=psm, disc_offset=doff,
                             amb_offset=aoff, show_map=show_map, map_by=map_by, tiles=tiles)

    # ---------- export
    def to_csv(self, path: str | Path, x: str = "time", xrange=None) -> Path:
        """Save the selected window (with offsets applied) to CSV."""
        cols = ["timestamp", "t_min", "dist_km", "lat", "lon", "speed_kmh", "power", "altitude",
                "disc_raw", "amb_raw", "disc_C", "amb_C"]
        w = self.window(x, xrange)
        w[[c for c in cols if c in w]].to_csv(path, index=False)
        return Path(path)

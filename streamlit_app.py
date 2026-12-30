"""Streamlit front-end for ridetemp: disc & ambient temperature from a Garmin FIT file.

Run:  streamlit run streamlit_app.py

Zoom by selecting:
  * drag across the temperature plot (box select) → both plots zoom to that time/distance
  * box- or lasso-select points on the map        → both plots zoom to those points
  * "Undo" undoes the last zoom, "Full ride" resets
  * ◀ ▶ next to Start / End move that end of the region by one recorded point
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from aero import (FIT_PARAMS, AeroParams, AltimeterLag, ChungAnalysis, ChungInputs, ChungResult, ClimbCriteria,
                  PowerMeterCalibrator, Weather)
from brakeheat import MATERIALS, AmbientFromDisc, BrakeHeatEstimator, BrakeHeatResult, Cooling, DiscModel, InverseSettings
from laps import LapDetector, lap_table, rider_energy_kJ
from terrain import SOURCES as DEM_SOURCES, TerrainElevation
from garmin_api import GarminAPIError, GarminPersonalAPI, find_saved_key
from ridetemp import DISC_COLOUR, POWER_COLOUR, SPEED_COLOUR, Ride, estimate_clock_offset, read_fit

APP_DIR = Path(__file__).resolve().parent
SAMPLE = APP_DIR / "sample_ride.fit"
AXES = {"time": "Elapsed time (min)", "distance": "Distance (km)", "clock": "Time of day"}


# ====================================================================== settings
@dataclass
class Settings:
    """Everything the user sets in the sidebar."""
    x: str = "time"
    speed: bool = True
    power: bool = True
    elevation: bool = True
    power_avg: int = 1               # power smoothing (s); no longer a sidebar control
    disc_offset: float = 0.0
    amb_offset: float = 0.0
    show_map: bool = True
    map_side: bool = True
    map_colour: str = "disc"
    tiles: bool = True
    wind_arrows: bool = True
    fix_scale: bool = False
    cmin: float | None = None
    cmax: float | None = None
    brake: bool = True
    mass_kg: float = 85.0
    aero: bool = True


# ====================================================================== region / zoom state
class Region:
    """The selected part of the ride, stored in elapsed minutes (independent of the x-axis
    choice) with a zoom history. Lives in st.session_state so it survives reruns."""

    KEY = "region_state"

    def __init__(self, ride: Ride):
        self.ride = ride
        self.t_full = (float(ride.df["t_min"].min()), float(ride.df["t_min"].max()))
        state = st.session_state.get(self.KEY)
        if state is None or state.get("ride") != ride.name or state.get("full") != self.t_full:
            state = {"ride": ride.name, "full": self.t_full, "range": self.t_full, "history": [], "version": 0}
            st.session_state[self.KEY] = state
        self.state = state

    # ---- canonical (minutes)
    @property
    def t_range(self) -> tuple[float, float]:
        return tuple(self.state["range"])

    @property
    def version(self) -> int:
        """Changes on every zoom; used to give charts fresh keys (clears old selections)."""
        return self.state["version"]

    @property
    def is_full(self) -> bool:
        return np.allclose(self.t_range, self.t_full)

    def set(self, t0: float, t1: float, remember: bool = True):
        t0, t1 = sorted((float(t0), float(t1)))
        t0, t1 = max(t0, self.t_full[0]), min(t1, self.t_full[1])
        if t1 - t0 < 1 / 60:                       # need at least ~1 s
            return
        if remember:
            self.state["history"].append(self.t_range)
        self.state["range"] = (t0, t1)
        self.state["version"] += 1

    def back(self):
        if self.state["history"]:
            self.state["range"] = self.state["history"].pop()
            self.state["version"] += 1

    def reset(self):
        if not self.is_full:
            self.set(*self.t_full)

    def nudge(self, edge: str, step: int):
        """Move the start or end of the region to the next (+1) or previous (−1) recorded sample.
        Not added to the zoom history (it would fill up with single steps)."""
        t = self.ride.df["t_min"].values
        t0, t1 = self.t_range
        eps = 1e-9
        if edge == "start":
            i = (np.searchsorted(t, t0 + eps, side="left") if step > 0          # first sample after t0
                 else np.searchsorted(t, t0 - eps, side="left") - 1)          # last sample before t0
            j_end = np.searchsorted(t, t1 + eps, side="right") - 1             # last sample in region
            if 0 <= i < j_end:                                                 # keep ≥ 2 samples
                self.state["range"] = (float(t[i]), t1)
                self.state["version"] += 1
        else:
            j = (np.searchsorted(t, t1 + eps, side="right") if step > 0         # first sample after t1
                 else np.searchsorted(t, t1 - eps, side="right") - 1)          # last sample before t1
            i_start = np.searchsorted(t, t0 - eps, side="left")                # first sample in region
            if i_start < j < len(t):
                self.state["range"] = (t0, float(t[j]))
                self.state["version"] += 1

    def edge_info(self, x: str) -> tuple[str, str]:
        """Human-readable start and end of the region on the current axis."""
        t0, t1 = self.t_range
        a0, a1 = self.to_axis(x)
        clock = [(self.ride.df["timestamp"].iloc[0] + pd.Timedelta(minutes=v)).strftime("%H:%M:%S") for v in (t0, t1)]
        if x == "distance":
            return f"{a0:.3f} km · {clock[0]}", f"{a1:.3f} km · {clock[1]}"
        return f"{a0:.2f} min · {clock[0]}", f"{a1:.2f} min · {clock[1]}"

    # ---- conversion to the plotted axis
    def _dist_at(self, t: float) -> float:
        d = self.ride.df
        return float(np.interp(t, d["t_min"], d["dist_km"]))

    def _time_at(self, km: float) -> float:
        d = self.ride.df
        dist = np.maximum.accumulate(d["dist_km"].fillna(0).values)   # monotonic for interp
        return float(np.interp(km, dist, d["t_min"]))

    def to_axis(self, x: str, t_range=None) -> tuple[float, float]:
        t0, t1 = t_range or self.t_range
        if x == "distance":
            return self._dist_at(t0), self._dist_at(t1)
        return t0, t1                               # 'time' and 'clock' use minutes

    def from_axis(self, x: str, a0: float, a1: float) -> tuple[float, float]:
        if x == "distance":
            return self._time_at(a0), self._time_at(a1)
        return a0, a1

    def axis_limits(self, x: str) -> tuple[float, float]:
        return self.to_axis(x, self.t_full)


# ====================================================================== data sources
class FitSource:
    """Where a FIT file comes from. render() draws its controls and returns (bytes, name) or None."""
    label = "?"

    def render(self) -> tuple[bytes, str] | None:
        raise NotImplementedError

    def empty_message(self) -> str:
        return "Choose a ride to start."


class UploadSource(FitSource):
    label = "Upload a FIT file"

    def render(self):
        up = st.sidebar.file_uploader("FIT file (Garmin Connect → ⚙ → Export Original)", type=["fit"])
        return (up.getvalue(), Path(up.name).stem) if up is not None else None

    def empty_message(self):
        return "Upload a FIT file in the sidebar to start."


class SampleSource(FitSource):
    label = "Synthetic sample"

    def render(self):
        return (SAMPLE.read_bytes(), SAMPLE.stem) if SAMPLE.exists() else None


class GarminSource(FitSource):
    """Garmin Connect Personal API: key → activity list with filters → pick a row → FIT file."""
    label = "Garmin Connect"
    STATE = "garmin_state"
    CYCLING_HINTS = ("cycl", "bik", "ride")

    def __init__(self):
        st.session_state.setdefault(self.STATE, {"api": None, "activities": None, "fetched": 0,
                                                 "selected": None, "files": {}, "error": None})
        self.state = st.session_state[self.STATE]

    # ---- connection
    def _key_input(self) -> str | None:
        saved = find_saved_key()
        if saved:
            st.sidebar.caption("Using the key from `GARMIN_API_KEY` / `~/.garmin_personal_api_key`.")
            return saved
        return st.sidebar.text_input("Personal API key", type="password", key="garmin_key",
                                     help="Garmin Connect (web) → Settings → Personal API token. "
                                          "Kept only in this browser session.") or None

    def _connect(self, key: str, limit: int):
        try:
            api = GarminPersonalAPI(key)
            api.token()
            self.state.update(api=api, activities=api.list_activities(limit=limit), fetched=limit,
                              selected=None, error=None)
        except (GarminAPIError, Exception) as e:
            self.state.update(api=None, error=str(e))

    def _load_more(self, limit: int):
        api = self.state["api"]
        try:
            more = api.list_activities(limit=limit, start=self.state["fetched"])
            self.state["activities"] = (pd.concat([self.state["activities"], more])
                                        .drop_duplicates("activity_id").reset_index(drop=True))
            self.state["fetched"] += limit
            self.state["error"] = None if len(more) else "No more activities."
        except Exception as e:
            self.state["error"] = str(e)

    # ---- activity search
    def _filters(self, acts: pd.DataFrame) -> pd.DataFrame:
        c = st.columns([3, 3, 3, 3])
        text = c[0].text_input("Name contains", key="g_name")
        types = sorted(t for t in acts["type"].dropna().unique())
        default = [t for t in types if any(h in t.lower() for h in self.CYCLING_HINTS)] or types
        chosen = c[1].multiselect("Type", types, default=default, key="g_types")
        dates = acts["start_local"].dropna()
        d0, d1 = (dates.min().date(), dates.max().date()) if len(dates) else (None, None)
        rng = c[2].date_input("Date range", value=(d0, d1), key=f"g_dates_{d0}_{d1}") if d0 else None
        dmax = float(max(acts["distance_km"].max(), 1.0))
        dist = c[3].slider("Distance (km)", 0.0, round(dmax + 0.5, 1), (0.0, round(dmax + 0.5, 1)),
                           key=f"g_dist_{dmax}")

        f = acts.copy()
        if text:
            f = f[f["name"].fillna("").str.contains(text, case=False, regex=False)]
        if chosen:
            f = f[f["type"].isin(chosen)]
        if rng and isinstance(rng, tuple) and len(rng) == 2:
            day = f["start_local"].dt.date
            f = f[(day >= rng[0]) & (day <= rng[1])]
        f = f[(f["distance_km"] >= dist[0]) & (f["distance_km"] <= dist[1])]
        return f.reset_index(drop=True)

    def _fit_for(self, activity_id: int) -> bytes | None:
        files = self.state["files"]
        if activity_id not in files:
            try:
                with st.spinner(f"Downloading activity {activity_id}…"):
                    files[activity_id] = self.state["api"].download_fit_bytes(activity_id)
            except Exception as e:
                st.error(f"Download failed: {e}")
                return None
        return files[activity_id]

    def render(self):
        sb = st.sidebar
        key = self._key_input()
        limit = sb.select_slider("Activities per request", [20, 50, 100, 200], value=50, key="g_limit")
        c1, c2 = sb.columns(2)
        c1.button("Connect" if self.state["api"] is None else "Refresh list", disabled=not key,
                  on_click=self._connect, args=(key, limit), width="stretch")
        c2.button("Load more", disabled=self.state["api"] is None, on_click=self._load_more,
                  args=(limit,), width="stretch")
        if self.state["error"]:
            sb.warning(self.state["error"])

        acts = self.state["activities"]
        if acts is None:
            return None
        sel = self.state["selected"]
        with st.expander(f"Garmin Connect activities ({len(acts)} fetched)", expanded=sel is None):
            shown = self._filters(acts)
            event = st.dataframe(
                shown, hide_index=True, on_select="rerun", selection_mode="single-row",
                key="g_table", height=min(420, 38 + 35 * max(len(shown), 1)),
                column_config={
                    "activity_id": st.column_config.NumberColumn("activity_id", format="%d"),
                    "start_local": st.column_config.DatetimeColumn("start_local", format="YYYY-MM-DD HH:mm"),
                    "distance_km": st.column_config.NumberColumn("distance_km", format="%.2f"),
                    "duration_min": st.column_config.NumberColumn("duration_min", format="%.1f"),
                })
            rows = event.selection.rows if event and event.selection else []
            if rows and rows[0] < len(shown):
                pick = shown.iloc[rows[0]]
                self.state["selected"] = (int(pick["activity_id"]), str(pick["name"]))
            st.caption(f"{len(shown)} of {len(acts)} shown · click a row to load it. "
                       "Use *Load more* in the sidebar for older activities.")
        if not self.state["selected"]:
            return None
        aid, name = self.state["selected"]
        data = self._fit_for(aid)
        return (data, f"{name} ({aid})") if data else None

    def empty_message(self):
        if self.state["api"] is None:
            return "Enter your Garmin Personal API key in the sidebar and press **Connect**."
        return "Pick an activity in the table to load it."


def x_values(app: "RideTempApp", t_s):
    """Seconds since the ride start → values on the chosen x axis (min, km or time of day)."""
    x, d = app.settings.x, app.ride.df
    t_s = np.asarray(t_s, float)
    if x == "distance":
        return np.interp(t_s / 60, d["t_min"], d["dist_km"])
    if x == "clock":
        return d["timestamp"].iloc[0] + pd.to_timedelta(t_s, unit="s")
    return t_s / 60


# ====================================================================== braking energy
Q_COLOUR = "#ff7f0e"
ELEV_COLOUR = "#8c564b"
RING_COLOUR = "#9467bd"
FIT_COLOUR = "#111111"


@st.cache_data(show_spinner="Finding laps…", max_entries=16)
def _auto_lap_point(track: pd.DataFrame, det: LapDetector):
    return det.auto_point(track)


@st.cache_data(show_spinner="Solving the inverse heat problem…", max_entries=8)
def _estimate_brake_heat(t_s: np.ndarray, v_ms: np.ndarray, disc_C: np.ndarray, amb, alt,
                         model: DiscModel, inv: InverseSettings) -> BrakeHeatResult:
    return BrakeHeatEstimator(model, inv).estimate(t_s, v_ms, disc_C, amb, alt)


class BrakeEnergySection:
    """Energy into the disc from the inverse heat model (brakeheat.py): model settings, the
    recovered Q_brake(t) and braking events.
    The inversion runs on the whole ride (cached), so zooming only re-slices the result."""

    P = "bh_"                                     # session-state key prefix
    D = DiscModel()
    DEFAULTS = {
        "material": "stainless", "ring_mass_g": D.ring_mass_g, "ring_area_cm2": D.ring_area_cm2,
        "n_spokes": D.n_spokes, "spoke_length_mm": D.spoke_length_mm, "spoke_width_mm": D.spoke_width_mm,
        "thickness_mm": D.thickness_mm, "sensor_mm": D.sensor_mm, "sensor_tau_s": D.sensor_tau_s,
        "h_still": D.cooling.h_still, "h_30": D.cooling.h_30, "exponent": D.cooling.exponent,
        "smoothing": InverseSettings().smoothing, "constrain": True, "block_cooling": True, "amb_mode": "disc", "amb_const": 15.0,   # amb_const: per ride
        "amb_rate": 0.5,                          # "From settled disc": max fall rate (°C/min) counted as settled
        "threshold_W": 30.0,
        # calibration: ticked = fixed (not iterated)
        "fix_h_still": False, "fix_h_30": False, "fix_sensor_mm": False,
    }
    CALIB_PARAMS = {"h_still": ("h_still", "W/m²K", 1), "h_30": ("h_30", "W/m²K", 1),
                    "sensor_mm": ("distance from track", "mm", 2)}
    SMOOTHING = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

    def __init__(self, app: "RideTempApp"):
        self.app = app
        for k, v in self.DEFAULTS.items():
            st.session_state.setdefault(self.P + k, v)
        # default constant ambient: the coolest spoke reading of this ride (set again for each new ride)
        if st.session_state.get(self.P + "amb_keep"):            # just loaded from a parameters file
            st.session_state.pop(self.P + "amb_keep")
            st.session_state[self.P + "amb_ride"] = app.ride.name
        elif st.session_state.get(self.P + "amb_ride") != app.ride.name:
            st.session_state[self.P + "amb_ride"] = app.ride.name
            st.session_state[self.P + "amb_const"] = self.ambient_default()

    def ambient_default(self) -> float:
        disc = self.app.ride.df["disc_raw"] + self.app.settings.disc_offset
        return float(np.clip(round(disc.min(), 2), -30, 50)) if disc.notna().any() else 15.0

    # ------------------------------------------------------------------ state helpers
    def _get(self, k):
        return st.session_state[self.P + k]

    def model(self) -> DiscModel:
        g = self._get
        return DiscModel(
            material=MATERIALS[g("material")],
            cooling=Cooling(h_still=float(g("h_still")), h_30=float(g("h_30")), exponent=float(g("exponent"))),
            ring_mass_g=float(g("ring_mass_g")), ring_area_cm2=float(g("ring_area_cm2")),
            n_spokes=int(g("n_spokes")), spoke_length_mm=float(g("spoke_length_mm")),
            spoke_width_mm=float(g("spoke_width_mm")), thickness_mm=float(g("thickness_mm")),
            sensor_mm=float(min(g("sensor_mm"), g("spoke_length_mm"))), sensor_tau_s=float(g("sensor_tau_s")))

    def inverse_settings(self) -> InverseSettings:
        return InverseSettings(smoothing=float(self._get("smoothing")), constrain=bool(self._get("constrain")),
                               block_cooling=bool(self._get("block_cooling")))

    def ambient_points(self) -> pd.DataFrame:
        """'From settled disc' ambient measurements over the whole ride (t_s, amb_C), disc offset applied."""
        d = self.app.ride.df
        return AmbientFromDisc(float(self._get("amb_rate"))).measurements(
            (d["t_min"] * 60).to_numpy(), (d["disc_raw"] + self.app.settings.disc_offset).to_numpy())

    def _inputs(self, t_range_min=None):
        """(t_s, v, disc, ambient, altitude) for the whole ride, or one region, with offsets applied."""
        s, r = self.app.settings, self.app.ride
        w = r.window("time", t_range_min, s.disc_offset, s.amb_offset)
        mode = self._get("amb_mode")
        if mode == "sensor" and w["amb_C"].notna().any():
            amb = w["amb_C"].to_numpy()
        elif mode == "disc" and len(pts := self.ambient_points()):
            amb = AmbientFromDisc.curve(pts, (w["t_min"] * 60).to_numpy())
        else:
            amb = float(self._get("amb_const"))
        alt = w["altitude"].to_numpy() if w["altitude"].notna().sum() > 1 else None
        return ((w["t_min"] * 60).to_numpy(), w["speed"].fillna(0).to_numpy(), w["disc_C"].to_numpy(), amb, alt)

    # ------------------------------------------------------------------ callbacks
    def _calibrate(self):
        t0, t1 = self.app.region.t_range
        if t1 - t0 < 5:
            st.session_state[self.P + "calib_msg"] = ("warning", "Select at least 5 minutes with clear stops "
                                                                 "and cooling periods to calibrate.")
            return
        params = tuple(k for k in self.CALIB_PARAMS if not self._get("fix_" + k))
        if not params:
            st.session_state[self.P + "calib_msg"] = ("warning", "All three are fixed – untick at least one "
                                                                 "of h_still, h_30 and distance from track.")
            return
        est = BrakeHeatEstimator(self.model(), self.inverse_settings())
        bar = st.progress(0.0, "Calibrating…")
        try:
            model, hist = est.calibrate(*self._inputs((t0, t1)), params=params, max_evals=40 + 25 * len(params),
                                        progress=lambda i, n, h: bar.progress(min(i / n, 1.0),
                                                                              f"Calibrating… fit {h['rms_K']:.3f} K"))
        except Exception as e:
            st.session_state[self.P + "calib_msg"] = ("error", f"Calibration failed: {e}")
            return
        finally:
            bar.empty()
        before = hist.iloc[0]
        best = hist.loc[hist["cost"].idxmin()]
        parts, kept, limits = [], [], []
        for k, (label, unit, nd) in self.CALIB_PARAMS.items():
            val = float(BrakeHeatEstimator.get_param(model, k))
            if k in params:
                st.session_state[self.P + k] = round(val, 2)
                parts.append(f"{label} {val:.{nd}f} {unit}")
                lo, hi = BrakeHeatEstimator.CALIBRATABLE[k]
                hi = hi or model.spoke_length_mm
                if val <= lo * 1.02 or val >= hi * 0.98:
                    limits.append(label)
            else:
                kept.append(f"{label} {val:.{nd}f}")
        text = (f"Calibrated on {t0:.1f}–{t1:.1f} min: " + ", ".join(parts)
                + (f" (fixed: {', '.join(kept)})" if kept else "") + ". "
                f"Fit {before['rms_K']:.3f} → {best['rms_K']:.3f} K; region energy {before['energy_kJ']:.1f} → "
                f"{best['energy_kJ']:.1f} kJ.")
        if limits:
            text += (f" ⚠ {', '.join(limits)} ended at the limit of its range: the data can't pin it down. "
                     "A distance at its minimum just means the sensor follows the track almost directly; for "
                     "h_still or h_30, select a stretch with more cooling (or fix it) and calibrate again.")
        st.session_state[self.P + "calib_msg"] = ("warning" if limits else "success", text)

    def _reset(self):
        for k, v in self.DEFAULTS.items():
            st.session_state[self.P + k] = v
        st.session_state[self.P + "amb_const"] = self.ambient_default()
        st.session_state.pop(self.P + "calib_msg", None)

    # ------------------------------------------------------------------ controls
    def controls(self):
        P, r = self.P, self.app.ride
        with st.expander("Disc, sensor & cooling model", expanded=False):
            st.markdown("**Rotor** – braking ring (lumped) + spokes (1-D heat equation)")
            c = st.columns(7)
            c[0].selectbox("Material", list(MATERIALS), format_func=lambda k: MATERIALS[k].name, key=P + "material")
            c[1].number_input("Ring mass (g)", 10.0, 500.0, step=5.0, key=P + "ring_mass_g",
                              help="Mass of the braking track (the part the pads heat).")
            c[2].number_input("Ring area (cm²)", 10.0, 600.0, step=5.0, key=P + "ring_area_cm2",
                              help="Exposed area of the braking track, both faces, holes removed.")
            c[3].number_input("Spokes", 1, 12, step=1, key=P + "n_spokes")
            c[4].number_input("Spoke length (mm)", 5.0, 120.0, step=1.0, key=P + "spoke_length_mm",
                              help="Braking track to hub; the hub end is held at ambient (heat sink).")
            c[5].number_input("Spoke width (mm)", 1.0, 30.0, step=0.5, key=P + "spoke_width_mm")
            c[6].number_input("Thickness (mm)", 0.5, 5.0, step=0.1, key=P + "thickness_mm")

            fix_help = "Ticked: kept as entered when you press *Calibrate on selected region*."
            st.markdown("**Sensor** on the spoke")
            c = st.columns([2, 2, 3])
            c[0].number_input("Distance from track (mm)", 0.5, 120.0, step=0.5, format="%.2f", key=P + "sensor_mm",
                              help="Sets the lag: heat takes longer to diffuse further along the spoke.")
            c[0].checkbox("Fix distance", key=P + "fix_sensor_mm", help=fix_help)
            c[1].number_input("Sensor time constant (s)", 0.0, 60.0, step=0.5, key=P + "sensor_tau_s",
                              help="The sensor's own response (thermal mass of the PT100 and glue).")

            st.markdown("**Cooling** h(v) = h_still + (h_30 − h_still)·(v / 30 km/h)ⁿ")
            c = st.columns(3)
            c[0].number_input("h_still (W/m²K)", 1.0, 500.0, step=0.5, key=P + "h_still",
                              help="When stationary: natural convection + radiation.")
            c[0].checkbox("Fix h_still", key=P + "fix_h_still", help=fix_help)
            c[1].number_input("h_30 (W/m²K)", 1.0, 500.0, step=1.0, key=P + "h_30",
                              help="Forced convection at 30 km/h.")
            c[1].checkbox("Fix h_30", key=P + "fix_h_30", help=fix_help)
            c[2].number_input("Exponent n", 0.3, 1.2, step=0.05, key=P + "exponent",
                              help="0.5 laminar … 0.8 turbulent.")

            st.markdown("**Inversion & ambient**")
            c = st.columns([3, 2, 2, 2])
            c[0].select_slider("Smoothing λ", self.SMOOTHING, key=P + "smoothing", format_func=lambda v: f"{v:g}",
                               help="Larger → smoother Q_brake. Affects the shape of Q much more than its energy.")
            c[1].checkbox("No heat while stationary", key=P + "constrain",
                          help="Forces Q_brake = 0 when the speed is zero (below ~1 km/h). "
                               "Needed for calibration.")
            c[1].checkbox("No heat while disc is cooling", key=P + "block_cooling",
                          help="Forces Q_brake = 0 wherever the measured temperature falls as fast as this ride's "
                               "free cooling at that speed, so no heat leaks out after a braking event. If the "
                               "model line then leaves the measured one in the tails, calibrate. Untick to see "
                               "what the inversion does without it. Calibration always uses it.")
            amb_opts = (["sensor"] if r.df["amb_raw"].notna().any() else []) + ["disc", "constant"]
            if self._get("amb_mode") not in amb_opts:
                st.session_state[P + "amb_mode"] = "constant"
            c[2].radio("Ambient", amb_opts, key=P + "amb_mode",
                       format_func={"sensor": "Ambient sensor", "disc": "From settled disc",
                                    "constant": "Constant"}.get,
                       help="From settled disc: whenever the disc sensor falls no faster than the rate below "
                            "(and isn't rising) it's taken to be at air temperature – one measurement per "
                            "minute of settled time (dots on the chart), joined by a smooth curve.")
            mode = self._get("amb_mode")
            if mode == "disc":
                c[3].number_input("Settled if falling ≤ (°C/min)", 0.01, 10.0, step=0.05, format="%.2f",
                                  key=P + "amb_rate",
                                  help="Lower = only a well-settled disc counts (fewer, more accurate "
                                       "measurements); higher = more measurements, slightly warm-biased.")
                n = len(self.ambient_points())
                c[3].caption(f"{n} ambient measurements" if n else
                             "No settled stretches found – using the constant ambient instead.")
            c[3].number_input("Constant ambient (°C)", -30.0, 50.0, step=0.5, key=P + "amb_const",
                              disabled=mode != "constant" and not (mode == "disc" and not len(self.ambient_points())),
                              help="Defaults to the coolest spoke reading of the ride.")

            c = st.columns([3, 2, 5])
            c[0].button("Calibrate on selected region", on_click=self._calibrate, type="primary", width="stretch",
                        help="Iterate the unfixed ones of h_still, h_30 and distance from track so the model "
                             "follows the measured cooling after each braking event without any heat. Pick a "
                             "stretch with several braking events and the minute or so after each. h_30 comes "
                             "from cooling at speed; h_still needs slow riding or stops with a warm disc, and is "
                             "less certain without them.")
            c[1].button("Reset model", on_click=self._reset, width="stretch")
            msg = st.session_state.get(P + "calib_msg")
            if msg:
                getattr(c[2], msg[0])(msg[1])

    # ------------------------------------------------------------------ output
    def _xvals(self, frame: pd.DataFrame):
        return x_values(self.app, frame["t_s"])

    def _ride_series(self, frame: pd.DataFrame, col: str, smooth_s: int = 1) -> np.ndarray | None:
        """A ride column (e.g. altitude, power) interpolated onto the result's 1 s grid."""
        d = self.app.ride.df
        s = d[col]
        if s.notna().sum() < 2:
            return None
        if smooth_s > 1:
            s = s.rolling(smooth_s, center=True, min_periods=1).mean()
        ok = s.notna().to_numpy()
        return np.interp(frame["t_s"].to_numpy(), (d["t_min"] * 60).to_numpy()[ok], s.to_numpy()[ok])

    def figure(self, f: pd.DataFrame) -> go.Figure:
        s, r = self.app.settings, self.app.ride
        xv = self._xvals(f)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            row_heights=[0.44, 0.32, 0.24],
                            specs=[[{}], [{"secondary_y": True}], [{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=xv, y=f["sensor_C"], name="Spoke sensor (measured)",
                                 line=dict(color=DISC_COLOUR, width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["fit_C"], name="Spoke sensor (model)",
                                 line=dict(color=FIT_COLOUR, width=1.2, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["ring_C"], name="Braking track (model)",
                                 line=dict(color=RING_COLOUR, width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["amb_C"], name="Ambient used",
                                 line=dict(color="#1f77b4", width=1), opacity=0.7), row=1, col=1)
        if self._get("amb_mode") == "disc":
            pts = self.ambient_points()
            pts = pts[pts["t_s"].between(f["t_s"].iloc[0], f["t_s"].iloc[-1])]
            if len(pts):
                fig.add_trace(go.Scatter(x=x_values(self.app, pts["t_s"]), y=pts["amb_C"], mode="markers",
                                         name="Ambient measurement (settled disc)",
                                         marker=dict(color="#1f77b4", size=7, line=dict(color="white", width=1)),
                                         hovertemplate="Ambient %{y:.2f} °C<extra>settled disc</extra>"),
                              row=1, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["q_W"], name="Q_brake (W)", fill="tozeroy",
                                 line=dict(color=Q_COLOUR, width=1.2)), row=2, col=1)
        power = self._ride_series(f, "power", s.power_avg) if (r.has_power and s.power) else None
        if power is not None:
            fig.add_trace(go.Scatter(x=xv, y=power, name="Rider power (W)",
                                     line=dict(color=POWER_COLOUR, width=1), opacity=0.8), row=2, col=1)
        e = f["energy_kJ"] - f["energy_kJ"].iloc[0]
        fig.add_trace(go.Scatter(x=xv, y=e, name="Energy in region (kJ)",
                                 line=dict(color="#555555", width=1.5)), row=2, col=1, secondary_y=True)
        fig.add_trace(go.Scatter(x=xv, y=f["speed_ms"] * 3.6, name="Speed (km/h)",
                                 line=dict(color=SPEED_COLOUR, width=1.3)), row=3, col=1)
        elev = self._ride_series(f, "altitude")
        if elev is not None:
            fig.add_trace(go.Scatter(x=xv, y=elev, name="Elevation (m)", fill="tozeroy",
                                     fillcolor="rgba(140, 86, 75, 0.12)", line=dict(color=ELEV_COLOUR, width=1)),
                          row=3, col=1, secondary_y=True)
        fig.update_layout(height=780, template="plotly_white", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.1), margin=dict(l=60, r=60, t=20, b=40))
        fig.update_yaxes(title_text="Temperature (°C)", row=1, col=1)
        fig.update_yaxes(title_text="Power (W)" if power is not None else "Q_brake (W)", rangemode="tozero",
                         row=2, col=1)
        fig.update_yaxes(title_text="Energy (kJ)", rangemode="tozero", showgrid=False, row=2, col=1,
                         secondary_y=True)
        fig.update_yaxes(title_text="Speed (km/h)", rangemode="tozero", row=3, col=1)
        if elev is not None:
            lo, hi = float(np.nanmin(elev)), float(np.nanmax(elev))
            pad = max(0.1 * (hi - lo), 2.0)
            fig.update_yaxes(title_text="Elevation (m)", range=[lo - pad, hi + pad], showgrid=False,
                             row=3, col=1, secondary_y=True)
        fig.update_xaxes(title_text=AXES[s.x], row=3, col=1)
        return fig

    # ------------------------------------------------------------------ braking score and laps
    LAP_DEFAULTS = {"lap_source": "auto", "lap_ref": "auto", "lap_radius": 25.0, "lap_away": 150.0, "lap_same_dir": True,
                    "lap_min_s": 60.0}

    @staticmethod
    def front_share() -> float:
        """The Chung section's fudge factor: the front disc's share of all braking."""
        return float(st.session_state.get(AeroSection.P + "front_share", AeroSection.D.front_share))

    @staticmethod
    def power_scale() -> float:
        """The power-meter multiplier (sidebar, Chung section)."""
        return float(st.session_state.get(AeroSection.P + "power_scale", AeroSection.D.power_scale))

    def score_metrics(self, res: BrakeHeatResult, t0: float, t1: float):
        r, share = self.app.ride, self.front_share()
        disc = res.energy_between(t0 * 60, t1 * 60)
        brakes = disc / max(share, 1e-6)
        rider = rider_energy_kJ(r.df, t0, t1) * self.power_scale()
        ok = bool(np.isfinite(rider) and rider > 0)
        m = st.columns(3)
        m[0].metric("Braking score (region)", f"{brakes / rider:.1%}" if ok else "–",
                    f"front disc only {disc / rider:.1%}" if ok else "needs power data", delta_color="off",
                    help="Energy dissipated by the brakes ÷ energy delivered by the rider, over the selected "
                         "region. All brakes = front disc ÷ the fudge factor (section 6, default 0.7).")
        m[1].metric("Energy into the brakes", f"{brakes:.1f} kJ",
                    f"front disc {disc:.1f} kJ ÷ {share:g}", delta_color="off")
        k = self.power_scale()
        m[2].metric("Energy from the rider", f"{rider:.1f} kJ" if ok else "–",
                    "at the cranks" + (f" · meter × {k:.4f}" if k != 1 else ""), delta_color="off")

    def _lap_controls(self) -> pd.DataFrame | None:
        """Lap source widgets → laps (start_min, end_min), or None after explaining why there are none."""
        r, ss = self.app.ride, st.session_state
        for k, v in self.LAP_DEFAULTS.items():
            ss.setdefault(k, v)
        rec = getattr(r, "laps", None)
        n_rec = 0 if rec is None else len(rec)
        opts = (["recorded"] if n_rec else []) + (["auto"] if r.has_gps else [])
        if not opts:
            st.caption("No laps recorded in the FIT file and no GPS to find them.")
            return None
        if ss.get(self.P + "laps_ride") != r.name:          # new ride: recorded laps if there are several
            ss[self.P + "laps_ride"] = r.name
            ss["lap_source"] = "recorded" if n_rec >= 2 else opts[-1]
        if ss["lap_source"] not in opts:
            ss["lap_source"] = opts[0]
        c = st.columns([3, 3, 2, 2, 2])
        c[0].radio("Laps from", opts, key="lap_source", horizontal=True,
                   format_func={"recorded": f"FIT file ({n_rec})", "auto": "Auto-detect (GPS)"}.get)
        if ss["lap_source"] == "recorded":
            return rec[["start_min", "end_min"]].reset_index(drop=True)
        c[1].selectbox("Start/finish point", ["auto", "region", "ride"], key="lap_ref",
                       format_func={"auto": "Automatic", "region": "Start of region", "ride": "Start of ride"}.get,
                       help="Laps are counted each time you pass this point. Automatic: the point on the route "
                            "you passed most often (with the most even lap times) – on the loop, wherever the "
                            "ride starts. To use your own start line, choose *Start of region* and select a "
                            "region that begins there.")
        c[2].number_input("Radius (m)", 5.0, 300.0, step=5.0, key="lap_radius",
                          help="How close to the point counts as passing it.")
        c[3].number_input("Leave by (m)", 20.0, 5000.0, step=10.0, key="lap_away",
                          help="How far away you must go before the next pass counts.")
        c[4].number_input("Shortest lap (s)", 10.0, 7200.0, step=10.0, key="lap_min_s")
        c[0].checkbox("Same direction only", key="lap_same_dir",
                      help="Count a pass only when you go through the point in the same direction as most "
                           "passes – otherwise an out-and-back lap counts twice.")
        det = LapDetector(float(ss["lap_radius"]), float(ss["lap_away"]), float(ss["lap_min_s"]),
                          bool(ss["lap_same_dir"]))
        if ss["lap_ref"] == "auto":
            found = _auto_lap_point(r.df[["t_min", "lat", "lon"]], det)
            if found is None:
                st.caption("No point on the route is passed more than once, so there are no laps to find.")
                return pd.DataFrame(columns=["start_min", "end_min"])
            lat, lon, n = found
            st.caption(f"Start/finish found automatically: the point passed most often ({n + 1} passes).")
        else:
            g = r.df.dropna(subset=["lat", "lon"])
            t_ref = self.app.region.t_range[0] if ss["lap_ref"] == "region" else 0.0
            ref = g[g["t_min"] >= t_ref - 1e-9]
            ref = ref.iloc[0] if len(ref) else g.iloc[-1]
            lat, lon = float(ref["lat"]), float(ref["lon"])
        return det.laps(r.df, lat, lon)

    def laps_section(self, res: BrakeHeatResult):
        st.markdown("**Laps**")
        laps = self._lap_controls()
        if laps is None:
            return
        if len(laps) == 0:
            st.info("No laps found. Try a larger radius, a smaller *Leave by* distance or a shorter lap, "
                    "or check the start/finish point.")
            return
        d = self.app.ride.df
        tab = lap_table(d.assign(power=d["power"] * self.power_scale()), laps, res, self.front_share())
        tab.insert(1, "show", True)
        tab.insert(3, "lap_time", [f"{int(t // 60)}:{t % 60:04.1f}" for t in tab["time_s"]])
        ss = st.session_state
        sig = abs(hash((self.app.ride.name, ss["lap_source"], ss["lap_ref"], ss["lap_radius"], ss["lap_away"],
                        ss.get("lap_same_dir"),
                        ss["lap_min_s"], self.app.region.version if ss["lap_ref"] == "region" else 0,
                        tuple(np.round(laps["start_min"], 4)))))
        nf = st.column_config.NumberColumn
        ed = st.data_editor(
            tab.drop(columns=["time_s"]), key=f"lap_editor_{sig}", hide_index=True, width="stretch",
            disabled=[c for c in tab.columns if c != "show"],
            column_config={
                "lap": nf("Lap", format="%d"), "show": st.column_config.CheckboxColumn("Show", help="Plot this lap"),
                "start_min": nf("Start (min)", format="%.2f"), "lap_time": "Lap time",
                "distance_km": nf("Distance (km)", format="%.3f"), "speed_kmh": nf("Speed (km/h)", format="%.1f"),
                "rider_kJ": nf("Rider (kJ)", format="%.1f"), "pedal_W": nf("Pedal power (W)", format="%.0f"),
                "disc_kJ": nf("Front disc (kJ)", format="%.2f"), "brakes_kJ": nf("All brakes (kJ)", format="%.2f"),
                "brake_W": nf("Braking power (W)", format="%.1f"),
                "score": nf("Braking score", format="percent",
                            help="Energy into all brakes ÷ energy from the rider, for the lap."),
            })
        sel = tab[ed["show"].to_numpy(bool)]
        if sel.empty:
            st.caption("Tick *Show* for the laps to plot.")
            return
        st.plotly_chart(self.lap_figure(sel), key=f"laps_{sig}", config={"displaylogo": False})

    @staticmethod
    def lap_figure(t: pd.DataFrame) -> go.Figure:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.45, 0.55],
                            specs=[[{}], [{"secondary_y": True}]])
        hover_t = [f"{int(s // 60)}:{s % 60:04.1f}" for s in t["time_s"]]
        fig.add_trace(go.Scatter(x=t["lap"], y=t["time_s"], mode="lines+markers", name="Lap time",
                                 customdata=hover_t, hovertemplate="Lap %{x}: %{customdata}<extra></extra>",
                                 line=dict(color="#111111")), row=1, col=1)
        if t["pedal_W"].notna().any():
            fig.add_trace(go.Scatter(x=t["lap"], y=t["pedal_W"], mode="lines+markers", name="Pedal power (mean)",
                                     line=dict(color=POWER_COLOUR)), row=2, col=1)
        fig.add_trace(go.Scatter(x=t["lap"], y=t["brake_W"], mode="lines+markers",
                                 name="Braking power, all brakes (mean, right axis)", line=dict(color=Q_COLOUR)),
                      row=2, col=1, secondary_y=True)
        fig.update_layout(height=480, template="plotly_white", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.15), margin=dict(l=60, r=60, t=20, b=40))
        fig.update_yaxes(title_text="Lap time (s)", row=1, col=1)
        fig.update_yaxes(title_text="Pedal power (W)", rangemode="tozero", row=2, col=1)
        fig.update_yaxes(title_text="Braking power (W)", rangemode="tozero", showgrid=False, row=2, col=1,
                         secondary_y=True, title_font_color=Q_COLOUR, tickfont_color=Q_COLOUR)
        fig.update_xaxes(title_text="Lap", dtick=1, row=2, col=1)
        return fig

    def compute(self) -> tuple[BrakeHeatResult | None, str | None]:
        """The whole-ride inversion with the current settings (cached): (result, error message)."""
        if not self.app.ride.df["disc_raw"].notna().sum() > 10:
            return None, None
        try:
            return _estimate_brake_heat(*self._inputs(), self.model(), self.inverse_settings()), None
        except Exception as e:
            return None, str(e)

    def render(self, res: BrakeHeatResult | None = None, error: str | None = None) -> BrakeHeatResult | None:
        """Draw the section for a result from compute() (computed here if not given)."""
        app, r = self.app, self.app.ride
        st.subheader("🔥 Braking energy into the disc")
        st.caption("Inverse heat-conduction model: the spoke sensor lags the braking track, so Q_brake(t) is "
                   "recovered by inverting the heat equation along the spoke with speed-dependent cooling. "
                   "Fine timing is smeared over ~5–10 s; energies are much better defined than peak powers.")
        if not r.df["disc_raw"].notna().sum() > 10:
            st.info("This ride has no disc temperatures.")
            return None
        self.controls()
        if res is None and error is None:
            res, error = self.compute()
        if res is None:
            st.error(f"Inversion failed: {error}")
            return None
        t0, t1 = app.region.t_range
        f = res.frame[res.frame["t_s"].between(t0 * 60, t1 * 60)]
        if f.empty:
            st.info("No disc temperatures in the selected region.")
            return res
        e_region = res.energy_between(t0 * 60, t1 * 60)
        m = st.columns(5)
        m[0].metric("Energy into disc (region)", f"{e_region:.1f} kJ", f"whole ride {res.total_kJ:.1f} kJ",
                    delta_color="off")
        m[1].metric("Peak Q_brake", f"{f['q_W'].max():.0f} W", f"mean {f['q_W'].mean():.0f} W",
                    delta_color="off")
        m[2].metric("Hottest track (model)", f"{f['ring_C'].max():.0f} °C",
                    f"sensor max {f['sensor_C'].max():.1f} °C", delta_color="off")
        m[3].metric("Fit error (RMS)", f"{res.rms_K:.2f} K", "whole ride", delta_color="off",
                    help="Measured vs modelled sensor. Large values mean the model can't explain the data – "
                         "often cooling too slow/fast or the wrong lag: try Calibrate.")
        m[4].metric("Sensor lag", f"{res.lag_s:.0f} s", "at median speed", delta_color="off")

        # this is the page's first chart: drag across it to select a region (like the map)
        fig = self.figure(f).update_layout(meta=dict(ride_link="series", zoom_id=app.zoom_id("brake"),
                                                     full_on_dblclick=True),
                                           dragmode="select", selectdirection="h")
        key = f"brake_{app.region.version}"
        st.plotly_chart(fig, key=key, on_select=lambda: app.on_trace_select(key), selection_mode=("box",),
                        config={"displaylogo": False})
        st.caption("Drag across the chart to zoom the whole page to that region; double-click to go back to "
                   "the full ride. The toolbar's zoom looks closer without changing the region.")
        if t1 * 60 > res.frame["t_s"].iloc[-1] - 2 * res.lag_s:
            st.caption("⚠ The last ~lag seconds of the ride have no later measurements to pin down Q_brake; "
                       "braking right at the end is under-estimated.")

        c = st.columns([2, 8])
        c[0].number_input("Event threshold (W)", 1.0, 1000.0, step=5.0, key=self.P + "threshold_W")
        ev = res.events(threshold_W=float(self._get("threshold_W")), mass_kg=app.settings.mass_kg,
                        t_range_s=(t0 * 60, t1 * 60))
        st.markdown(f"**Braking events in region** ({len(ev)})")
        self.score_metrics(res, t0, t1)
        if len(ev):
            ev = ev.assign(start_min=ev["start_s"] / 60).drop(columns="start_s")
            ev = ev[["start_min"] + [col for col in ev.columns if col != "start_min"]]
            st.dataframe(ev, hide_index=True, column_config={
                "start_min": st.column_config.NumberColumn("Start (min)", format="%.2f"),
                "duration_s": st.column_config.NumberColumn("Duration (s)", format="%.0f"),
                "energy_kJ": st.column_config.NumberColumn("Disc energy (kJ)", format="%.2f"),
                "peak_W": st.column_config.NumberColumn("Peak (W)", format="%.0f"),
                "mean_W": st.column_config.NumberColumn("Mean (W)", format="%.0f"),
                "v_start_kmh": st.column_config.NumberColumn("v start (km/h)", format="%.1f"),
                "v_end_kmh": st.column_config.NumberColumn("v end (km/h)", format="%.1f"),
                "ring_peak_C": st.column_config.NumberColumn("Track peak (°C)", format="%.0f"),
                "dKE_kJ": st.column_config.NumberColumn("ΔKE (kJ)", format="%.2f"),
                "dPE_kJ": st.column_config.NumberColumn("ΔPE (kJ)", format="%.2f"),
                "disc_share": st.column_config.NumberColumn(
                    "Disc / (ΔKE+ΔPE)", format="%.2f",
                    help="Share of the lost kinetic + potential energy that reached this disc. Includes aero "
                         "and rolling losses and the other brake, so ~0.6–0.8 is typical for a front disc."),
            })
        else:
            st.caption("No braking above the threshold in this region.")

        self.laps_section(res)

        cols = ["t_s", "speed_ms", "h_W_m2K", "amb_C", "sensor_C", "fit_C", "ring_C", "q_W", "energy_kJ"]
        st.download_button("Download Q_brake for this region (CSV)", f[cols].to_csv(index=False),
                           file_name=f"{r.name}_brake_{t0:.1f}-{t1:.1f}min.csv", mime="text/csv")
        return res


# ====================================================================== aerodynamics (Chung)
VE_COLOUR = "#111111"
AIR_COLOUR = "#17becf"


@st.cache_data(show_spinner="Fetching weather from Open-Meteo…", ttl=24 * 3600, max_entries=32)
def _fetch_weather(lat: float, lon: float, t_start: str, t_end: str, source: str) -> Weather:
    return Weather.open_meteo(lat, lon, pd.Timestamp(t_start), pd.Timestamp(t_end), source)


class AeroSection:
    """Chung virtual elevation with the user's CdA and Crr – or a least-squares fit of the parameters not
    ticked as fixed – with wind and air density from Open-Meteo and braking power from the inverse heat model."""

    P = "ae_"
    D = AeroParams()
    DEFAULTS = {"cda": D.cda, "crr": D.crr, "eta": D.eta, "inertia_kg": D.inertia_kg,
                "wind_factor": D.wind_factor, "front_share": D.front_share, "power_scale": D.power_scale,
                "cal_len_m": 300.0, "cal_grade_pct": 9.5, "cal_speed_kmh": 30.0, "cal_wind_ms": 10.0,
                "cal_scope": "ride",
                "alt_lag": 0.0,                    # s, altimeter behind the road
                "fit_method": "elevation", "seg_s": 60, "skip_brake": False, "range_mode": "limits",
                "source": "auto", "temp_from": "sensor",
                "m_wind": 3.0, "m_dir": 270.0, "m_temp": 10.0, "m_rh": 75.0, "m_p": 1013.25}
    POWER_SCALE_RANGE = (0.5, 2.0)
    SOURCES = {"auto": "Open-Meteo (auto)", "forecast": "Open-Meteo historical forecast",
               "era5": "Open-Meteo ERA5 reanalysis", "manual": "Manual (constant)"}

    def __init__(self, app: "RideTempApp", brake: BrakeHeatResult | None):
        self.app, self.brake = app, brake
        self._defaults()

    @classmethod
    def _defaults(cls):
        for k, v in cls.DEFAULTS.items():
            st.session_state.setdefault(cls.P + k, v)

    def _get(self, k):
        return st.session_state[self.P + k]

    # ------------------------------------------------------------------ sidebar
    @classmethod
    def sidebar(cls):
        cls._defaults()
        sb, P = st.sidebar, cls.P
        c1, c2 = sb.columns(2)
        c1.number_input("CdA (m²)", 0.05, 1.5, step=0.005, format="%.3f", key=P + "cda")
        c2.number_input("Crr", 0.0005, 0.03, step=0.0005, format="%.4f", key=P + "crr")
        c1, c2 = sb.columns(2)
        c1.number_input("Drivetrain η", 0.85, 1.0, step=0.005, format="%.3f", key=P + "eta",
                        help="Share of crank power reaching the wheel.")
        c2.number_input("Wheel inertia (kg)", 0.0, 5.0, step=0.1, key=P + "inertia_kg",
                        help="Rotational inertia of the wheels as an equivalent extra mass, I/r².")
        c1, c2 = sb.columns(2)
        c1.number_input("Wind factor", 0.0, 1.5, step=0.05, key=P + "wind_factor",
                        help="Wind at rider height ÷ wind at 10 m (about 0.5–0.7 in open country, lower when sheltered).")
        c2.number_input("Fudge factor", 1e-6, 1e6, step=0.05, format="%.6g", key=P + "front_share",
                        help="Braking power in the energy balance = Q_brake ÷ this. Start from the front disc's "
                             "share of all braking (≈ 0.7); larger values shrink the braking correction.")
        sb.number_input("Power meter ×", *cls.POWER_SCALE_RANGE, step=0.005, format="%.4f", key=P + "power_scale",
                        help="Calibration multiplier for the power meter: true power = this × reading. Used in "
                             "the Chung analysis and the braking score. Set it by hand, or from the climbs "
                             "(section 6 · Power-meter calibration).")

    # ------------------------------------------------------------------ data
    def params(self) -> AeroParams:
        g = self._get
        return AeroParams(mass_kg=self.app.settings.mass_kg, cda=float(g("cda")), crr=float(g("crr")),
                          eta=float(g("eta")), inertia_kg=float(g("inertia_kg")),
                          wind_factor=float(g("wind_factor")), front_share=float(g("front_share")),
                          power_scale=float(g("power_scale")))

    def weather(self) -> Weather:
        g, d = self._get, self.app.ride.df
        if g("source") == "manual":
            return Weather.manual(float(g("m_wind")), float(g("m_dir")), float(g("m_temp")), float(g("m_rh")),
                                  float(g("m_p")), 0.0)
        lat, lon = float(d["lat"].mean()), float(d["lon"].mean())
        return _fetch_weather(round(lat, 2), round(lon, 2), d["timestamp"].iloc[0].isoformat(),
                              d["timestamp"].iloc[-1].isoformat(), g("source"))

    def controls(self, has_amb: bool):
        P = self.P
        c = st.columns([3, 2, 5])
        c[0].selectbox("Wind & air data", list(self.SOURCES), format_func=self.SOURCES.get, key=P + "source",
                       help="Open-Meteo at the ride's mean position (rounded to 0.01°, ~1 km, before sending). "
                            "Historical forecast uses high-resolution models (2022 onwards); ERA5 is reanalysis.")
        opts = ["sensor", "weather"] if has_amb else ["weather"]
        if self._get("temp_from") not in opts:
            st.session_state[P + "temp_from"] = "weather"
        c[1].radio("Air temperature for ρ", opts, key=P + "temp_from", horizontal=True,
                   format_func={"sensor": "Ambient sensor", "weather": "Weather data"}.get)
        if self._get("source") == "manual":
            m = st.columns(5)
            m[0].number_input("Wind at 10 m (m/s)", 0.0, 40.0, step=0.5, key=P + "m_wind")
            m[1].number_input("Wind from (°)", 0.0, 360.0, step=5.0, key=P + "m_dir")
            m[2].number_input("Temperature (°C)", -30.0, 45.0, step=0.5, key=P + "m_temp")
            m[3].number_input("Humidity (%)", 0.0, 100.0, step=1.0, key=P + "m_rh")
            m[4].number_input("Sea-level pressure (hPa)", 900.0, 1100.0, step=0.5, key=P + "m_p")

    def lag_controls(self):
        P = self.P
        c = st.columns([2, 2, 6])
        c[0].number_input("Altimeter lag (s)", 0.0, 30.0, step=0.5, format="%.1f", key=P + "alt_lag",
                          help="A barometric altimeter reports hills a few seconds late, which misplaces them in the "
                               "virtual-elevation comparison and biases CdA and Crr. 0 with a terrain model.")
        c[1].button("Estimate lag", on_click=self._estimate_lag, width="stretch",
                    help="From places you passed in both directions, or else from the energy balance on hills. "
                         "Uses the whole ride.")
        msg = st.session_state.get(P + "lag_msg")
        if msg:
            getattr(c[2], msg[0])(msg[1])

    def prepare(self, weather: Weather, t_range="region", alt_lag: float | None = None) -> ChungInputs:
        """Chung inputs for the selected region (default), another range in minutes, or None = whole ride.
        alt_lag: altimeter lag in s (None: the user's)."""
        s, r = self.app.settings, self.app.ride
        w = r.window("time", self.app.region.t_range if t_range == "region" else t_range,
                     s.disc_offset, s.amb_offset)
        amb = w["amb_C"].to_numpy() if self._get("temp_from") == "sensor" else None
        t_all = (r.df["t_min"] * 60).to_numpy()                 # shifted on the whole ride: no loss at the region's end
        alt = np.interp((w["t_min"] * 60).to_numpy(), t_all,
                        AltimeterLag.shift(t_all, r.df["altitude"].to_numpy(),
                                           float(self._get("alt_lag")) if alt_lag is None else alt_lag))
        b = self.brake
        return ChungAnalysis(self.params()).prepare(
            r.df["timestamp"].iloc[0], (w["t_min"] * 60).to_numpy(), w["speed"].to_numpy(), w["power"].to_numpy(),
            alt, w["lat"].to_numpy(), w["lon"].to_numpy(), weather,
            None if b is None else b.frame["t_s"].to_numpy(), None if b is None else b.frame["q_W"].to_numpy(),
            amb)

    def analyse(self, weather: Weather) -> ChungResult:
        return ChungAnalysis.evaluate(self.prepare(weather), self.params())

    # ------------------------------------------------------------------ power-meter calibration on climbs
    CAL_COLS = {"factor": ("Factor", "%.4f"), "start_min": ("Start (min)", "%.1f"), "start_km": ("Start (km)", "%.2f"),
                "length_m": ("Length (m)", "%.0f"), "grade_pct": ("Gradient (%)", "%.1f"),
                "speed_kmh": ("Speed (km/h)", "%.1f"), "wind_ms": ("Wind 10 m (m/s)", "%.1f"),
                "meter_W": ("Meter (W)", "%.0f"), "model_W": ("Model (W)", "%.0f"),
                "gravity_pct": ("Gravity (%)", "%.0f")}

    def _criteria(self) -> ClimbCriteria:
        g = self._get
        return ClimbCriteria(min_length_m=float(g("cal_len_m")), min_grade=float(g("cal_grade_pct")) / 100,
                             max_speed_kmh=float(g("cal_speed_kmh")), max_wind_ms=float(g("cal_wind_ms")))

    def _apply_power_scale(self):
        k = st.session_state.get(self.P + "pm_cal_factor")
        if k is not None and np.isfinite(k):
            st.session_state[self.P + "power_scale"] = float(np.clip(k, *self.POWER_SCALE_RANGE))

    def power_calibration(self, weather: Weather):
        P, app, r = self.P, self.app, self.app.ride
        st.markdown("**Power-meter calibration on climbs** – on each steep climb the power the model needs "
                    "(gravity, drag, rolling, braking, speed change ÷ η, with the CdA and Crr above) is compared "
                    "with the meter's average; the factor is model ÷ meter. On steep, slow climbs most of the "
                    "work goes into height, so CdA and Crr matter little.")
        if not r.has_power:
            st.info("This ride has no power data.")
            return
        c = st.columns(5)
        c[0].number_input("Longer than (m)", 20.0, 20000.0, step=50.0, key=P + "cal_len_m")
        c[1].number_input("Gradient above (%)", 0.5, 30.0, step=0.5, key=P + "cal_grade_pct")
        c[2].number_input("Average speed below (km/h)", 3.0, 80.0, step=1.0, key=P + "cal_speed_kmh")
        c[3].number_input("Wind at 10 m below (m/s)", 0.0, 40.0, step=0.5, key=P + "cal_wind_ms",
                          help="Mean wind speed from the weather data over the climb, before the wind factor.")
        c[4].radio("Search", ["ride", "region"], key=P + "cal_scope",
                   format_func={"ride": "Whole ride", "region": "Selected region"}.get)
        t_range = None if self._get("cal_scope") == "ride" else app.region.t_range
        try:
            inp = self.prepare(weather, t_range)
            if not np.isfinite(inp.alt).any():
                st.info("This ride has no elevation, so climbs can't be found.")
                return
            cal = PowerMeterCalibrator(self._criteria()).run(inp, self.params())
        except Exception as e:
            st.error(f"Power-meter calibration failed: {e}")
            return
        tab = cal.climbs.copy()
        if not len(tab):
            st.session_state[P + "pm_cal_factor"] = None
            st.info("No climbs meet the length and gradient limits"
                    f"{' in the selected region' if t_range else ''}. Try a shorter length or lower gradient.")
            return
        d = r.df.dropna(subset=["dist_km"])
        tab.insert(0, "start_min", tab["start_s"] / 60)
        tab.insert(1, "start_km", np.interp(tab["start_s"] / 60, d["t_min"], d["dist_km"]) if len(d) else np.nan)
        tab.insert(0, "use", tab["ok"])
        sig = abs(hash((r.name, tuple(tab["start_s"]), tuple(tab["end_s"]), tuple(tab["ok"]))))
        ed = st.data_editor(
            tab[["use", "factor", "reason"] + list(self.CAL_COLS)[1:]], hide_index=True, key=f"pm_cal_{sig}",
            disabled=list(self.CAL_COLS) + ["reason"],
            column_config={"use": st.column_config.CheckboxColumn("Use", help="Include in the average."),
                           "reason": st.column_config.TextColumn("Not suitable", help="Why the climb was "
                                                                 "left out (you can still tick it)."),
                           **{k: st.column_config.NumberColumn(lab, format=f) for k, (lab, f) in self.CAL_COLS.items()}})
        f = tab.loc[ed["use"].to_numpy(), "factor"].dropna()
        n = len(f)
        k = float(f.mean()) if n else np.nan
        se = float(f.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        st.session_state[P + "pm_cal_factor"] = k if n else None
        # sensitivity of the result to the assumed CdA (±10 %)
        sens = np.nan
        if n:
            p = self.params()
            ks = [PowerMeterCalibrator(self._criteria()).run(inp, replace(p, cda=p.cda * s)).climbs
                  .loc[lambda t: t["start_s"].isin(tab.loc[ed["use"].to_numpy(), "start_s"]), "factor"].mean()
                  for s in (0.9, 1.1)]
            sens = (ks[1] - ks[0]) / 2
        m = st.columns(3)
        m[0].metric("Factor", f"{k:.4f}" if n else "–",
                    (f"± {se:.4f} (SE, {n} climbs)" if n > 1 else "1 climb – no standard error" if n else
                     "no climbs selected"), delta_color="off",
                    help="Mean of the ticked climbs' factors; ± is the standard error of the mean, "
                         "std / √n. True power = factor × meter reading.")
        m[1].metric("In use", f"{float(self._get('power_scale')):.4f}", "sidebar: Power meter ×",
                    delta_color="off", help="The multiplier currently applied to the meter's readings.")
        m[2].metric("CdA ±10 %", f"±{abs(sens):.4f}" if np.isfinite(sens) else "–", "change in factor",
                    delta_color="off", help="How much the factor depends on the CdA you've assumed.")
        b = st.columns([2, 3])
        b[0].button(f"Use {k:.4f} as multiplier" if n else "Use as multiplier",
                    on_click=self._apply_power_scale, disabled=not n, type="primary", width="stretch")
        b[1].caption("The factor compares the raw meter readings, so it doesn't change when you apply it. "
                       "Fit CdA/Crr after applying it, then calibrate again if CdA changed a lot.")

    # ------------------------------------------------------------------ least-squares fit
    FIT_LABELS = {"cda": ("CdA", "%.4f"), "crr": ("Crr", "%.5f"), "eta": ("Drivetrain η", "%.4f"),
                  "inertia_kg": ("Wheel inertia", "%.3f"), "wind_factor": ("Wind factor", "%.3f"),
                  "front_share": ("Fudge factor", "%.4g")}
    # centre and ± for the fit (hard limits, or expected value ± 1σ)
    FIT_RANGE_DEFAULT = {"cda": (0.40, 0.18), "crr": (0.005, 0.003), "eta": (0.975, 0.015),
                         "inertia_kg": (1.0, 1.0), "wind_factor": (0.5, 0.5), "front_share": (0.7, 0.3)}
    FIT_RANGE_STEP = {"cda": (0.01, "%.3f"), "crr": (0.0005, "%.4f"), "eta": (0.005, "%.3f"),
                      "inertia_kg": (0.1, "%.2f"), "wind_factor": (0.05, "%.2f"), "front_share": (0.05, "%.3g")}
    FIT_FIXED_DEFAULT = {"cda": False, "crr": False, "eta": True, "inertia_kg": True, "wind_factor": True,
                         "front_share": True}

    @classmethod
    def range_defaults(cls) -> dict[str, float]:
        """{"cda_centre": 0.40, "cda_pm": 0.18, …} – session keys (without prefix) and parameters file."""
        return {f"{k}_{n}": float(v) for k, cv in cls.FIT_RANGE_DEFAULT.items() for n, v in zip(("centre", "pm"), cv)}

    def _fit_args(self) -> dict:
        """Method, limits and expectations for ChungAnalysis.fit from the inputs."""
        g = self._get
        ranges = {k: (float(g(k + "_centre")), float(g(k + "_pm"))) for k in FIT_PARAMS}
        out = dict(method=g("fit_method"), segment_s=int(g("seg_s")), skip_braking=bool(g("skip_brake")))
        if g("fit_method") == "segments" and g("range_mode") == "expected":
            out["prior"] = ranges
        else:
            out["bounds"] = {k: (c - pm, c + pm) for k, (c, pm) in ranges.items()}
        return out

    def _estimate_lag(self):
        """Altimeter-lag button callback (uses the whole ride)."""
        P, d = self.P, self.app.ride.df
        try:
            inp = self.prepare(self.weather(), None, alt_lag=0.0)
            t = (d["t_min"] * 60).to_numpy()
            ll = []
            for c in ("lat", "lon"):
                ok = d[c].notna().to_numpy()
                ll.append(np.interp(inp.grid, t[ok], d[c].to_numpy()[ok]) if ok.sum() > 1
                          else np.full(len(inp.grid), np.nan))
            found = AltimeterLag.estimate(inp, *ll, self.params())
        except Exception as e:
            st.session_state[P + "lag_msg"] = ("error", f"Could not estimate the lag: {e}")
            return
        if found is None:
            st.session_state[P + "lag_msg"] = ("warning", "No clear altimeter lag in this ride – value left as it is.")
            return
        st.session_state[P + "alt_lag"] = float(found[0])
        st.session_state[P + "lag_msg"] = ("caption", f"{found[0]:.1f} s, {found[1]}.")

    def _fit(self):
        """Fit button callback: fit the unticked parameters and write them into the sidebar inputs."""
        P = self.P
        free = [k for k in FIT_PARAMS if not st.session_state[P + "fix_" + k]]
        try:
            args = self._fit_args()
            an, inp = ChungAnalysis(self.params()), self.prepare(self.weather())
            fit = an.fit(inp, free, **args)
            line = None
            if {"cda", "crr"} <= set(fit.free):
                c, pm = float(self._get("crr_centre")), float(self._get("crr_pm"))
                crrs = np.unique(np.clip(np.linspace(c - pm, c + pm, 5), *FIT_PARAMS["crr"]))
                wide = {**args, "bounds": {k: v for k, v in args.get("bounds", {}).items() if k not in ("cda", "crr")},
                        "prior": {k: v for k, v in args.get("prior", {}).items() if k not in ("cda", "crr")}}
                line = an.tradeoff(inp, free, crrs, **wide).to_dict("records")
        except Exception as e:
            st.session_state[P + "fit_out"] = {"error": str(e)}
            return
        st.session_state[P + "fit_prev"] = {k: st.session_state[P + k] for k in FIT_PARAMS}
        rows = []
        for k in fit.free:
            lo, hi = FIT_PARAMS[k]
            val = float(np.clip(getattr(fit.params, k), lo, hi))
            rows.append({"Parameter": self.FIT_LABELS[k][0], "Before": float(st.session_state[P + k]),
                         "Fitted": val, "± (1σ)": fit.se.get(k, np.nan),
                         "Note": "at its limit" if k in fit.at_bound else ""})
            st.session_state[P + k] = val
        strong = []
        if fit.corr is not None:
            for i, a in enumerate(fit.free):
                for b in fit.free[i + 1:]:
                    if abs(fit.corr.loc[a, b]) > 0.95:
                        strong.append(f"{self.FIT_LABELS[a][0]} / {self.FIT_LABELS[b][0]} "
                                      f"({fit.corr.loc[a, b]:+.3f})")
        st.session_state[P + "fit_out"] = {
            "rows": rows, "line": line, "method": fit.method, "seg_rms": fit.seg_rms, "n_seg": fit.n_seg,
            "seg_s": args["segment_s"], "expected": "prior" in args, "rms": (fit.before.rms_m, fit.after.rms_m), "n": fit.n, "success": fit.success,
            "message": fit.message, "strong": strong, "region": self.app.region.t_range,
            "skipped": [self.FIT_LABELS[k][0] for k in free if k not in fit.free]}

    def _undo_fit(self):
        prev = st.session_state.pop(self.P + "fit_prev", None)
        if prev:
            for k, v in prev.items():
                st.session_state[self.P + k] = v
        st.session_state.pop(self.P + "fit_out", None)

    def fit_controls(self):
        P = self.P
        for k, v in self.FIT_FIXED_DEFAULT.items():
            st.session_state.setdefault(P + "fix_" + k, v)
        for k, v in self.range_defaults().items():
            st.session_state.setdefault(P + k, v)
        st.markdown("**Least-squares fit** – tick the values you know; *Fit* finds the rest from the selected "
                    "region, within the range you give, and puts them in the sidebar.")
        c = st.columns([3, 2, 2, 3])
        c[0].radio("Fit to", ["elevation", "segments"], key=P + "fit_method",
                   format_func={"segments": "Elevation change per stretch", "elevation": "Whole elevation trace"}.get,
                   help="Whole trace (default): minimises the RMS of VE − measured elevation. Errors in power, wind "
                        "and braking pile up in it over a ride, and CdA and Crr can both imitate that slow drift. "
                        "Per stretch: fits changes over short stretches, which separates CdA from Crr better and "
                        "allows expected values and leaving out braking.")
        seg = self._get("fit_method") == "segments"
        c[1].number_input("Stretch length (s)", 15, 600, step=15, key=P + "seg_s", disabled=not seg,
                          help="Around 60 s works well. Try 30 and 90 too: a trustworthy result hardly changes.")
        c[2].checkbox("Leave out braking", key=P + "skip_brake", disabled=not seg,
                      help="Use only stretches without heat going into the disc. A check on CdA and Crr that "
                           "doesn't depend on the fudge factor.")
        c[3].radio("Use the ranges as", ["limits", "expected"], key=P + "range_mode", disabled=not seg,
                   format_func={"limits": "Hard limits", "expected": "Expected value ± 1σ"}.get,
                   help="Hard limits: the fit can't leave centre ± range. Expected value: the fit is pulled "
                        "towards the centre, and leaves it only as far as the data justifies – best when CdA and "
                        "Crr trade off, e.g. with Crr from a tyre test.")
        cols = st.columns(len(FIT_PARAMS))
        for c, k in zip(cols, FIT_PARAMS):
            label, fmt = self.FIT_LABELS[k]
            fixed = c.checkbox(f"Fix {label}", key=P + "fix_" + k, help=f"Current value {fmt % self._get(k)}")
            step, f = self.FIT_RANGE_STEP[k]
            lo, hi = FIT_PARAMS[k]
            c.number_input("Centre", lo, hi, step=step, format=f, key=f"{P}{k}_centre", disabled=fixed)
            c.number_input("±", step / 100, hi, step=step, format=f, key=f"{P}{k}_pm", disabled=fixed)
        b = st.columns([1, 1, 4])
        b[0].button("Fit", type="primary", on_click=self._fit, width="stretch")
        b[1].button("Undo fit", on_click=self._undo_fit, disabled=P + "fit_prev" not in st.session_state,
                    width="stretch")
        out = st.session_state.get(P + "fit_out")
        if not out:
            return
        if "error" in out:
            st.error(f"Fit failed: {out['error']}")
            return
        r0, r1 = out["rms"]
        t0, t1 = out["region"]
        here = np.allclose(out["region"], self.app.region.t_range)
        msg = (f"VE error (RMS) {r0:.2f} m → **{r1:.2f} m** over {out['n']} s "
               f"(region {t0:.1f}–{t1:.1f} min{'' if here else ' – not the current selection'}).")
        (st.success if out["success"] else st.warning)(msg if out["success"] else f"{msg} {out['message']}")
        seg = out["method"] == "segments"
        if seg:
            st.caption(f"Error in elevation change per {out['seg_s']} s stretch: {out['seg_rms'][0]:.2f} → "
                       f"{out['seg_rms'][1]:.2f} m ({out['n_seg']:.0f} independent stretches). This is what was "
                       "minimised; the VE error above includes slow drift and can go up.")
        st.dataframe(pd.DataFrame(out["rows"]), hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.5g")
                                    for c in ("Before", "Fitted", "± (1σ)")})
        if seg:
            st.caption("± is the statistical uncertainty from the scatter between stretches"
                       + (", combined with your expected ranges" if out["expected"] else "")
                       + ". Errors in the wind, the power meter or the altimeter lag come on top.")
        else:
            st.caption("± is from the fit's Jacobian assuming independent errors each second; VE errors are "
                       "strongly correlated in time, so the real uncertainty is much larger.")
        if out["line"]:
            v = out["line"][0]["speed_kmh"]
            st.markdown("**CdA–Crr trade-off** – the best CdA for a given Crr")
            st.dataframe(pd.DataFrame(out["line"])[["crr", "cda", "drag_W", "rms_m"]], hide_index=True, column_config={
                "crr": st.column_config.NumberColumn("If Crr is", format="%.4f"),
                "cda": st.column_config.NumberColumn("CdA is", format="%.3f"),
                "drag_W": st.column_config.NumberColumn(f"Drag + rolling at {v:.0f} km/h (W)", format="%.0f"),
                "rms_m": st.column_config.NumberColumn("Fit error (m)", format="%.3f")})
            st.caption("The total resistance is well determined; how it splits is not if the fit error hardly "
                       "changes down the table. Then a known Crr gives the more useful CdA.")
        if any(r["Note"] for r in out["rows"]):
            st.warning("A fitted value stopped at its limit – the data can't pin it down, or something else "
                       "(e.g. braking, wind, altitude) is off. Consider fixing it.")
        if out["strong"]:
            st.info("Strongly correlated (they trade off against each other, so individually poorly determined): "
                    + "; ".join(out["strong"]) + ". Riding some laps slowly (15–20 km/h) and some fast, without "
                    "braking, separates CdA from Crr.")
        if out["skipped"]:
            st.caption("Not fitted (no data to fit it from): " + ", ".join(out["skipped"]) + ".")

    # ------------------------------------------------------------------ output
    def figure(self, f: pd.DataFrame) -> go.Figure:
        xv = x_values(self.app, f["t_s"])
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.45, 0.25, 0.30],
                            specs=[[{}], [{}], [{"secondary_y": True}]])
        has_alt = f["alt_m"].notna().any()
        if has_alt:
            fig.add_trace(go.Scatter(x=xv, y=f["alt_m"], name="Measured elevation",
                                     line=dict(color=ELEV_COLOUR, width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["ve_m"], name="Virtual elevation (with braking)",
                                 line=dict(color=VE_COLOUR, width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["ve_nobrake_m"], name="Virtual elevation (braking ignored)",
                                 line=dict(color="#999999", width=1.2, dash="dash")), row=1, col=1)
        if has_alt:
            fig.add_trace(go.Scatter(x=xv, y=f["err_m"], name="VE − measured (with braking)", showlegend=False,
                                     line=dict(color=VE_COLOUR, width=1.3)), row=2, col=1)
            fig.add_trace(go.Scatter(x=xv, y=f["err_nobrake_m"], name="VE − measured (braking ignored)",
                                     showlegend=False, line=dict(color="#999999", width=1, dash="dash")),
                          row=2, col=1)
            fig.add_hline(y=0, line=dict(color="#cccccc", width=1), row=2, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["speed_ms"] * 3.6, name="Ground speed (km/h)",
                                 line=dict(color=SPEED_COLOUR, width=1.3)), row=3, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["v_air_ms"] * 3.6, name="Air speed (km/h)",
                                 line=dict(color=AIR_COLOUR, width=1)), row=3, col=1)
        fig.add_trace(go.Scatter(x=xv, y=f["power_W"], name="Rider power (W)", opacity=0.7,
                                 line=dict(color=POWER_COLOUR, width=1)), row=3, col=1, secondary_y=True)
        if f["P_brake"].any():
            fig.add_trace(go.Scatter(x=xv, y=f["P_brake"], name="Braking power, all brakes (W)", fill="tozeroy",
                                     line=dict(color=Q_COLOUR, width=1)), row=3, col=1, secondary_y=True)
        fig.update_layout(height=780, template="plotly_white", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.1), margin=dict(l=60, r=60, t=20, b=40))
        fig.update_yaxes(title_text="Elevation (m)", row=1, col=1)
        fig.update_yaxes(title_text="VE error (m)", row=2, col=1)
        fig.update_yaxes(title_text="Speed (km/h)", rangemode="tozero", row=3, col=1)
        fig.update_yaxes(title_text="Power (W)", rangemode="tozero", showgrid=False, row=3, col=1, secondary_y=True)
        fig.update_xaxes(title_text=AXES[self.app.settings.x], row=3, col=1)
        return fig

    def render(self):
        app, r = self.app, self.app.ride
        st.subheader("🌬️ Aerodynamic drag – virtual elevation (Chung)")
        st.caption("Elevation is rebuilt from the power balance η·P = drag + rolling + braking + kinetic + "
                   "potential energy, using your CdA and Crr. If they're right the virtual elevation follows "
                   "the real road (and closes on a loop): rising away → CdA/Crr too low, sinking → too high. "
                   "Braking power from the disc model is removed; without it every stop looks like a drop.")
        self.controls(has_amb=bool(r.df["amb_raw"].notna().any()))
        if self.brake is None:
            st.warning("Braking energy isn't available (section 5 is off or failed), so braking is ignored here.")
        try:
            weather = self.weather()
        except Exception as e:
            st.error(f"Could not get weather: {e}. Choose *Manual (constant)* to enter it yourself.")
            return
        try:
            res = self.analyse(weather)
        except Exception as e:
            st.error(f"Virtual-elevation analysis failed: {e}")
            return
        self.lag_controls()
        self.fit_controls()
        self.power_calibration(weather)
        f = res.frame
        m = st.columns(5)
        m[0].metric("VE error (RMS)", f"{res.rms_m:.2f} m", f"braking ignored {res.rms_nobrake_m:.2f} m",
                    delta_color="off")
        m[1].metric("VE drift at end", f"{res.drift_m:+.2f} m",
                    f"braking ignored {f['err_nobrake_m'].dropna().iloc[-1]:+.2f} m"
                    if f["err_nobrake_m"].notna().any() else None, delta_color="off",
                    help="Positive: VE ends above the road → more energy than drag+rolling account for "
                         "(CdA/Crr too low, or braking under-estimated).")
        m[2].metric("Air density (mean)", f"{f['rho'].mean():.4f} kg/m³",
                    f"{f['rho'].min():.4f}–{f['rho'].max():.4f} · {f['temp_C'].mean():.1f} °C · "
                    f"{f['p_hPa'].mean():.0f} hPa", delta_color="off",
                    help="Worked out every second at your recorded elevation: pressure moved from the weather "
                         f"data's elevation ({weather.grid_elevation_m:.0f} m) to yours, weather temperature "
                         "moved with the standard lapse rate (6.5 K/km) unless the ambient sensor is used, "
                         "and the same amount of water vapour. The range is over the region.")
        if not f["alt_m"].notna().any():
            st.warning(f"This ride has no elevation, so air density is taken at the weather data's elevation "
                       f"({weather.grid_elevation_m:.0f} m).")
        wf = weather.at([r.df["timestamp"].iloc[0] + pd.Timedelta(seconds=float(f["t_s"].mean()))]).iloc[0]
        m[3].metric("Wind at 10 m", f"{wf['wind_ms']:.1f} m/s", f"from {wf['wind_from_deg']:.0f}° · "
                    f"{weather.source}", delta_color="off")
        m[4].metric("Mean headwind (rider)", f"{f['headwind_ms'].mean():+.2f} m/s",
                    f"wind factor {res.params.wind_factor:.2f}", delta_color="off")

        st.plotly_chart(self.figure(f).update_layout(meta=dict(ride_link="series", zoom_id=app.zoom_id("aero"))),
                        key=f"aero_{app.region.version}", config={"displaylogo": False})

        c = st.columns([2, 3])
        with c[0]:
            st.markdown("**Energy budget for the region**")
            st.dataframe(res.budget(), column_config={"kJ": st.column_config.NumberColumn(format="%.2f")})
        with c[1]:
            st.markdown("**How to read it**")
            st.markdown("- Pick a region that starts and ends at the same place (a lap) – VE drift should be ≈ 0.\n"
                        "- Change CdA until the laps line up; Crr shifts VE mostly at low speed, CdA at high speed.\n"
                        "- Compare the solid and dashed lines to see how much the braking correction matters.\n"
                        "- Gusty or sheltered roads: adjust the wind factor, or use calm-day rides.")
        cols = ["t_s", "speed_ms", "power_W", "alt_m", "heading_deg", "wind_ms", "wind_from_deg", "headwind_ms",
                "v_air_ms", "rho", "temp_C", "p_hPa", "P_aero", "P_roll", "P_brake", "ve_m", "ve_nobrake_m"]
        t0, t1 = app.region.t_range
        st.download_button("Download virtual elevation for this region (CSV)", f[cols].to_csv(index=False),
                           file_name=f"{r.name}_chung_{t0:.1f}-{t1:.1f}min.csv", mime="text/csv")


# ====================================================================== wind arrows on the map
class WindArrows:
    """Arrows on the route map showing where the wind blows towards (Open-Meteo 10 m wind, or manual).
    N arrows are spread evenly along the selected region, each with the wind at the time you passed;
    the length is proportional to the wind speed (the strongest is 15 % of the region's size)."""

    N = 8
    COLOUR = "#00a8e8"                  # bright cyan, drawn over a white halo: stands out from the colour scale
    LABEL_COLOUR = "#005f86"
    COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

    def __init__(self, ride: Ride, t_range: tuple[float, float], weather: Weather):
        self.ride, self.t_range, self.weather = ride, t_range, weather

    @classmethod
    def compass(cls, deg: float) -> str:
        return cls.COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]

    def arrows(self) -> pd.DataFrame:
        """Arrow anchor points: lat, lon, east_m, north_m (from the ride start), time, wind_ms, wind_from_deg."""
        g = self.ride.df.dropna(subset=["lat", "lon"])
        g = g[g["t_min"].between(*self.t_range)]
        if len(g) < 2:
            return pd.DataFrame()
        d = g["dist_km"].ffill().fillna(0).to_numpy()
        targets = np.linspace(d[0], d[-1], self.N + 2)[1:-1] if d[-1] > d[0] else np.linspace(0, 0, 1)
        idx = np.unique(np.clip(np.searchsorted(d, targets), 0, len(g) - 1))
        pts = g.iloc[idx]
        w = self.weather.at(pts["timestamp"])
        east, north = self.ride.local_xy(pts)
        return pd.DataFrame({"lat": pts["lat"].to_numpy(), "lon": pts["lon"].to_numpy(), "east_m": east,
                             "north_m": north, "time": pts["timestamp"].to_numpy(),
                             "wind_ms": w["wind_ms"].to_numpy(), "wind_from_deg": w["wind_from_deg"].to_numpy()})

    def add(self, fig: go.Figure, basemap: bool) -> go.Figure:
        a = self.arrows()
        if a.empty or not (a["wind_ms"] > 0.05).any():
            return fig
        g = self.ride.df.dropna(subset=["lat", "lon"])
        g = g[g["t_min"].between(*self.t_range)]
        ex, ny = self.ride.local_xy(g)
        size_m = max(float(np.hypot(np.ptp(ex), np.ptp(ny))), 100.0)
        L_max = 0.15 * size_m
        w_max = float(a["wind_ms"].max())
        k = (fig.layout.meta or {}).get("xy_unit_m", 1.0) if not basemap else 1.0
        coslat = np.cos(np.radians(float(a["lat"].mean())))
        xs, ys, text = [], [], []
        for _, r in a.iterrows():
            if r["wind_ms"] <= 0.05:
                continue
            L = L_max * r["wind_ms"] / w_max
            to = np.radians(r["wind_from_deg"] + 180)                  # direction the wind blows towards
            u = np.array([np.sin(to), np.cos(to)])                     # east, north
            c = np.array([r["east_m"], r["north_m"]])
            tail, tip = c - 0.5 * L * u, c + 0.5 * L * u
            heads = [tip - 0.35 * L * np.array([np.sin(to + s), np.cos(to + s)]) for s in (0.45, -0.45)]
            label = (f"Wind at 10 m: {r['wind_ms']:.1f} m/s from {r['wind_from_deg']:.0f}° "
                     f"({self.compass(r['wind_from_deg'])})<br>{pd.Timestamp(r['time']).strftime('%H:%M')} UTC")
            for seg in ((tail, tip), (heads[0], tip, heads[1])):
                for p in seg:
                    xs.append(p[0]); ys.append(p[1]); text.append(label)
                xs.append(None); ys.append(None); text.append(None)
        if basemap:
            lat0, lon0 = float(g["lat"].iloc[0]), float(g["lon"].iloc[0])
            e0, n0 = self.ride.local_xy(g.iloc[:1])
            lat = [None if y is None else lat0 + np.degrees((y - n0[0]) / 6371000.0) for y in ys]
            lon = [None if x is None else lon0 + np.degrees((x - e0[0]) / (6371000.0 * coslat)) for x in xs]
            for name, colour, width in (("wind halo", "white", 7), ("wind", self.COLOUR, 3.5)):
                fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines", name=name, text=text,
                                            line=dict(color=colour, width=width),
                                            hovertemplate="%{text}<extra></extra>"))
        else:
            x = [None if v is None else v / k for v in xs]
            y = [None if v is None else v / k for v in ys]
            for name, colour, width in (("wind halo", "white", 6.5), ("wind", self.COLOUR, 3)):
                fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, text=text,
                                         line=dict(color=colour, width=width), hovertemplate="%{text}<extra></extra>"))
        # summary: vector-mean wind over the region
        rad = np.radians(a["wind_from_deg"])
        um, vm = float((a["wind_ms"] * np.sin(rad)).mean()), float((a["wind_ms"] * np.cos(rad)).mean())
        frm = np.degrees(np.arctan2(um, vm)) % 360
        fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.99, xanchor="left", yanchor="top",
                           showarrow=False, align="left", bgcolor="rgba(255,255,255,0.85)",
                           bordercolor=self.COLOUR, borderwidth=1, font=dict(color=self.LABEL_COLOUR, size=12),
                           text=f"Wind (10 m) from {self.compass(frm)} ({frm:.0f}°), "
                                f"{a['wind_ms'].min():.1f}–{w_max:.1f} m/s · {self.weather.source}")
        return fig


# ====================================================================== chart → map hover link
class MapHoverLink:
    """Moves a marker along the route map as the cursor moves along any time-series chart, and keeps
    each chart's zoom across reruns. Hover and zoom events never reach Python, so this is done in the
    browser (map_hover_link.js, mounted as an st.components.v2 component). Charts take part via
    layout.meta: ride_link = "series" or "map"; zoom_id (see RideTempApp.zoom_id)."""

    MAX_POINTS = 5000

    def __init__(self, ride: Ride, x: str, with_route: bool = True, on_full_ride=None):
        self.ride, self.x, self.with_route = ride, x, with_route
        self.on_full_ride = on_full_ride or (lambda: None)     # double-click on a full_on_dblclick chart

    @staticmethod
    @st.cache_resource
    def _component():
        # registered once per server: re-registering on every rerun would log a warning each time
        return st.components.v2.component("ride_map_hover_link",
                                          js=(APP_DIR / "map_hover_link.js").read_text(encoding="utf-8"))

    def payload(self) -> dict:
        """The route with x on the charts' axis: minutes, km, or UTC epoch ms (clock)."""
        if not self.with_route:
            return {"mode": self.x, "x": [], "lat": [], "lon": [], "east_m": [], "north_m": []}
        d = self.ride.df.dropna(subset=["lat", "lon"])
        if self.x == "distance":
            xv = np.maximum.accumulate(d["dist_km"].ffill().fillna(0).to_numpy())
        elif self.x == "clock":
            xv = (d["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy() * 1000
        else:
            xv = d["t_min"].to_numpy()
        east, north = self.ride.local_xy(d)
        step = max(1, int(np.ceil(len(d) / self.MAX_POINTS)))
        sl = slice(None, None, step)
        return {"mode": self.x, "x": np.round(xv[sl], 5).tolist(),
                "lat": np.round(d["lat"].to_numpy()[sl], 7).tolist(),
                "lon": np.round(d["lon"].to_numpy()[sl], 7).tolist(),
                "east_m": np.round(east[sl], 2).tolist(), "north_m": np.round(north[sl], 2).tolist()}

    def mount(self):
        self._component()(data=self.payload(), key="ride_map_hover_link", on_full_ride_change=self.on_full_ride)


# ====================================================================== parameters file (.json)
class ParameterFile:
    """Save every setting that describes the bike, sensors and models to a .json file, and load it back
    for another ride, so the values don't have to be typed in again. Plot/map display options and the
    selected region aren't applied on load (the region is recorded for reference only)."""

    FORMAT, VERSION = "brakeometer-parameters", 1
    UPLOAD_KEY = "param_upload"

    @staticmethod
    def groups() -> dict[str, dict[str, tuple[str, object]]]:
        """JSON group → {name in the file: (session-state key, default)}."""
        bh, ae = BrakeEnergySection, AeroSection
        return {
            "fit_fields": {"disc_field": ("disc_field", "ext_temp"), "ambient_field": ("amb_field", "int_temp"),
                           "temp_file_max_gap_s": ("temp_max_gap_s", 5.0)},
            "sensor_offsets": {"disc_C": ("disc_off", 0.0), "ambient_C": ("amb_off", 0.0)},
            "rider": {"mass_kg": ("mass_kg", 85.0)},
            "elevation": {"terrain_model": ("elev_dem", False), "source": ("elev_source", next(iter(DEM_SOURCES)))},
            "disc_model": {k: (bh.P + k, v) for k, v in bh.DEFAULTS.items()},
            "aero": {k: (ae.P + k, v) for k, v in ae.DEFAULTS.items()},
            "aero_fit_fixed": {k: (ae.P + "fix_" + k, v) for k, v in ae.FIT_FIXED_DEFAULT.items()},
            "aero_fit_ranges": {k: (ae.P + k, v) for k, v in ae.range_defaults().items()},
            "laps": {k.removeprefix("lap_"): (k, v) for k, v in bh.LAP_DEFAULTS.items() if k != "lap_source"},
        }

    def __init__(self, app: "RideTempApp"):
        self.app = app

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict:
        ss, r = st.session_state, self.app.ride
        out = {"format": self.FORMAT, "version": self.VERSION,
               "exported_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
        if r is not None:
            out["ride"] = {"name": r.name, "start_utc": r.df["timestamp"].iloc[0].isoformat(),
                           "region_min": [round(float(v), 3) for v in self.app.region.t_range]}
        for g, items in self.groups().items():
            out[g] = {name: self._plain(ss.get(key, default)) for name, (key, default) in items.items()}
        return out

    @staticmethod
    def _plain(v):
        if isinstance(v, (np.generic,)):
            return v.item()
        return v

    def download(self):
        name = Path(self.app.ride.name).stem if self.app.ride is not None else "ride"
        st.sidebar.download_button("Save parameters (.json)", json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                                   file_name=f"{name}_parameters.json", mime="application/json", width="stretch",
                                   help="Sensor offsets, FIT fields, mass, disc/sensor/cooling model, "
                                        "Chung inputs and fit tick boxes.")

    # ------------------------------------------------------------------ import
    @classmethod
    def apply(cls, data: dict) -> tuple[int, list[str]]:
        """Write the file's values into session state (call from a callback). → (n applied, problems)."""
        if data.get("format") != cls.FORMAT:
            raise ValueError("not a Brakeometer parameters file")
        ss, n, bad = st.session_state, 0, []
        for g, items in cls.groups().items():
            for name, val in (data.get(g) or {}).items():
                if name not in items:
                    bad.append(f"{g}.{name} (unknown)")
                    continue
                key, default = items[name]
                try:
                    if isinstance(default, bool):
                        val = bool(val)
                    elif isinstance(default, int):
                        val = int(val)
                    elif isinstance(default, float):
                        val = float(val)
                    elif isinstance(default, str):
                        val = str(val)
                except (TypeError, ValueError):
                    bad.append(f"{g}.{name} = {val!r}")
                    continue
                ss[key] = val
                n += 1
        if "smoothing" in (data.get("disc_model") or {}):
            # select_slider: snap to the nearest available λ
            ss[BrakeEnergySection.P + "smoothing"] = min(BrakeEnergySection.SMOOTHING,
                                                         key=lambda s: abs(np.log(s / max(ss[BrakeEnergySection.P + "smoothing"], 1e-12))))
        if "amb_const" in (data.get("disc_model") or {}):
            ss[BrakeEnergySection.P + "amb_keep"] = True       # don't replace it with the new ride's default
        ss.pop(AeroSection.P + "fit_out", None)
        ss.pop(AeroSection.P + "fit_prev", None)
        return n, bad

    @classmethod
    def _on_upload(cls):
        f = st.session_state.get(cls.UPLOAD_KEY)
        if f is None:
            return
        try:
            n, bad = cls.apply(json.loads(f.getvalue().decode("utf-8")))
            msg = ("success", f"Loaded {n} parameters from {f.name}." +
                   (f" Skipped: {', '.join(bad)}." if bad else ""))
        except Exception as e:
            msg = ("error", f"Could not load {f.name}: {e}")
        st.session_state["param_msg"] = msg

    @classmethod
    def upload(cls):
        sb = st.sidebar
        sb.file_uploader("Load parameters (.json)", type=["json"], key=cls.UPLOAD_KEY, on_change=cls._on_upload,
                         help="A file saved with *Save parameters* (bottom of the sidebar). Load it before or "
                              "after the FIT file.")
        msg = st.session_state.get("param_msg")
        if msg:
            getattr(sb, msg[0])(msg[1])


# ====================================================================== the app
class RideTempApp:
    def __init__(self):
        st.set_page_config(page_title="Ride temperatures", page_icon="🌡️", layout="wide")
        self.settings = Settings()
        self.ride: Ride | None = None
        self.source: FitSource | None = None
        self.region: Region | None = None
        self.brake_res: BrakeHeatResult | None = None
        self.brake_err: str | None = None
        self.temp_name: str | None = None              # second FIT file the temperatures came from
        self.elev_name: str | None = None              # terrain model the elevation came from (None = device)

    # ------------------------------------------------------------------ data
    @staticmethod
    @st.cache_data(show_spinner="Reading FIT file…")
    def _fields(data: bytes) -> list[str]:
        return Ride.temperature_fields(data)

    @staticmethod
    @st.cache_data(show_spinner="Reading FIT file…")
    def _load(data: bytes, name: str, disc: str | None, amb: str | None) -> Ride:
        return Ride.from_fit(data, disc=disc, ambient=amb, name=name)

    @staticmethod
    @st.cache_data(show_spinner="Syncing the temperature file to the GPS file…")
    def _load_two(data: bytes, tdata: bytes, name: str, disc: str | None, amb: str | None,
                  offset_s: float, max_gap_s: float) -> Ride:
        return Ride.from_fits(data, tdata, disc=disc, ambient=amb, offset_s=offset_s, max_gap_s=max_gap_s,
                              name=name)

    @staticmethod
    @st.cache_data(show_spinner="Lining up the two recordings…")
    def _clock_offset(data: bytes, tdata: bytes) -> tuple[float, float]:
        return estimate_clock_offset(read_fit(data), read_fit(tdata))

    @staticmethod
    @st.cache_data(show_spinner="Fetching terrain elevation along the route…", max_entries=16)
    def _terrain(lat: np.ndarray, lon: np.ndarray, source: str) -> np.ndarray:
        return TerrainElevation(source).profile(lat, lon)

    def elevation_section(self):
        """Optional: replace the device's altitude with a terrain model's elevation along the GPS track."""
        sb, ss, r = st.sidebar, st.session_state, self.ride
        ss.setdefault("elev_dem", False)
        ss.setdefault("elev_source", next(iter(DEM_SOURCES)))
        if ss["elev_source"] not in DEM_SOURCES:
            ss["elev_source"] = next(iter(DEM_SOURCES))
        on = sb.checkbox("Elevation from terrain model", key="elev_dem", disabled=not r.has_gps,
                         help="Use an open digital elevation model along the GPS track instead of the "
                              "altimeter in the FIT file(s). Used everywhere: charts, virtual elevation, climbs "
                              "and air density. Sends the route's GPS points to the chosen service "
                              "(OpenTopoData or Open-Meteo).")
        if not (on and r.has_gps):
            return
        sb.selectbox("Terrain model", list(DEM_SOURCES), format_func=DEM_SOURCES.get, key="elev_source",
                     help="EU-DEM 25 m is the most detailed in Europe (interpolated; ~1 s per 2.5 km of route "
                          "because of the free service's rate limit). Copernicus 90 m is quick but stepped.")
        d = r.df
        try:
            h = self._terrain(d["lat"].to_numpy(float), d["lon"].to_numpy(float), ss["elev_source"])
        except Exception as e:
            sb.warning(f"Terrain elevation unavailable ({e}) – using the FIT file's altitude.")
            return
        h = pd.Series(h, index=d.index).interpolate(limit_area="inside")   # across GPS dropouts
        if h.notna().sum() < 2:
            sb.warning("The terrain model has no data here – using the FIT file's altitude.")
            return
        dev = d["altitude"].copy()
        d["altitude_device"] = dev
        d["altitude"] = h
        self.elev_name = DEM_SOURCES[ss["elev_source"]].split(" · ")[0]
        diff = (h - dev).dropna()
        sb.caption(f"Terrain elevation {h.min():.0f}–{h.max():.0f} m"
                   + (f"; FIT altitude differs by {diff.mean():+.1f} m on average (± {diff.std():.1f} m)."
                      if len(diff) else " (the FIT file has no altitude)."))

    @staticmethod
    def _use_offset(value: float):
        st.session_state["temp_offset_s"] = float(value)

    def temp_file_section(self, data: bytes) -> tuple[bytes, str] | None:
        """Optional second FIT file holding the temperatures (e.g. a phone app's recording), synced to the
        GPS file by timestamp. → (bytes, name) of the temperature file, or None to use the GPS file's own."""
        sb, ss = st.sidebar, st.session_state
        ss.setdefault("temp_offset_s", 0.0)
        ss.setdefault("temp_max_gap_s", 5.0)
        if not sb.checkbox("Temperatures from a second FIT file", key="temp_two",
                           help="Use the GPS, speed, power and elevation of the file above (e.g. the Garmin) "
                                "with the temperatures recorded in another FIT file (e.g. an Android app), "
                                "matched by timestamp."):
            return None
        up = sb.file_uploader("Temperature FIT file", type=["fit"], key="temp_fit_upload")
        c1, c2 = sb.columns(2)
        c1.number_input("Clock offset (s)", -3600.0, 3600.0, step=1.0, key="temp_offset_s",
                        help="Added to the temperature file's timestamps. Positive if its clock runs behind "
                             "the GPS file's.")
        c2.number_input("Max gap (s)", 1.0, 120.0, step=1.0, key="temp_max_gap_s",
                        help="Temperatures aren't interpolated across longer gaps in the temperature file.")
        if up is None:
            sb.caption("Upload the temperature file – until then the GPS file's own fields are used.")
            return None
        tdata = up.getvalue()
        off, r = self._clock_offset(data, tdata)
        if np.isfinite(off):
            c = sb.columns([3, 2], vertical_alignment="center")
            c[0].caption(f"Speed traces line up best at **{off:+.0f} s** (r = {r:.3f}).")
            c[1].button(f"Use {off:+.0f} s", on_click=self._use_offset, args=(off,), width="stretch",
                        disabled=float(ss["temp_offset_s"]) == off)
        else:
            sb.caption("The temperature file has no speed to line up with, so the offset can't be estimated – "
                       "both clocks are usually GPS/network time, so 0 s is a good start.")
        return tdata, up.name

    SOURCES = (UploadSource, GarminSource, SampleSource)

    def load_section(self) -> bool:
        st.sidebar.header("1 · Ride")
        cls = st.sidebar.radio("Source", self.SOURCES, format_func=lambda c: c.label, key="source")
        ParameterFile.upload()
        self.source = cls()
        got = self.source.render()
        if got is None:
            return False
        data, name = got
        temp = self.temp_file_section(data)

        try:
            fields = self._fields(temp[0] if temp else data)
        except Exception as e:
            st.error(f"Could not read the FIT file: {e}")
            return False
        opts = ["(none)"] + fields
        # defaults: the Connect IQ names; otherwise (e.g. a phone app's file) disc = its first candidate field
        for key, pref, fallback in (("disc_field", "ext_temp", fields[0] if fields else "(none)"),
                                    ("amb_field", "int_temp", "(none)")):
            if st.session_state.get(key) not in opts:
                st.session_state[key] = pref if pref in opts else fallback
        c1, c2 = st.sidebar.columns(2)
        disc = c1.selectbox("Disc field", opts, key="disc_field")
        amb = c2.selectbox("Ambient field", opts, key="amb_field")
        disc, amb = None if disc == "(none)" else disc, None if amb == "(none)" else amb
        self.temp_name = temp[1] if temp else None
        if temp:
            try:
                self.ride = self._load_two(data, temp[0], name, disc, amb, float(st.session_state["temp_offset_s"]),
                                           float(st.session_state["temp_max_gap_s"]))
            except Exception as e:
                st.error(f"Could not sync the temperature file: {e}")
                return False
            matched = self.ride.df["disc_raw"].notna().mean() if disc else np.nan
            if disc and matched < 0.5:
                st.sidebar.warning(f"Temperatures matched on only {matched:.0%} of the GPS records – check the "
                                   "clock offset and that both files are from the same ride.")
            elif disc:
                st.sidebar.caption(f"Temperatures matched on {matched:.0%} of the GPS records.")
        else:
            self.ride = self._load(data, name, disc, amb)
        self.elevation_section()
        self.region = Region(self.ride)
        return True

    # ------------------------------------------------------------------ sidebar
    def settings_section(self):
        s, r = self.settings, self.ride
        sb = st.sidebar
        sb.header("2 · Plot")
        s.x = sb.radio("X axis", list(AXES), format_func=lambda k: AXES[k], horizontal=True, key="x_axis")
        c1, c2, c3 = sb.columns(3)
        s.speed = c1.checkbox("Speed", value=r.has_speed, disabled=not r.has_speed, key="show_speed")
        s.power = c2.checkbox("Power" if r.has_power else "Power (none)", value=r.has_power,
                              disabled=not r.has_power, key="show_power",
                              help="From a power meter, when the ride has one. Shown on both charts.")
        s.elevation = c3.checkbox("Elevation", value=r.has_altitude, disabled=not r.has_altitude,
                                  key="show_elevation")

        sb.header("3 · Sensor offsets")
        c1, c2 = sb.columns(2)
        for k, v in (("disc_off", 0.0), ("amb_off", 0.0), ("mass_kg", 85.0)):
            st.session_state.setdefault(k, v)
        s.disc_offset = c1.number_input("Disc (°C)", -20.0, 20.0, step=0.1, format="%.2f", key="disc_off")
        s.amb_offset = c2.number_input("Ambient (°C)", -20.0, 20.0, step=0.1, format="%.2f", key="amb_off")

        # braking power is needed for the map colours below, before section 5 draws its own widgets
        self.brake_res, self.brake_err = (BrakeEnergySection(self).compute()
                                          if st.session_state.get("show_brake", True) else (None, None))
        if self.brake_res is not None:
            f = self.brake_res.frame
            r.df["q_brake_W"] = np.interp(r.df["t_min"] * 60, f["t_s"], f["q_W"], left=np.nan, right=np.nan)

        sb.header("4 · Map")
        s.show_map = sb.checkbox("Show map", value=r.has_gps, disabled=not r.has_gps, key="show_map")
        s.map_side = sb.checkbox("Keep map beside the charts", value=True, key="map_side", disabled=not s.show_map,
                                 help="The map stays in view on the right while you scroll the charts. "
                                      "Untick for full-width charts with the map at the bottom.")
        colours = [k for k in Ride.MAP_COLOURS if k != "q_brake" or self.brake_res is not None]
        if st.session_state.get("map_colour") not in colours:
            st.session_state["map_colour"] = "disc"       # e.g. Q_brake chosen, then braking switched off
        s.map_colour = sb.selectbox("Colour by", colours, format_func=Ride.MAP_COLOURS.get, key="map_colour",
                                    help="Q_brake: braking power into the disc from the inverse heat model "
                                         "(needs section 5 on).")
        s.tiles = sb.checkbox("Background map tiles", value=True, key="tiles",
                              help="Untick to draw the route on plain axes (works offline).")
        s.wind_arrows = sb.checkbox("Wind arrows", value=True, key="map_wind", disabled=not s.show_map,
                                    help="Arrows along the route pointing where the wind blows towards "
                                         "(10 m wind from the Chung section's weather source, at the time you "
                                         "passed). Longer = stronger.")
        s.fix_scale = sb.checkbox("Fixed colour scale", value=False, key="fix_scale",
                                  help="Keep the same colours while zooming, so regions are comparable.")
        if s.fix_scale:
            _, vals, _ = r.map_frame("time", None, s.map_colour, s.disc_offset, s.amb_offset)
            lo, hi = (float(vals.min()), float(vals.max())) if len(vals) else (0.0, 1.0)
            c1, c2 = sb.columns(2)
            s.cmin = c1.number_input("min", value=round(lo, 1), key=f"cmin_{s.map_colour}")
            s.cmax = c2.number_input("max", value=round(hi, 1), key=f"cmax_{s.map_colour}")
        else:
            s.cmin = s.cmax = None

        sb.header("5 · Braking energy")
        s.brake = sb.checkbox("Estimate energy into the disc", value=True, key="show_brake",
                              help="Inverse heat-conduction model (settings in the main page).")
        s.mass_kg = float(sb.number_input("Rider + bike mass (kg)", 30.0, 200.0, step=0.5, key="mass_kg",
                                          help="Used for the braking-event energy check and the Chung analysis."))

        sb.header("6 · Aerodynamics (Chung)")
        s.aero = sb.checkbox("Virtual elevation", value=r.has_power, disabled=not r.has_power, key="show_aero",
                             help="Needs a power meter." if not r.has_power else
                             "Chung's virtual-elevation method with your CdA and Crr, or a least-squares fit of them.")
        if s.aero:
            AeroSection.sidebar()

        sb.header("7 · Parameters file")
        ParameterFile(self).download()

    # ------------------------------------------------------------------ region controls
    def _on_slider(self):
        a0, a1 = st.session_state[self._slider_key]
        self.region.set(*self.region.from_axis(self.settings.x, a0, a1))

    @property
    def _slider_key(self) -> str:
        return f"region_slider_{self.settings.x}_{self.region.version}"

    def region_section(self):
        x, reg = self.settings.x, self.region
        lo, hi = reg.axis_limits(x)
        unit = "km" if x == "distance" else "min"
        cur = reg.to_axis(x)
        cols = st.columns([8, 1, 1])
        cols[0].slider(f"Region ({unit})", lo, hi, value=(max(lo, cur[0]), min(hi, cur[1])),
                       step=max((hi - lo) / 2000, 0.001), format="%.2f",
                       key=self._slider_key, on_change=self._on_slider)
        cols[1].button("↶ Undo", on_click=reg.back, disabled=not reg.state["history"], width="stretch",
                       help="Undo the last zoom")
        cols[2].button("Full ride", on_click=reg.reset, disabled=reg.is_full, width="stretch")

        # one-sample steps for each end of the region
        start_txt, end_txt = reg.edge_info(x)
        b = st.columns([1, 1, 4, 2, 4, 1, 1], vertical_alignment="center")
        b[0].button("◀", key="start_back", on_click=reg.nudge, args=("start", -1), width="stretch",
                    help="Move the start one sample earlier")
        b[1].button("▶", key="start_fwd", on_click=reg.nudge, args=("start", +1), width="stretch",
                    help="Move the start one sample later")
        b[2].markdown(f"**Start** {start_txt}")
        b[4].markdown(f"<div style='text-align:right'><b>End</b> {end_txt}</div>", unsafe_allow_html=True)
        b[5].button("◀", key="end_back", on_click=reg.nudge, args=("end", -1), width="stretch",
                    help="Move the end one sample earlier")
        b[6].button("▶", key="end_fwd", on_click=reg.nudge, args=("end", +1), width="stretch",
                    help="Move the end one sample later")
        st.caption("Tip: drag across the first chart, or box/lasso-select points on the map, to zoom into that region; double-click the first chart for the full ride. "
                   "◀ ▶ move the start or end by one recorded point.")

    # ------------------------------------------------------------------ selection handling
    def _window(self) -> pd.DataFrame:
        s = self.settings
        return self.ride.window("time", self.region.t_range, s.disc_offset, s.amb_offset)

    def _apply_points(self, t_values):
        t = np.asarray([v for v in t_values if v is not None and np.isfinite(v)], dtype=float)
        if len(t) >= 2:
            self.region.set(t.min(), t.max())

    def on_trace_select(self, key: str, window: pd.DataFrame | None = None):
        """Box selection on a time-series chart → zoom to its x-range. With `window` (the rows exactly as
        plotted, single trace chart) the selected points are used; otherwise the box's x-range."""
        sel = st.session_state.get(key, {}).get("selection", {})
        idx = [p.get("point_index") for p in sel.get("points", []) if p.get("point_index") is not None]
        if idx and window is not None:
            idx = [i for i in idx if 0 <= i < len(window)]
            self._apply_points(window["t_min"].iloc[idx])
            return
        box = sel.get("box") or []
        if box and box[0].get("x"):
            a0, a1 = box[0]["x"][:2]
            if self.settings.x == "clock":
                t0 = self.ride.df["timestamp"].iloc[0]
                a0, a1 = [(pd.Timestamp(v).tz_localize("UTC") if pd.Timestamp(v).tzinfo is None
                           else pd.Timestamp(v)) - t0 for v in (a0, a1)]
                a0, a1 = a0.total_seconds() / 60, a1.total_seconds() / 60
            self.region.set(*self.region.from_axis(self.settings.x, float(a0), float(a1)))

    def on_map_select(self, key: str, frame: pd.DataFrame):
        """Box/lasso selection on the map → zoom to the time span of the selected points."""
        sel = st.session_state.get(key, {}).get("selection", {})
        idx = [p.get("point_index") for p in sel.get("points", [])
               if p.get("curve_number") == 1 and p.get("point_index") is not None]
        idx = [i for i in idx if 0 <= i < len(frame)]
        self._apply_points(frame["t_min"].iloc[idx])

    # ------------------------------------------------------------------ charts
    def zoom_id(self, chart: str) -> str:
        """layout.meta.zoom_id: Streamlit redraws a chart from scratch whenever its data change (e.g. a new
        CdA), which loses the user's zoom. map_hover_link.js remembers the zoom of each zoom_id and puts it
        back on the redrawn chart. A new region, ride or x axis gives a new id, so the zoom resets then."""
        return f"{chart}|{self.ride.name}|{self.region.version}|{self.settings.x}"

    def trace_section(self):
        s, r = self.settings, self.ride
        # exactly the rows Ride.plot draws, so point_index maps back to the right sample
        window = r.window(s.x, self.region.to_axis(s.x), s.disc_offset, s.amb_offset)
        fig = r.plot(x=s.x, xrange=self.region.to_axis(s.x), speed=s.speed, power=s.power,
                     disc_offset=s.disc_offset, amb_offset=s.amb_offset, power_smooth_s=s.power_avg,
                     elevation=s.elevation, height=480, show=False)
        fig.update_layout(dragmode="select", selectdirection="h", title=None,
                          margin=dict(t=20), meta=dict(ride_link="series", zoom_id=self.zoom_id("trace"), full_on_dblclick=True))
        key = f"trace_{self.region.version}"
        st.plotly_chart(fig, key=key, on_select=lambda: self.on_trace_select(key, window),
                        selection_mode=("box",), config={"displaylogo": False})

    def map_section(self):
        s, r = self.settings, self.ride
        if not (s.show_map and r.has_gps):
            return
        xr = self.region.t_range
        frame, _, _ = r.map_frame("time", xr, s.map_colour, s.disc_offset, s.amb_offset)
        fig = r.map(x="time", xrange=xr, colour_by=s.map_colour, disc_offset=s.disc_offset,
                    amb_offset=s.amb_offset, cmin=s.cmin, cmax=s.cmax, basemap=s.tiles,
                    height=self.MAP_SIDE_HEIGHT if s.map_side else 560,
                    width_px=self.MAP_SIDE_WIDTH if s.map_side else 1000, show=False)
        if s.wind_arrows:
            try:
                WindArrows(r, xr, AeroSection(self, None).weather()).add(fig, basemap=s.tiles)
            except Exception as e:                       # e.g. offline: the map still works without arrows
                st.caption(f"Wind arrows unavailable: {e}")
        fig.update_layout(dragmode="lasso", title=None, margin=dict(t=10),
                          meta={**(fig.layout.meta or {}), "ride_link": "map"})
        key = f"map_{self.region.version}_{s.tiles}"
        st.plotly_chart(fig, key=key, on_select=lambda: self.on_map_select(key, frame),
                        selection_mode=("box", "lasso"), config={"displaylogo": False, "scrollZoom": True})

    def stats_section(self):
        s = self.settings
        r = self.ride
        r.disc_offset, r.amb_offset = s.disc_offset, s.amb_offset
        w = self._window()
        t0, t1 = self.region.t_range
        d0, d1 = self.region.to_axis("distance")
        m = st.columns(5)
        m[0].metric("Region", f"{t1 - t0:.1f} min", f"{t0:.1f} → {t1:.1f} min", delta_color="off")
        m[1].metric("Distance", f"{d1 - d0:.2f} km", f"{d0:.2f} → {d1:.2f} km", delta_color="off")
        if w["disc_C"].notna().any():
            m[2].metric("Disc max", f"{w['disc_C'].max():.1f} °C", f"mean {w['disc_C'].mean():.1f} °C",
                        delta_color="off")
        if w["amb_C"].notna().any():
            m[3].metric("Ambient mean", f"{w['amb_C'].mean():.1f} °C", f"{w['amb_C'].min():.1f}–"
                        f"{w['amb_C'].max():.1f} °C", delta_color="off")
        if r.has_power:
            m[4].metric("Avg power", f"{w['power'].mean():.0f} W", f"speed {w['speed_kmh'].mean():.1f} km/h",
                        delta_color="off")
        with st.expander("Summary table & export"):
            st.dataframe(r.summary("time", self.region.t_range))
            cols = ["timestamp", "t_min", "dist_km", "lat", "lon", "speed_kmh", "power", "altitude",
                    "disc_raw", "amb_raw", "disc_C", "amb_C"]
            st.download_button("Download this region (CSV)", w[[c for c in cols if c in w]].to_csv(index=False),
                               file_name=f"{r.name}_{t0:.1f}-{t1:.1f}min.csv", mime="text/csv")

    # ------------------------------------------------------------------ layout
    MAP_SIDE_HEIGHT = 620
    MAP_SIDE_WIDTH = 420               # typical width of the side column (for the map's initial zoom)
    # The column holding the map sticks below Streamlit's header while the charts column scrolls.
    # Only on wide screens: narrower ones stack the columns, where a sticky map would cover the charts.
    STICKY_CSS = """<style>
    @media (min-width: 900px) {
      [data-testid="stColumn"]:has(.st-key-sticky_map) {
        position: sticky; top: 3.75rem; align-self: flex-start; z-index: 2;
      }
      /* the charts column is narrower: smaller headline numbers so five fit in a row */
      [data-testid="stHorizontalBlock"]:has(.st-key-sticky_map) [data-testid="stMetricValue"] {
        font-size: 1.45rem;
      }
    }
    </style>"""

    def content_sections(self):
        self.stats_section()
        if self.brake_res is None or not self.settings.brake:
            self.trace_section()       # otherwise the braking chart shows the same data (and selects regions)
        brake_res = (BrakeEnergySection(self).render(self.brake_res, self.brake_err)
                     if self.settings.brake else None)
        if self.settings.aero and self.ride.has_power:
            AeroSection(self, brake_res).render()

    # ------------------------------------------------------------------ run
    def run(self):
        st.title("🌡️ Ride temperatures")
        if not self.load_section():
            st.info(self.source.empty_message())
            return
        self.settings_section()
        st.caption(f"**{self.ride.name}** · disc field: `{self.ride.disc_field}` · "
                   f"ambient field: `{self.ride.amb_field}`"
                   + (f" · temperatures from **{self.temp_name}**, synced by timestamp" if self.temp_name else "")
                   + (f" · elevation from **{self.elev_name}**" if self.elev_name else ""))
        self.region_section()
        s = self.settings
        if s.show_map and self.ride.has_gps and s.map_side:
            st.markdown(self.STICKY_CSS, unsafe_allow_html=True)
            left, right = st.columns([3, 2], gap="medium")
            with right.container(key="sticky_map"):
                self.map_section()
            with left:
                self.content_sections()
        else:
            self.content_sections()
            self.map_section()
        # also keeps each chart's zoom when Streamlit redraws it (see zoom_id)
        MapHoverLink(self.ride, self.settings.x, with_route=self.settings.show_map and self.ride.has_gps,
                     on_full_ride=self.region.reset).mount()


if __name__ == "__main__":
    RideTempApp().run()

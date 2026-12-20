"""Streamlit front-end for ridetemp: disc & ambient temperature from a Garmin FIT file.

Run:  streamlit run streamlit_app.py

Zoom by selecting:
  * drag across the temperature plot (box select) → both plots zoom to that time/distance
  * box- or lasso-select points on the map        → both plots zoom to those points
  * "Undo" undoes the last zoom, "Full ride" resets
  * ◀ ▶ next to Start / End move that end of the region by one recorded point
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from garmin_api import GarminAPIError, GarminPersonalAPI, find_saved_key
from ridetemp import Ride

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
    power_avg: int = 1
    disc_offset: float = 0.0
    amb_offset: float = 0.0
    show_map: bool = True
    map_colour: str = "disc"
    tiles: bool = True
    fix_scale: bool = False
    cmin: float | None = None
    cmax: float | None = None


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


# ====================================================================== the app
class RideTempApp:
    def __init__(self):
        st.set_page_config(page_title="Ride temperatures", page_icon="🌡️", layout="wide")
        self.settings = Settings()
        self.ride: Ride | None = None
        self.source: FitSource | None = None
        self.region: Region | None = None

    # ------------------------------------------------------------------ data
    @staticmethod
    @st.cache_data(show_spinner="Reading FIT file…")
    def _fields(data: bytes) -> list[str]:
        return Ride.temperature_fields(data)

    @staticmethod
    @st.cache_data(show_spinner="Reading FIT file…")
    def _load(data: bytes, name: str, disc: str | None, amb: str | None) -> Ride:
        return Ride.from_fit(data, disc=disc, ambient=amb, name=name)

    SOURCES = (UploadSource, GarminSource, SampleSource)

    def load_section(self) -> bool:
        st.sidebar.header("1 · Ride")
        cls = st.sidebar.radio("Source", self.SOURCES, format_func=lambda c: c.label, key="source")
        self.source = cls()
        got = self.source.render()
        if got is None:
            return False
        data, name = got

        try:
            fields = self._fields(data)
        except Exception as e:
            st.error(f"Could not read the FIT file: {e}")
            return False
        opts = ["(none)"] + fields
        c1, c2 = st.sidebar.columns(2)
        disc = c1.selectbox("Disc field", opts, index=opts.index("ext_temp") if "ext_temp" in opts else 0)
        amb = c2.selectbox("Ambient field", opts, index=opts.index("int_temp") if "int_temp" in opts else 0)
        self.ride = self._load(data, name, None if disc == "(none)" else disc, None if amb == "(none)" else amb)
        self.region = Region(self.ride)
        return True

    # ------------------------------------------------------------------ sidebar
    def settings_section(self):
        s, r = self.settings, self.ride
        sb = st.sidebar
        sb.header("2 · Plot")
        s.x = sb.radio("X axis", list(AXES), format_func=lambda k: AXES[k], horizontal=True, key="x_axis")
        c1, c2 = sb.columns(2)
        s.speed = c1.checkbox("Speed", value=r.has_speed, disabled=not r.has_speed, key="show_speed")
        s.power = c2.checkbox("Power" if r.has_power else "Power (none)", value=r.has_power,
                              disabled=not r.has_power, key="show_power")
        s.power_avg = sb.slider("Power smoothing (s)", 1, 60, 1, key="power_avg", disabled=not r.has_power)

        sb.header("3 · Sensor offsets")
        c1, c2 = sb.columns(2)
        s.disc_offset = c1.number_input("Disc (°C)", -20.0, 20.0, 0.0, 0.1, format="%.2f", key="disc_off")
        s.amb_offset = c2.number_input("Ambient (°C)", -20.0, 20.0, 0.0, 0.1, format="%.2f", key="amb_off")

        sb.header("4 · Map")
        s.show_map = sb.checkbox("Show map", value=r.has_gps, disabled=not r.has_gps, key="show_map")
        s.map_colour = sb.selectbox("Colour by", list(Ride.MAP_COLOURS), format_func=Ride.MAP_COLOURS.get,
                                    key="map_colour")
        s.tiles = sb.checkbox("Background map tiles", value=True, key="tiles",
                              help="Untick to draw the route on plain axes (works offline).")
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
        st.caption("Tip: drag across the plot, or box/lasso-select points on the map, to zoom into that region. "
                   "◀ ▶ move the start or end by one recorded point.")

    # ------------------------------------------------------------------ selection handling
    def _window(self) -> pd.DataFrame:
        s = self.settings
        return self.ride.window("time", self.region.t_range, s.disc_offset, s.amb_offset)

    def _apply_points(self, t_values):
        t = np.asarray([v for v in t_values if v is not None and np.isfinite(v)], dtype=float)
        if len(t) >= 2:
            self.region.set(t.min(), t.max())

    def on_trace_select(self, key: str, window: pd.DataFrame):
        """Box selection on the temperature plot → zoom to its x-range."""
        sel = st.session_state.get(key, {}).get("selection", {})
        idx = [p.get("point_index") for p in sel.get("points", []) if p.get("point_index") is not None]
        if idx:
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
    def trace_section(self):
        s, r = self.settings, self.ride
        # exactly the rows Ride.plot draws, so point_index maps back to the right sample
        window = r.window(s.x, self.region.to_axis(s.x), s.disc_offset, s.amb_offset)
        fig = r.plot(x=s.x, xrange=self.region.to_axis(s.x), speed=s.speed, power=s.power,
                     disc_offset=s.disc_offset, amb_offset=s.amb_offset, power_smooth_s=s.power_avg,
                     height=480, show=False)
        fig.update_layout(dragmode="select", selectdirection="h", title=None,
                          margin=dict(t=20))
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
                    amb_offset=s.amb_offset, cmin=s.cmin, cmax=s.cmax, basemap=s.tiles, height=560, show=False)
        fig.update_layout(dragmode="lasso", title=None, margin=dict(t=10))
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

    # ------------------------------------------------------------------ run
    def run(self):
        st.title("🌡️ Ride temperatures")
        if not self.load_section():
            st.info(self.source.empty_message())
            return
        self.settings_section()
        st.caption(f"**{self.ride.name}** · disc field: `{self.ride.disc_field}` · "
                   f"ambient field: `{self.ride.amb_field}`")
        self.region_section()
        self.stats_section()
        self.trace_section()
        self.map_section()


if __name__ == "__main__":
    RideTempApp().run()

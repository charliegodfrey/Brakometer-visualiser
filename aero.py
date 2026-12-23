"""aero – aerodynamic drag by Chung's virtual-elevation method, with braking losses included.

Power balance each second (rider power measured at the cranks, η = drivetrain efficiency):

    η·P = m_eff·v·dv/dt + m·g·dh/dt + ½·ρ·CdA·v_air·|v_air|·v + Crr·m·g·v + P_brake

Solving for dh/dt and integrating gives the **virtual elevation** VE(t) – the road profile implied by
the power, speed and the chosen CdA and Crr. With the right CdA and Crr, VE follows the real elevation
(and returns to the start height on a loop). Too low a CdA makes VE climb away over the ride; too high
makes it sink. No fitting is done: you choose CdA and Crr and judge the result.

Braking: P_brake is the heat put into the front disc by the inverse heat model (brakeheat.py) divided
by the front disc's share of all braking. Without it, every brake application looks like a sudden
loss of elevation.

Wind and air density come from Open-Meteo (historical forecast, or ERA5 reanalysis) at the ride's
location: 10 m wind × a wind factor (lower at rider height) is projected onto the GPS heading; ρ is
calculated from temperature, humidity and pressure, with the pressure corrected from the weather grid's
elevation to the ride's altitude.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

G0 = 9.80665
R_DRY, R_VAP = 287.058, 461.495          # J/(kg K)
EARTH_R = 6371000.0

OPEN_METEO_URLS = {
    "forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",   # 2022 →, high resolution
    "era5": "https://archive-api.open-meteo.com/v1/archive",                    # 1940 →, ~5 days behind
}
HOURLY = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
COLUMNS = ["temp_C", "rh_pct", "p_surface_hPa", "wind_ms", "wind_from_deg"]


# ====================================================================== air
def saturation_vapour_pressure(T_C):
    """Over water, Pa (Buck 1996)."""
    T = np.asarray(T_C, float)
    return 611.21 * np.exp((18.678 - T / 234.5) * (T / (257.14 + T)))


def air_density(T_C, rh_pct, p_Pa):
    """Moist-air density, kg/m³."""
    T_K = np.asarray(T_C, float) + 273.15
    pv = np.clip(np.asarray(rh_pct, float), 0, 100) / 100 * saturation_vapour_pressure(T_C)
    return (np.asarray(p_Pa, float) - pv) / (R_DRY * T_K) + pv / (R_VAP * T_K)


def pressure_at(p_Pa, from_elev_m, to_elev_m, T_C):
    """Hypsometric correction of pressure between two elevations (isothermal over the difference)."""
    T_K = np.asarray(T_C, float) + 273.15
    return np.asarray(p_Pa, float) * np.exp(-G0 * (np.asarray(to_elev_m, float) - from_elev_m) / (R_DRY * T_K))


# ====================================================================== weather
@dataclass
class Weather:
    """Hourly (or constant) weather at one point. frame is indexed by UTC time with COLUMNS;
    grid_elevation_m is the height the surface pressure refers to."""
    frame: pd.DataFrame
    grid_elevation_m: float
    source: str
    lat: float | None = None
    lon: float | None = None

    @classmethod
    def manual(cls, wind_ms: float, wind_from_deg: float, temp_C: float, rh_pct: float,
               p_hPa: float, elevation_m: float) -> "Weather":
        """Constant weather; p_hPa is the pressure at elevation_m."""
        f = pd.DataFrame([[temp_C, rh_pct, p_hPa, wind_ms, wind_from_deg]], columns=COLUMNS,
                         index=pd.DatetimeIndex([pd.Timestamp(0, tz="UTC")]))
        return cls(f, float(elevation_m), "manual")

    @classmethod
    def open_meteo(cls, lat: float, lon: float, t_start: pd.Timestamp, t_end: pd.Timestamp,
                   source: str = "auto", client=None) -> "Weather":
        """Fetch hourly weather for [t_start, t_end] (UTC) with openmeteo-requests.
        source: 'forecast' (historical forecast API, high-resolution models, 2022 onwards), 'era5'
        (reanalysis) or 'auto' (forecast, falling back to ERA5)."""
        import openmeteo_requests
        client = client or openmeteo_requests.Client()
        t_start, t_end = pd.Timestamp(t_start).tz_convert("UTC"), pd.Timestamp(t_end).tz_convert("UTC")
        order = {"auto": ["forecast", "era5"], "forecast": ["forecast"], "era5": ["era5"]}[source]
        if source == "auto" and t_start < pd.Timestamp("2022-01-01", tz="UTC"):
            order = ["era5"]
        errors = []
        for src in order:
            try:
                r = client.weather_api(OPEN_METEO_URLS[src], params=dict(
                    latitude=round(float(lat), 2), longitude=round(float(lon), 2),
                    start_date=str(t_start.date()), end_date=str(t_end.date()),
                    hourly=HOURLY, wind_speed_unit="ms", timezone="GMT"))[0]
                h = r.Hourly()
                times = pd.date_range(pd.to_datetime(h.Time(), unit="s", utc=True),
                                      pd.to_datetime(h.TimeEnd(), unit="s", utc=True),
                                      freq=pd.Timedelta(seconds=h.Interval()), inclusive="left")
                f = pd.DataFrame({c: h.Variables(i).ValuesAsNumpy() for i, c in enumerate(COLUMNS)}, index=times)
                window = f[(f.index >= t_start.floor("h") - pd.Timedelta(hours=1)) &
                           (f.index <= t_end.ceil("h") + pd.Timedelta(hours=1))]
                if window.isna().any().any() or window.empty:
                    errors.append(f"{src}: no data for this time yet")
                    continue
                return cls(f, float(r.Elevation()), f"Open-Meteo {src}", float(r.Latitude()), float(r.Longitude()))
            except Exception as e:                       # network or API error → try the next source
                errors.append(f"{src}: {e}")
        raise RuntimeError("Open-Meteo: " + "; ".join(errors))

    def at(self, times: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
        """Weather interpolated to the given UTC times; wind is interpolated as a vector."""
        f = self.frame
        times = pd.DatetimeIndex(times)
        if len(f) == 1:
            return pd.DataFrame(np.repeat(f.to_numpy(), len(times), axis=0), columns=COLUMNS, index=times)
        x = (times - pd.Timestamp(0, tz="UTC")).total_seconds().to_numpy()
        xp = (f.index - pd.Timestamp(0, tz="UTC")).total_seconds().to_numpy()
        out = {c: np.interp(x, xp, f[c].to_numpy()) for c in ("temp_C", "rh_pct", "p_surface_hPa")}
        rad = np.radians(f["wind_from_deg"].to_numpy())
        u = np.interp(x, xp, f["wind_ms"].to_numpy() * np.sin(rad))       # components of the "from" vector
        v = np.interp(x, xp, f["wind_ms"].to_numpy() * np.cos(rad))
        out["wind_ms"] = np.hypot(u, v)
        out["wind_from_deg"] = np.degrees(np.arctan2(u, v)) % 360
        return pd.DataFrame(out, index=times)[COLUMNS]


# ====================================================================== Chung analysis
@dataclass(frozen=True)
class AeroParams:
    mass_kg: float = 85.0             # rider + bike (+ kit)
    cda: float = 0.30                 # m²
    crr: float = 0.004
    eta: float = 0.977                # drivetrain efficiency
    inertia_kg: float = 1.0           # wheels' rotational inertia as extra mass, I/r²
    wind_factor: float = 0.6          # wind at rider height / wind at 10 m
    front_share: float = 0.7          # "fudge factor" in the app: P_brake = Q_brake ÷ this (≈ front disc's share)

    @property
    def m_eff(self) -> float:
        return self.mass_kg + self.inertia_kg


@dataclass
class ChungResult:
    """frame (1 s grid): t_s, speed_ms, power_W, alt_m (measured), heading_deg, headwind_ms, v_air_ms,
    rho, temp_C, p_hPa, P_aero, P_roll, P_brake, ve_m, ve_nobrake_m, err_m, err_nobrake_m."""
    frame: pd.DataFrame
    params: AeroParams
    weather_source: str

    def _rms(self, col) -> float:
        e = self.frame[col].to_numpy()
        return float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else np.nan

    @property
    def rms_m(self) -> float:
        return self._rms("err_m")

    @property
    def rms_nobrake_m(self) -> float:
        return self._rms("err_nobrake_m")

    @property
    def drift_m(self) -> float:
        """VE − measured elevation at the end of the region."""
        return float(self.frame["err_m"].dropna().iloc[-1]) if self.frame["err_m"].notna().any() else np.nan

    def budget(self) -> pd.DataFrame:
        """Energy in and out over the region, kJ. 'Unexplained' = what VE turns into elevation error."""
        f, p = self.frame, self.params
        dt = 1.0
        v = f["speed_ms"].to_numpy()
        rows = {
            "Rider (η·P)": p.eta * f["power_W"].sum() * dt,
            "Aerodynamic drag": -f["P_aero"].sum() * dt,
            "Rolling resistance": -f["P_roll"].sum() * dt,
            "Braking (all brakes)": -f["P_brake"].sum() * dt,
            "Kinetic energy gain": -0.5 * p.m_eff * (v[-1] ** 2 - v[0] ** 2),
        }
        if f["alt_m"].notna().sum() > 1:
            a = f["alt_m"].dropna()
            rows["Potential energy gain"] = -p.mass_kg * G0 * (a.iloc[-1] - a.iloc[0])
            rows["Unexplained (→ VE error)"] = sum(rows.values())
        return pd.DataFrame({"kJ": pd.Series(rows) / 1000})


class ChungAnalysis:
    """Virtual elevation from power, speed, GPS heading, wind, air density and braking power."""

    def __init__(self, params: AeroParams | None = None):
        self.params = params or AeroParams()

    @staticmethod
    def heading_deg(lat, lon, smooth_s: int = 5, min_step_m: float = 0.5) -> np.ndarray:
        """Direction of travel (degrees clockwise from north) from 1 s GPS positions."""
        lat = pd.Series(lat).interpolate(limit_direction="both").to_numpy()
        lon = pd.Series(lon).interpolate(limit_direction="both").to_numpy()
        lat0 = np.radians(np.nanmean(lat))
        x = EARTH_R * np.cos(lat0) * np.radians(lon - lon[0])
        y = EARTH_R * np.radians(lat - lat[0])
        x = pd.Series(x).rolling(smooth_s, center=True, min_periods=1).mean().to_numpy()
        y = pd.Series(y).rolling(smooth_s, center=True, min_periods=1).mean().to_numpy()
        dx, dy = np.gradient(x), np.gradient(y)
        hdg = pd.Series(np.degrees(np.arctan2(dx, dy)) % 360)
        hdg[np.hypot(dx, dy) < min_step_m] = np.nan                 # barely moving: keep last heading
        return hdg.ffill().bfill().fillna(0.0).to_numpy()

    def run(self, t0: pd.Timestamp, t_s, speed_ms, power_W, altitude_m, lat, lon, weather: Weather,
            brake_t_s=None, brake_front_W=None, ambient_C=None) -> ChungResult:
        """t0: UTC time of t_s = 0. Inputs on the ride's time base (any spacing); resampled to 1 s.
        brake_t_s / brake_front_W: Q_brake into the front disc (brakeheat result), or None.
        ambient_C: optional measured air temperature (array) used for ρ instead of the weather's."""
        p = self.params
        t_s = np.asarray(t_s, float)
        grid = np.arange(t_s[0], t_s[-1] + 0.5, 1.0)

        def on_grid(a, fill=None):
            s = pd.Series(np.asarray(a, float))
            if fill is not None:
                s = s.fillna(fill)
            ok = s.notna().to_numpy()
            return np.interp(grid, t_s[ok], s.to_numpy()[ok]) if ok.sum() > 1 else np.full(len(grid), np.nan)

        v = np.clip(on_grid(speed_ms, 0.0), 0, None)
        P = np.clip(on_grid(power_W, 0.0), 0, None)
        alt = on_grid(altitude_m)
        hdg = self.heading_deg(on_grid(lat), on_grid(lon)) if np.isfinite(np.asarray(lat, float)).sum() > 1 \
            else np.zeros(len(grid))
        # recording gaps (auto-pause): stationary, no power
        gaps = np.diff(t_s) > 5
        for a, b in zip(t_s[:-1][gaps], t_s[1:][gaps]):
            m = (grid > a + 1) & (grid < b - 1)
            v[m], P[m] = 0.0, 0.0

        times = t0 + pd.to_timedelta(grid, unit="s")
        w = weather.at(times)
        T = on_grid(ambient_C) if ambient_C is not None else w["temp_C"].to_numpy()
        T = np.where(np.isfinite(T), T, w["temp_C"].to_numpy())
        alt_for_p = np.where(np.isfinite(alt), alt, weather.grid_elevation_m)
        p_Pa = pressure_at(w["p_surface_hPa"].to_numpy() * 100, weather.grid_elevation_m, alt_for_p, T)
        rho = air_density(T, w["rh_pct"].to_numpy(), p_Pa)

        # headwind: wind blowing FROM wind_from_deg; positive when it blows against the direction of travel
        rel = np.radians(w["wind_from_deg"].to_numpy() - hdg)
        headwind = p.wind_factor * w["wind_ms"].to_numpy() * np.cos(rel)

        if brake_front_W is not None:
            qb = np.interp(grid, np.asarray(brake_t_s, float), np.nan_to_num(np.asarray(brake_front_W, float)),
                           left=0.0, right=0.0)
            P_brake = qb / max(p.front_share, 1e-6)
        else:
            P_brake = np.zeros(len(grid))

        # step k → k+1 (1 s): mid-step speed for the resistive terms, exact kinetic-energy change
        vm = np.empty_like(v); vm[:-1] = 0.5 * (v[:-1] + v[1:]); vm[-1] = v[-1]
        hw = np.empty_like(headwind); hw[:-1] = 0.5 * (headwind[:-1] + headwind[1:]); hw[-1] = headwind[-1]
        va = vm + hw
        P_aero = 0.5 * rho * p.cda * va * np.abs(va) * vm
        P_roll = p.crr * p.mass_kg * G0 * vm
        dKE = np.zeros(len(grid)); dKE[:-1] = 0.5 * p.m_eff * (v[1:] ** 2 - v[:-1] ** 2)
        net = p.eta * P - P_aero - P_roll                        # W, per 1 s step
        mg = p.mass_kg * G0
        h0 = alt[np.flatnonzero(np.isfinite(alt))[0]] if np.isfinite(alt).any() else 0.0
        dh = (net - P_brake - dKE) / mg
        dh_nb = (net - dKE) / mg
        ve = h0 + np.concatenate([[0.0], np.cumsum(dh[:-1])])
        ve_nb = h0 + np.concatenate([[0.0], np.cumsum(dh_nb[:-1])])

        frame = pd.DataFrame({
            "t_s": grid, "speed_ms": v, "power_W": P, "alt_m": alt, "heading_deg": hdg,
            "wind_ms": w["wind_ms"].to_numpy(), "wind_from_deg": w["wind_from_deg"].to_numpy(),
            "headwind_ms": headwind, "v_air_ms": v + headwind, "rho": rho, "temp_C": T, "p_hPa": p_Pa / 100,
            "P_aero": P_aero, "P_roll": P_roll, "P_brake": P_brake,
            "ve_m": ve, "ve_nobrake_m": ve_nb, "err_m": ve - alt, "err_nobrake_m": ve_nb - alt,
        })
        return ChungResult(frame, p, weather.source)

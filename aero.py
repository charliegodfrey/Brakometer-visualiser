"""aero – aerodynamic drag by Chung's virtual-elevation method, with braking losses included.

Power balance each second (rider power measured at the cranks, η = drivetrain efficiency):

    η·P = m_eff·v·dv/dt + m·g·dh/dt + ½·ρ·CdA·v_air·|v_air|·v + Crr·m·g·v + P_brake

Solving for dh/dt and integrating gives the **virtual elevation** VE(t) – the road profile implied by
the power, speed and the chosen CdA and Crr. With the right CdA and Crr, VE follows the real elevation
(and returns to the start height on a loop). Too low a CdA makes VE climb away over the ride; too high
makes it sink. Either choose CdA and Crr and judge the result, or let `ChungAnalysis.fit` find the
values (any of CdA, Crr, η, wheel inertia, wind factor, braking factor) that minimise the RMS of
VE − measured elevation, with the rest held fixed (bounded non-linear least squares).

Braking: P_brake is the heat put into the front disc by the inverse heat model (brakeheat.py) divided
by the front disc's share of all braking. Without it, every brake application looks like a sudden
loss of elevation.

Wind and air density come from Open-Meteo (historical forecast, or ERA5 reanalysis) at the ride's
location: 10 m wind × a wind factor (lower at rider height) is projected onto the GPS heading; ρ is
calculated from temperature, humidity and pressure, with the pressure corrected from the weather grid's
elevation to the ride's altitude.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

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
    """Moist-air density, kg/m³, from relative humidity."""
    pv = np.clip(np.asarray(rh_pct, float), 0, 100) / 100 * saturation_vapour_pressure(T_C)
    return air_density_pv(T_C, pv, p_Pa)


def air_density_pv(T_C, pv_Pa, p_Pa):
    """Moist-air density, kg/m³, from the water-vapour partial pressure."""
    T_K = np.asarray(T_C, float) + 273.15
    pv = np.asarray(pv_Pa, float)
    return (np.asarray(p_Pa, float) - pv) / (R_DRY * T_K) + pv / (R_VAP * T_K)


def pressure_at(p_Pa, from_elev_m, to_elev_m, T_C):
    """Hypsometric correction of pressure between two elevations; T_C = mean temperature of the layer."""
    T_K = np.asarray(T_C, float) + 273.15
    return np.asarray(p_Pa, float) * np.exp(-G0 * (np.asarray(to_elev_m, float) - from_elev_m) / (R_DRY * T_K))


LAPSE_K_PER_M = 0.0065            # standard-atmosphere temperature lapse rate


def air_at(w: pd.DataFrame, ref_elev_m: float, elev_m, T_measured_C=None, lapse: bool = True) -> pd.DataFrame:
    """Air state at the rider, point by point.
    w: weather (temp_C, rh_pct, p_surface_hPa) valid at ref_elev_m (Open-Meteo: its grid/downscaling
    elevation); elev_m: the rider's elevation at each point (NaN → ref_elev_m).
    * temperature: the measured one where given, else the weather's moved to the rider's elevation with
      the standard lapse rate (lapse=False: used as it is, e.g. manual weather);
    * pressure: hypsometric from ref_elev_m to the rider, with the layer's mean (weather) temperature;
    * humidity: the water-vapour amount is carried, not the relative humidity – the vapour pressure
      scales with total pressure (constant mixing ratio) and is capped at saturation.
    → DataFrame: elev_m, temp_C, p_Pa, pv_Pa, rh_pct, rho."""
    z = np.asarray(elev_m, float)
    z = np.where(np.isfinite(z), z, ref_elev_m)
    T_ref = w["temp_C"].to_numpy(float)
    T_w = T_ref - LAPSE_K_PER_M * (z - ref_elev_m) if lapse else T_ref
    T = T_w if T_measured_C is None else np.asarray(T_measured_C, float)
    T = np.where(np.isfinite(T), T, T_w)
    p_ref = w["p_surface_hPa"].to_numpy(float) * 100
    p = pressure_at(p_ref, ref_elev_m, z, 0.5 * (T_ref + T_w))
    pv = np.clip(w["rh_pct"].to_numpy(float), 0, 100) / 100 * saturation_vapour_pressure(T_ref) * p / p_ref
    pv = np.minimum(pv, saturation_vapour_pressure(T))
    return pd.DataFrame({"elev_m": z, "temp_C": T, "p_Pa": p, "pv_Pa": pv,
                         "rh_pct": 100 * pv / saturation_vapour_pressure(T), "rho": air_density_pv(T, pv, p)})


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
    lapse: bool = True           # temperature refers to grid_elevation_m (False: used as given, e.g. manual)

    @classmethod
    def manual(cls, wind_ms: float, wind_from_deg: float, temp_C: float, rh_pct: float,
               p_hPa: float, elevation_m: float) -> "Weather":
        """Constant weather; p_hPa is the pressure at elevation_m."""
        f = pd.DataFrame([[temp_C, rh_pct, p_hPa, wind_ms, wind_from_deg]], columns=COLUMNS,
                         index=pd.DatetimeIndex([pd.Timestamp(0, tz="UTC")]))
        return cls(f, float(elevation_m), "manual", lapse=False)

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

    def prepare(self, t0: pd.Timestamp, t_s, speed_ms, power_W, altitude_m, lat, lon, weather: Weather,
                brake_t_s=None, brake_front_W=None, ambient_C=None) -> ChungInputs:
        """Everything that doesn't depend on AeroParams, on a 1 s grid (so a fit doesn't redo it).
        t0: UTC time of t_s = 0. Inputs on the ride's time base (any spacing).
        brake_t_s / brake_front_W: Q_brake into the front disc (brakeheat result), or None.
        ambient_C: optional measured air temperature (array) used for ρ instead of the weather's."""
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
        # air density at every point, at the rider's recorded elevation (see air_at)
        air = air_at(w, weather.grid_elevation_m, alt, on_grid(ambient_C) if ambient_C is not None else None,
                     lapse=getattr(weather, "lapse", True))
        T, p_Pa, rho = air["temp_C"].to_numpy(), air["p_Pa"].to_numpy(), air["rho"].to_numpy()

        # headwind per unit wind factor: wind blows FROM wind_from_deg; positive against the direction of travel
        rel = np.radians(w["wind_from_deg"].to_numpy() - hdg)
        hw10 = w["wind_ms"].to_numpy() * np.cos(rel)

        qb = None
        if brake_front_W is not None:
            qb = np.interp(grid, np.asarray(brake_t_s, float), np.nan_to_num(np.asarray(brake_front_W, float)),
                           left=0.0, right=0.0)
        return ChungInputs(grid, v, P, alt, hdg, w["wind_ms"].to_numpy(), w["wind_from_deg"].to_numpy(), hw10,
                           rho, T, p_Pa, qb, weather.source)

    @staticmethod
    def evaluate(inp: ChungInputs, p: AeroParams) -> ChungResult:
        """Virtual elevation for one set of parameters."""
        v, alt = inp.v, inp.alt
        headwind = p.wind_factor * inp.hw10
        P_brake = inp.q_front / max(p.front_share, 1e-6) if inp.q_front is not None else np.zeros(len(v))

        # step k → k+1 (1 s): mid-step speed for the resistive terms, exact kinetic-energy change
        vm = np.empty_like(v); vm[:-1] = 0.5 * (v[:-1] + v[1:]); vm[-1] = v[-1]
        hw = np.empty_like(headwind); hw[:-1] = 0.5 * (headwind[:-1] + headwind[1:]); hw[-1] = headwind[-1]
        va = vm + hw
        P_aero = 0.5 * inp.rho * p.cda * va * np.abs(va) * vm
        P_roll = p.crr * p.mass_kg * G0 * vm
        dKE = np.zeros(len(v)); dKE[:-1] = 0.5 * p.m_eff * (v[1:] ** 2 - v[:-1] ** 2)
        net = p.eta * inp.P - P_aero - P_roll                    # W, per 1 s step
        mg = p.mass_kg * G0
        h0 = alt[np.flatnonzero(np.isfinite(alt))[0]] if np.isfinite(alt).any() else 0.0
        dh = (net - P_brake - dKE) / mg
        dh_nb = (net - dKE) / mg
        ve = h0 + np.concatenate([[0.0], np.cumsum(dh[:-1])])
        ve_nb = h0 + np.concatenate([[0.0], np.cumsum(dh_nb[:-1])])

        frame = pd.DataFrame({
            "t_s": inp.grid, "speed_ms": v, "power_W": inp.P, "alt_m": alt, "heading_deg": inp.hdg,
            "wind_ms": inp.wind_ms, "wind_from_deg": inp.wind_from_deg,
            "headwind_ms": headwind, "v_air_ms": v + headwind, "rho": inp.rho, "temp_C": inp.temp_C,
            "p_hPa": inp.p_Pa / 100, "P_aero": P_aero, "P_roll": P_roll, "P_brake": P_brake,
            "ve_m": ve, "ve_nobrake_m": ve_nb, "err_m": ve - alt, "err_nobrake_m": ve_nb - alt,
        })
        return ChungResult(frame, p, inp.source)

    def run(self, *args, **kwargs) -> ChungResult:
        """prepare(...) then evaluate with self.params; same arguments as prepare."""
        return self.evaluate(self.prepare(*args, **kwargs), self.params)

    def fit(self, inp: ChungInputs, free, bounds: dict | None = None) -> ChungFit:
        """Least-squares fit of the parameters named in `free` (keys of FIT_PARAMS); the others stay at
        self.params. Minimises Σ(VE − measured elevation)² over the samples with an elevation, with VE
        starting at the measured elevation (bounded trust-region reflective, scipy least_squares).
        The braking factor is fitted as its reciprocal (braking gain), which enters VE linearly."""
        from scipy.optimize import least_squares

        p0 = self.params
        free = [k for k in FIT_PARAMS if k in set(free)]
        if inp.q_front is None or not inp.q_front.any():
            free = [k for k in free if k != "front_share"]          # nothing to scale
        if not inp.P.any():
            free = [k for k in free if k != "eta"]                  # no power meter
        ok = np.isfinite(inp.alt)
        before = self.evaluate(inp, p0)
        if not free:
            raise ValueError("Nothing to fit: untick at least one parameter (with data it can be fitted from).")
        if ok.sum() < len(free) + 10:
            raise ValueError("Not enough elevation samples in the region to fit.")
        bounds = {**FIT_PARAMS, **(bounds or {})}

        def to_x(k, val):
            return 1.0 / val if k == "front_share" else val

        def params_at(x) -> AeroParams:
            vals = {k: float(1.0 / max(xi, 1e-12) if k == "front_share" else xi) for k, xi in zip(free, x)}
            return replace(p0, **vals)

        lo = np.array([to_x(k, bounds[k][1]) if k == "front_share" else bounds[k][0] for k in free])
        hi = np.array([to_x(k, bounds[k][0]) if k == "front_share" else bounds[k][1] for k in free])
        x0 = np.clip([to_x(k, getattr(p0, k)) for k in free], lo, hi)
        scale = np.array([FIT_SCALE[k] for k in free])

        def resid(x):
            return self.evaluate(inp, params_at(x)).frame["err_m"].to_numpy()[ok]

        sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=scale, method="trf", diff_step=1e-6)
        p_fit = params_at(sol.x)
        after = self.evaluate(inp, p_fit)

        # standard errors from the Jacobian (white-noise assumption – optimistic, VE errors are correlated)
        n, k = int(ok.sum()), len(free)
        s2 = float(sol.fun @ sol.fun) / max(n - k, 1)
        try:
            cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
            se_x = np.sqrt(np.clip(np.diag(cov), 0, None))
            sd = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
            corr = pd.DataFrame(np.where(sd > 0, cov / np.where(sd > 0, sd, 1), np.nan), index=free, columns=free)
        except np.linalg.LinAlgError:
            se_x, corr = np.full(k, np.inf), None
        se = {}
        for kname, xi, sxi in zip(free, sol.x, se_x):
            se[kname] = float(sxi / xi ** 2) if kname == "front_share" else float(sxi)   # d(1/g) = dg/g²
        near = lambda a, b: abs(a - b) <= 1e-6 * max(abs(b), 1e-3)
        at_bound = [kname for kname, xi, l, h in zip(free, sol.x, lo, hi) if near(xi, l) or near(xi, h)]
        return ChungFit(p_fit, tuple(free), se, corr, before, after, n, bool(sol.success), str(sol.message),
                        at_bound)


# fit bounds (natural units; the app's input ranges) and typical scales
FIT_PARAMS = {"cda": (0.05, 1.5), "crr": (0.0005, 0.03), "eta": (0.85, 1.0), "inertia_kg": (0.0, 5.0),
              "wind_factor": (0.0, 1.5), "front_share": (1e-6, 1e6)}
FIT_SCALE = {"cda": 0.05, "crr": 0.002, "eta": 0.02, "inertia_kg": 0.5, "wind_factor": 0.2, "front_share": 0.5}


@dataclass
class ChungInputs:
    """Ride data and weather on the 1 s grid – everything the virtual elevation needs except AeroParams."""
    grid: np.ndarray
    v: np.ndarray
    P: np.ndarray
    alt: np.ndarray
    hdg: np.ndarray
    wind_ms: np.ndarray
    wind_from_deg: np.ndarray
    hw10: np.ndarray            # headwind from the 10 m wind (before the wind factor), m/s
    rho: np.ndarray
    temp_C: np.ndarray
    p_Pa: np.ndarray
    q_front: np.ndarray | None  # Q_brake into the front disc, W
    source: str


@dataclass
class ChungFit:
    params: AeroParams          # fitted (free) + fixed values
    free: tuple
    se: dict                    # standard error of each free parameter (optimistic: assumes white residuals)
    corr: pd.DataFrame | None   # correlation of the free parameters
    before: ChungResult
    after: ChungResult
    n: int
    success: bool
    message: str
    at_bound: list

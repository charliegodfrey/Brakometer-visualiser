"""aero – aerodynamic drag by Chung's virtual-elevation method, with braking losses included.

Power balance each second (rider power measured at the cranks, η = drivetrain efficiency):

    η·P = m_eff·v·dv/dt + m·g·dh/dt + ½·ρ·CdA·v_air·|v_air|·v + Crr·m·g·v + P_brake

Solving for dh/dt and integrating gives the **virtual elevation** VE(t) – the road profile implied by
the power, speed and the chosen CdA and Crr. With the right CdA and Crr, VE follows the real elevation
(and returns to the start height on a loop). Too low a CdA makes VE climb away over the ride; too high
makes it sink. Either choose CdA and Crr and judge the result, or let `ChungAnalysis.fit` find the
values (any of CdA, Crr, η, wheel inertia, wind factor, braking factor) that best reproduce the measured
elevation changes over stretches of about a minute, with the rest held fixed (bounded non-linear least
squares). `AltimeterLag` finds how far a barometric altimeter trails the road.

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
    power_scale: float = 1.0          # power-meter calibration: true crank power = this × meter reading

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
            "Rider (η·k·P)": p.eta * p.power_scale * f["power_W"].sum() * dt,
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
        net = p.eta * p.power_scale * inp.P - P_aero - P_roll                    # W, per 1 s step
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

    @staticmethod
    def segments(inp: ChungInputs, length_s: int, skip_braking: bool = False) -> tuple[np.ndarray, int]:
        """Start indices of stretches of length_s (each starting a quarter length after the last), and how
        many of them overlap at any time. skip_braking leaves out stretches with braking heat in them."""
        T = int(length_s)
        step = max(1, T // 4)
        st = np.arange(0, len(inp.grid) - T, step)
        if skip_braking and inp.q_front is not None and len(st):
            Q = np.concatenate([[0.0], np.cumsum(inp.q_front)])
            pad = 3
            a, b = np.maximum(st - pad, 0), np.minimum(st + T + pad, len(inp.grid))
            st = st[Q[b] - Q[a] < 200.0]                                    # J into the front disc
        return st, int(np.ceil(T / step))

    def fit(self, inp: ChungInputs, free, bounds: dict | None = None, method: str = "segments",
            segment_s: int = 60, skip_braking: bool = False, prior: dict | None = None) -> ChungFit:
        """Least-squares fit of the parameters named in `free` (keys of FIT_PARAMS); the others stay at
        self.params. Bounded trust-region reflective (scipy least_squares).

        method "segments" (default): minimises the error in the elevation *change* over stretches of
        segment_s. Errors in power, wind or braking accumulate in VE, so fitting VE itself ("elevation")
        mostly fits its slow drift, which CdA and Crr can mimic equally well; changes over a minute have
        nearly independent errors, so the fast/slow contrast within the ride counts, and the standard
        errors are realistic.
        bounds: {name: (low, high)}, narrower than FIT_PARAMS. prior ("segments" only): {name: (expected, σ)},
        a Gaussian expectation weighed against the data's own scatter.
        The braking factor is fitted as its reciprocal (braking gain), which enters VE linearly."""
        from scipy.optimize import least_squares

        if method not in ("segments", "elevation"):
            raise ValueError(f"Unknown fit method {method!r}.")
        p0 = self.params
        seg = method == "segments"
        skip_braking = skip_braking and seg
        free = [k for k in FIT_PARAMS if k in set(free)]
        if inp.q_front is None or not inp.q_front.any() or skip_braking:
            free = [k for k in free if k != "front_share"]          # nothing to scale
        if not inp.P.any():
            free = [k for k in free if k != "eta"]                  # no power meter
        ok = np.isfinite(inp.alt)
        before = self.evaluate(inp, p0)
        if not free:
            raise ValueError("Nothing to fit: untick at least one parameter (with data it can be fitted from).")
        if ok.sum() < len(free) + 10:
            raise ValueError("Not enough elevation samples in the region to fit.")
        lim = dict(FIT_PARAMS)
        for k, (a, b) in (bounds or {}).items():
            lim[k] = (max(a, FIT_PARAMS[k][0]), min(b, FIT_PARAMS[k][1]))
            if k in free and not lim[k][0] < lim[k][1]:
                raise ValueError(f"The limits for {k} leave no room to fit it.")

        def to_x(k, val):
            return 1.0 / val if k == "front_share" else val

        def params_at(x) -> AeroParams:
            vals = {k: float(1.0 / max(xi, 1e-12) if k == "front_share" else xi) for k, xi in zip(free, x)}
            return replace(p0, **vals)

        lo = np.array([to_x(k, lim[k][1]) if k == "front_share" else lim[k][0] for k in free])
        hi = np.array([to_x(k, lim[k][0]) if k == "front_share" else lim[k][1] for k in free])
        x0 = np.clip([to_x(k, getattr(p0, k)) for k in free], lo, hi)
        scale = np.array([FIT_SCALE[k] for k in free])

        overlap = 1
        if seg:
            T = int(segment_s)
            st, overlap = self.segments(inp, T, skip_braking)
            st = st[ok[st] & ok[st + T]]
            if len(st) / overlap < len(free) + 3:
                raise ValueError("Too few stretches to fit"
                                 + (" without braking" if skip_braking else "")
                                 + " – select a longer region, shorten the stretches or fix more parameters.")

        def resid(x):
            e = self.evaluate(inp, params_at(x)).frame["err_m"]
            if not seg:
                return e.to_numpy()[ok]
            e = e.rolling(5, center=True, min_periods=1).mean().to_numpy()   # altimeter steps
            return (e[st + T] - e[st]) / np.sqrt(overlap)

        def solve(fun, start):
            return least_squares(fun, start, bounds=(lo, hi), x_scale=scale, method="trf", diff_step=1e-6)

        n, k = int(ok.sum()), len(free)
        dof = max((len(st) / overlap if seg else n) - k, 1)
        sol = solve(resid, x0)
        s2 = float(sol.fun @ sol.fun) / dof                    # scatter of one independent stretch (or sample)
        prior = {a: b for a, b in (prior or {}).items() if a in free} if seg else {}
        if prior:
            sd = np.sqrt(max(s2, 1e-12))                       # from the fit without expectations

            def penalised(x):
                p = params_at(x)
                return np.concatenate([resid(x), [sd * (getattr(p, a) - c) / w for a, (c, w) in prior.items()]])
            sol = solve(penalised, sol.x)
        p_fit = params_at(sol.x)
        after = self.evaluate(inp, p_fit)

        # standard errors from the Jacobian ("elevation": white-noise assumption, far too optimistic)
        try:
            cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
            se_x = np.sqrt(np.clip(np.diag(cov), 0, None))
            sd_xy = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
            corr = pd.DataFrame(np.where(sd_xy > 0, cov / np.where(sd_xy > 0, sd_xy, 1), np.nan),
                                index=free, columns=free)
        except np.linalg.LinAlgError:
            se_x, corr = np.full(k, np.inf), None
        se = {}
        for kname, xi, sxi in zip(free, sol.x, se_x):
            se[kname] = float(sxi / xi ** 2) if kname == "front_share" else float(sxi)   # d(1/g) = dg/g²
        near = lambda x, b, s: abs(x - b) <= max(1e-6 * abs(b), 1e-3 * s)
        at_bound = [kname for kname, xi, l, h, sc in zip(free, sol.x, lo, hi, scale)
                    if near(xi, l, sc) or near(xi, h, sc)]
        seg_rms = None
        if seg:
            r0, r1 = resid(x0 if not k else np.array([to_x(a, getattr(p0, a)) for a in free])), resid(sol.x)
            seg_rms = tuple(float(np.sqrt(np.mean(r ** 2) * overlap)) for r in (r0, r1))
        return ChungFit(p_fit, tuple(free), se, corr, before, after, n, bool(sol.success), str(sol.message),
                        at_bound, method, seg_rms, len(st) / overlap if seg else None)

    def tradeoff(self, inp: ChungInputs, free, crr_values, **fit_args) -> pd.DataFrame:
        """CdA (and the other free parameters) refitted with Crr held at each of crr_values: the line along
        which CdA and Crr trade off, and how much worse the fit gets along it. drag_W = aerodynamic + rolling
        power in still air at the region's median moving speed – what the data really pins down."""
        others = [k for k in free if k != "crr"]
        v = float(np.median(inp.v[inp.v > 1.0])) if (inp.v > 1.0).any() else 0.0
        rho = float(np.nanmean(inp.rho))
        rows = []
        for c in crr_values:
            f = ChungAnalysis(replace(self.params, crr=float(c))).fit(inp, others, **fit_args)
            p = f.params
            rows.append({"crr": float(c), "cda": p.cda, "rms_m": f.seg_rms[1] if f.seg_rms else f.after.rms_m,
                         "drag_W": 0.5 * rho * p.cda * v ** 3 + p.crr * p.mass_kg * G0 * v, "speed_kmh": v * 3.6})
        return pd.DataFrame(rows)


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
    method: str = "elevation"
    seg_rms: tuple | None = None      # RMS error of the elevation change per stretch, before → after ("segments")
    n_seg: float | None = None        # number of independent stretches


# ====================================================================== altimeter lag
class AltimeterLag:
    """How many seconds a barometric altimeter trails the road (the Edge smooths its reading). A few seconds
    put hills in the wrong place, which upsets VE most at turnarounds and climbs – the slow riding that
    tells Crr from CdA.

    1. Out-and-back roads: the same spot passed in opposite directions must have the same elevation. No
       power, CdA or wind involved.
    2. Otherwise: the lag with which the energy balance over short stretches fits best (CdA, Crr and the
       braking factor left free)."""
    LAGS = np.arange(0.0, 20.5, 0.5)

    @staticmethod
    def shift(t_s, altitude_m, lag_s: float) -> np.ndarray:
        """The elevation at each time, read lag_s later (held at the end)."""
        t, a = np.asarray(t_s, float), np.asarray(altitude_m, float)
        ok = np.isfinite(a)
        if not lag_s or ok.sum() < 2:
            return a
        out = np.interp(t + lag_s, t[ok], a[ok])
        out[~ok] = np.nan
        return out

    @classmethod
    def _best(cls, score: np.ndarray, min_gain: float) -> float | None:
        """Lag at the minimum (parabola through its neighbours); None if at the far end or hardly a dip."""
        i = int(np.argmin(score))
        if i == len(score) - 1 or score[i] > (1 - min_gain) * score[-1]:
            return None
        if i == 0:
            return 0.0
        a, b, c = score[i - 1: i + 2]
        d = a - 2 * b + c
        return float(cls.LAGS[i] + (0.5 * (a - c) / d if d > 0 else 0.0) * (cls.LAGS[1] - cls.LAGS[0]))

    @classmethod
    def from_passes(cls, inp: ChungInputs, lat, lon, radius_m: float = 10.0) -> float | None:
        """Method 1; lat/lon on inp.grid."""
        from scipy.spatial import cKDTree
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        use = np.flatnonzero((inp.v > 3.0) & np.isfinite(inp.alt) & np.isfinite(lat) & np.isfinite(lon))
        if len(use) < 100:
            return None
        x = EARTH_R * np.cos(np.radians(lat[use].mean())) * np.radians(lon[use] - lon[use[0]])
        y = EARTH_R * np.radians(lat[use] - lat[use[0]])
        pairs = cKDTree(np.column_stack([x, y])).query_pairs(radius_m, output_type="ndarray")
        i, j = use[pairs[:, 0]], use[pairs[:, 1]]
        opposite = (np.cos(np.radians(inp.hdg[i] - inp.hdg[j])) < -0.8) & (np.abs(i - j) > 30)
        i, j = i[opposite], j[opposite]
        if len(np.unique(i)) < 100:
            return None
        score = []
        for L in cls.LAGS:
            a = cls.shift(inp.grid, inp.alt, L)
            score.append(np.sqrt(np.mean((a[i] - a[j]) ** 2)))
        return cls._best(np.array(score), 0.3)

    @classmethod
    def from_energy(cls, inp: ChungInputs, params: AeroParams, segment_s: int = 20) -> float | None:
        """Method 2."""
        score = []
        for L in cls.LAGS[::2]:
            alt = cls.shift(inp.grid, inp.alt, L)
            f = ChungAnalysis(params).fit(replace(inp, alt=alt), ("cda", "crr", "front_share"), segment_s=segment_s)
            score.append(f.seg_rms[1])
        fine = np.interp(cls.LAGS, cls.LAGS[::2], score)
        lag = cls._best(fine, 0.1)
        return None if lag is None else round(lag)

    @classmethod
    def estimate(cls, inp: ChungInputs, lat, lon, params: AeroParams) -> tuple[float, str] | None:
        """(lag in s, how it was found) or None."""
        lag = cls.from_passes(inp, lat, lon)
        if lag is not None:
            return round(lag, 1), "from passing the same places in both directions"
        lag = cls.from_energy(inp, params)
        return None if lag is None else (float(lag), "from the energy balance on hills")


# ====================================================================== power-meter calibration on climbs
@dataclass(frozen=True)
class ClimbCriteria:
    """What counts as a climb fit for calibrating the power meter. On a steep, slow climb most of the work
    goes into height, which the altimeter measures directly, so the factor hardly depends on CdA/Crr."""
    min_length_m: float = 300.0
    min_grade: float = 0.095          # average gradient (0.095 = 9.5 %)
    max_speed_kmh: float = 30.0       # average speed
    max_wind_ms: float = 10.0         # mean 10 m wind speed (weather data, before the wind factor)
    min_speed_ms: float = 1.0         # slower than this anywhere = a stop on the climb → rejected
    min_power_W: float = 20.0         # mean meter power; below this there's no usable power data
    hysteresis_m: float = 2.0         # an ascent ends at a top that's followed by a drop of more than this
    trim_m: float = 25.0              # flat run-in / plateau trimmed where the gradient over ±this is too low
    smooth_s: int = 15                # altitude smoothing for finding the climbs


@dataclass
class PowerCalibration:
    """climbs: one row per candidate climb – start_s, end_s, length_m, grade_pct, speed_kmh, wind_ms,
    meter_W (mean raw power-meter reading), model_W (crank power the model needs), factor = model ÷ meter,
    gravity_pct (share of the needed work that went into height), ok, reason."""
    climbs: pd.DataFrame
    criteria: ClimbCriteria

    @property
    def used(self) -> pd.DataFrame:
        return self.climbs[self.climbs["ok"]] if len(self.climbs) else self.climbs

    @property
    def n(self) -> int:
        return len(self.used)

    @property
    def factor(self) -> float:
        """Mean factor over the usable climbs (NaN without any)."""
        return float(self.used["factor"].mean()) if self.n else np.nan

    @property
    def se(self) -> float:
        """Standard error of the mean factor, std(ddof=1)/√n (NaN with fewer than 2 climbs)."""
        return float(self.used["factor"].std(ddof=1) / np.sqrt(self.n)) if self.n > 1 else np.nan


class PowerMeterCalibrator:
    """Compares the power meter with the power the Chung model needs on steep climbs.

    Over a climb from sample i to j (1 s grid) the crank power the model needs is
        P_model = [Σ(P_aero + P_roll + P_brake) + ½·m_eff·(v_j² − v_i²) + m·g·(h_j − h_i)] / (η·(j − i)),
    with the measured elevation for h and the user's CdA, Crr etc. The factor is P_model ÷ mean raw meter
    power (independent of AeroParams.power_scale); multiply the meter's readings by it. Climbs: ascents of
    the smoothed elevation (valley → top, ended by a drop > hysteresis), flat ends trimmed off (local
    gradient over ±trim_m below min_grade), cut to its longest stretch averaging min_grade if it still
    falls short, then checked against the length, speed, wind and power limits."""

    def __init__(self, criteria: ClimbCriteria | None = None):
        self.criteria = criteria or ClimbCriteria()

    def ascents(self, h: np.ndarray) -> list[tuple[int, int]]:
        """(valley, top) index pairs of the ascents in h (NaN-free stretches only)."""
        hyst, out = self.criteria.hysteresis_m, []
        ok = np.isfinite(h)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            lo = hi = a
            rising = None
            for k in range(a + 1, b):
                if rising is not True:                       # looking for the valley
                    if h[k] < h[lo]:
                        lo = k
                    elif h[k] - h[lo] > hyst:
                        rising, hi = True, k
                else:                                        # climbing: looking for the top
                    if h[k] > h[hi]:
                        hi = k
                    elif h[hi] - h[k] > hyst:
                        out.append((lo, hi))
                        rising, lo = False, k
            if rising:
                out.append((lo, hi))
        return out

    @staticmethod
    def steepest_long_part(dist: np.ndarray, h: np.ndarray, grade: float) -> tuple[int, int] | None:
        """Longest (by distance) i < j with (h_j − h_i) ≥ grade·(d_j − d_i): the longest stretch with an
        average gradient of at least `grade` (maximum-width ramp on f = h − grade·d, O(n))."""
        f = h - grade * dist
        stack = []
        for i in range(len(f)):
            if not stack or f[i] < f[stack[-1]]:
                stack.append(i)
        best = None
        for j in range(len(f) - 1, -1, -1):
            while stack and f[j] >= f[stack[-1]]:
                i = stack.pop()
                if j > i and (best is None or dist[j] - dist[i] > dist[best[1]] - dist[best[0]]):
                    best = (i, j)
        return best

    def run(self, inp: ChungInputs, params: AeroParams) -> PowerCalibration:
        c = self.criteria
        f = ChungAnalysis.evaluate(inp, params).frame
        v, P, alt = inp.v, inp.P, inp.alt
        hs = pd.Series(alt).rolling(c.smooth_s, center=True, min_periods=max(1, c.smooth_s // 2)).mean().to_numpy().copy()
        hs[~np.isfinite(alt)] = np.nan
        vm = np.empty_like(v); vm[:-1] = 0.5 * (v[:-1] + v[1:]); vm[-1] = v[-1]
        dist = np.concatenate([[0.0], np.cumsum(vm[:-1])])
        P_res = (f["P_aero"] + f["P_roll"] + f["P_brake"]).to_numpy()
        mg = params.mass_kg * G0

        def h_at(k):                                          # measured elevation, averaged over ±3 s
            return float(np.nanmean(alt[max(0, k - 3): k + 4]))

        # local gradient over ±trim_m of distance (for trimming flat ends off an ascent)
        ok = np.isfinite(hs)
        du, iu = np.unique(dist[ok], return_index=True)
        hu = hs[ok][iu]
        g_loc = np.full(len(hs), np.nan)
        if len(du) > 1:
            g_loc[ok] = ((np.interp(dist[ok] + c.trim_m, du, hu) - np.interp(dist[ok] - c.trim_m, du, hu))
                         / (2 * c.trim_m))
        rows = []
        for a, b in self.ascents(hs):
            steep = np.flatnonzero(g_loc[a:b + 1] >= c.min_grade)
            if len(steep) < 2:
                continue
            a, b = a + steep[0], a + steep[-1]
            part = self.steepest_long_part(dist[a:b + 1], hs[a:b + 1], c.min_grade)
            if part is None:
                continue
            i, j = a + part[0], a + part[1]
            length = dist[j] - dist[i]
            if length < c.min_length_m:
                continue
            T = j - i
            rise = h_at(j) - h_at(i)
            e_grav = mg * rise
            e_need = P_res[i:j].sum() + 0.5 * params.m_eff * (v[j] ** 2 - v[i] ** 2) + e_grav
            meter = float(P[i:j].mean())
            model = e_need / (params.eta * T)
            speed = length / T * 3.6
            wind = float(np.nanmean(inp.wind_ms[i:j + 1]))
            reason = ("too fast" if speed > c.max_speed_kmh else
                      "too windy" if wind > c.max_wind_ms else
                      "has a stop" if v[i:j + 1].min() < c.min_speed_ms else
                      "no power" if meter < c.min_power_W else "")
            rows.append({"start_s": float(inp.grid[i]), "end_s": float(inp.grid[j]), "length_m": length,
                         "rise_m": rise, "grade_pct": 100 * rise / length, "speed_kmh": speed, "wind_ms": wind,
                         "meter_W": meter, "model_W": model,
                         "factor": model / meter if meter > 0 else np.nan,
                         "gravity_pct": 100 * e_grav / e_need if e_need > 0 else np.nan,
                         "ok": reason == "", "reason": reason})
        cols = ["start_s", "end_s", "length_m", "rise_m", "grade_pct", "speed_kmh", "wind_ms", "meter_W",
                "model_W", "factor", "gravity_pct", "ok", "reason"]
        return PowerCalibration(pd.DataFrame(rows, columns=cols), c)

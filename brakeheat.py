"""brakeheat – heat put into a disc-brake rotor, recovered from a lagging spoke temperature.

The temperature sensor sits on a rotor arm (spoke), not on the braking track, so a braking event
shows up at the sensor only after heat has diffused along the spoke (~30 s). This module models the
rotor with the heat equation and inverts it:

Forward model (linear in temperature, θ = T − T_ambient)
---------------------------------------------------------
* **Braking ring** (lumped, the pads put the heat here):
      C_r dθ_r/dt = Q_brake(t) − h(v)·A_r·θ_r − (heat conducted into the spokes)
* **Spokes**: n identical arms, 1-D heat equation with convective losses along their length
  (a cooling fin), discretised with N finite volumes:
      ρ c ∂θ/∂t = k ∂²θ/∂x² − h(v)·(P/A_c)·θ ,        θ(0, t) coupled to the ring,
  held at ambient at the hub end, θ(L, t) = 0 – the aluminium hub acts as a large heat sink.
* **Sensor**: reads the spoke at distance x_s from the track, through its own first-order lag τ_s
  (thermal mass of the PT100 and glue).
* **Cooling**: h(v) = h_still + (h_30 − h_still)·(v / 30 km/h)^n — forced convection grows with speed,
  and natural convection + radiation remain when stationary.

The system  dθ/dt = M(v) θ + b Q  is discretised exactly over each 1 s step (matrix exponential,
zero-order hold), so θ_{k+1} = Φ(v_k) θ_k + Γ(v_k) Q_k and the sensor reading is y_k = c·θ_k.

Inverse problem
---------------
The measured sensor rise depends linearly on the unknown Q_brake history:  y = y_free + G q.
Inverting G is ill-posed (diffusion smears fast changes), so q is found by regularised,
non-negative least squares
      min_q ‖W(G q + y_free − y_meas)‖² + λ‖D q‖²      subject to  q ≥ 0
over a moving horizon (e.g. 600 s windows, keeping the first 400 s of each), carrying the model
state from one window to the next. D is a first-difference operator (smoothness) and λ is given
relative to the size of G so the same value works for any rotor.

Quick start:
    from brakeheat import DiscModel, BrakeHeatEstimator
    est = BrakeHeatEstimator(DiscModel())
    res = est.estimate(t_s, speed_ms, disc_C, ambient_C)      # arrays on the ride's time base
    res.frame[["q_W", "energy_kJ"]]; res.events(mass_kg=85)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import nnls

KMH = 1 / 3.6
G0 = 9.80665


# ====================================================================== materials & cooling
@dataclass(frozen=True)
class Material:
    name: str
    k: float        # conductivity, W/(m K)
    rho: float      # density, kg/m³
    c: float        # specific heat, J/(kg K)

    @property
    def alpha(self) -> float:
        """Thermal diffusivity (m²/s)."""
        return self.k / (self.rho * self.c)


MATERIALS = {
    "stainless": Material("Stainless steel (410)", 25.0, 7740.0, 460.0),
    "aluminium": Material("Aluminium 6061", 167.0, 2700.0, 896.0),
}


@dataclass(frozen=True)
class Cooling:
    """Convective (+ linearised radiative) heat-transfer coefficient as a function of road speed.
    h(v) = h_still + (h_30 − h_still)·(v / 30 km/h)^exponent  [W/(m² K)]."""
    h_still: float = 40.0       # stationary: natural convection + radiation
    h_30: float = 124.0         # at 30 km/h
    exponent: float = 0.7       # 0.5 laminar … 0.8 turbulent

    def h(self, v_ms) -> np.ndarray:
        v = np.clip(np.asarray(v_ms, dtype=float), 0.0, None)
        return self.h_still + (self.h_30 - self.h_still) * (v / (30 * KMH)) ** self.exponent


# ====================================================================== rotor model
@dataclass(frozen=True)
class DiscModel:
    """Braking ring + n spokes (1-D heat equation) + sensor lag. Defaults: a 160 mm one-piece
    stainless rotor with six arms; the sensor position is set so a short stop shows up ~30 s later."""
    material: Material = MATERIALS["stainless"]
    cooling: Cooling = Cooling()
    ring_mass_g: float = 75.0          # braking track (heated part)
    ring_area_cm2: float = 110.0       # its exposed area, both faces, holes removed
    n_spokes: int = 6
    spoke_length_mm: float = 40.0      # track → hub (held at ambient there)
    spoke_width_mm: float = 7.0
    thickness_mm: float = 1.8
    sensor_mm: float = 12.0            # sensor distance from the track along the spoke
    sensor_tau_s: float = 1.0          # sensor's own time constant (0 = ideal)
    n_nodes: int = 16                  # finite volumes along the spoke

    # ---------------------------------------------------------------- continuous-time pieces
    @cached_property
    def _parts(self):
        m, N = self.material, int(self.n_nodes)
        L = self.spoke_length_mm / 1000
        Ac = self.spoke_width_mm * self.thickness_mm * 1e-6
        P = 2 * (self.spoke_width_mm + self.thickness_mm) / 1000
        dx = L / N
        n = N + 1                                       # ring + spoke nodes
        C = np.empty(n)
        C[0] = self.ring_mass_g / 1000 * m.c
        C[1:] = self.n_spokes * m.rho * m.c * Ac * dx
        H = np.empty(n)                                 # convective area per node (m²)
        H[0] = self.ring_area_cm2 * 1e-4
        H[1:] = self.n_spokes * P * dx
        K = np.zeros((n, n))                            # conduction (graph Laplacian), W/K
        g = [self.n_spokes * m.k * Ac / (dx / 2)] + [self.n_spokes * m.k * Ac / dx] * (N - 1)
        for i, gi in enumerate(g):
            K[i, i] += gi; K[i + 1, i + 1] += gi
            K[i, i + 1] -= gi; K[i + 1, i] -= gi
        # hub end: fixed at ambient (θ = 0), half a cell from the last node centre
        K[N, N] += self.n_spokes * m.k * Ac / (dx / 2)
        # spoke temperature at the sensor: linear interpolation between node centres, with the ring
        # at x = 0 and the hub boundary (θ = 0) at x = L
        xs = np.clip(self.sensor_mm / 1000, 0, L)
        xc = np.concatenate([[0.0], (np.arange(N) + 0.5) * dx, [L]])
        w = np.zeros(n + 1)
        j = int(np.clip(np.searchsorted(xc, xs, side="right") - 1, 0, n - 1))
        f = (xs - xc[j]) / (xc[j + 1] - xc[j])
        w[j], w[j + 1] = 1 - f, f
        return C, H, K, w[:n]                           # the boundary weight multiplies θ = 0

    @property
    def n_states(self) -> int:
        return self.n_nodes + 1 + (1 if self.sensor_tau_s > 0 else 0)

    @property
    def output(self) -> np.ndarray:
        """c: sensor reading = c·θ."""
        _, _, _, w = self._parts
        if self.sensor_tau_s > 0:
            c = np.zeros(self.n_states); c[-1] = 1.0
            return c
        return w

    def system(self, v_ms: float) -> tuple[np.ndarray, np.ndarray]:
        """dθ/dt = M θ + b Q at road speed v."""
        C, H, K, w = self._parts
        h = float(self.cooling.h(v_ms))
        n = len(C)
        M = np.zeros((self.n_states, self.n_states))
        M[:n, :n] = -(K + np.diag(h * H)) / C[:, None]
        b = np.zeros(self.n_states)
        b[0] = 1 / C[0]
        if self.sensor_tau_s > 0:
            M[-1, :n] = w / self.sensor_tau_s
            M[-1, -1] = -1 / self.sensor_tau_s
        return M, b

    def discretise(self, v_ms: float, dt: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Exact zero-order-hold step: θ_{k+1} = Φ θ_k + Γ Q_k."""
        M, b = self.system(v_ms)
        n = len(b)
        A = np.zeros((n + 1, n + 1))
        A[:n, :n], A[:n, n] = M, b
        E = expm(A * dt)
        return E[:n, :n], E[:n, n]

    @property
    def ring_heat_capacity(self) -> float:
        return self._parts[0][0]

    # ---------------------------------------------------------------- forward simulation
    def simulate(self, speed_ms, q_W, dt: float = 1.0, theta0=None) -> np.ndarray:
        """States (len+1, n_states) for constant-dt inputs; θ relative to ambient."""
        table = StepTable(self, dt)
        idx = table.index(speed_ms)
        x = np.zeros(self.n_states) if theta0 is None else np.asarray(theta0, float)
        out = np.empty((len(idx) + 1, self.n_states))
        out[0] = x
        for k, (i, q) in enumerate(zip(idx, q_W)):
            x = table.Phi[i] @ x + table.Gam[i] * q
            out[k + 1] = x
        return out

    def pulse_response(self, speed_kmh: float = 20.0, energy_J: float = 5000.0, pulse_s: float = 3.0,
                       duration_s: float = 240.0, dt: float = 0.5) -> pd.DataFrame:
        """Ring and sensor rise after a short braking pulse at constant speed."""
        n = int(round(duration_s / dt))
        q = np.zeros(n)
        q[: max(1, int(round(pulse_s / dt)))] = energy_J / pulse_s
        X = self.simulate(np.full(n, speed_kmh * KMH), q, dt)
        _, _, _, w = self._parts
        return pd.DataFrame({"t_s": np.arange(n + 1) * dt, "ring_K": X[:, 0],
                             "spoke_K": X[:, : self.n_nodes + 1] @ w, "sensor_K": X @ self.output})

    def lag_s(self, speed_kmh: float = 20.0) -> float:
        """Time from the start of a short pulse to the sensor's peak."""
        r = self.pulse_response(speed_kmh, pulse_s=1.0, duration_s=400.0, dt=0.25)
        return float(r["t_s"].iloc[int(r["sensor_K"].values.argmax())])

    def with_lag(self, target_s: float, speed_kmh: float = 20.0) -> "DiscModel":
        """Copy with the sensor moved along the spoke so lag_s(speed) ≈ target_s (bisection)."""
        lo, hi = 0.5, self.spoke_length_mm
        if replace(self, sensor_mm=hi).lag_s(speed_kmh) < target_s:
            return replace(self, sensor_mm=hi)
        if replace(self, sensor_mm=lo).lag_s(speed_kmh) > target_s:
            return replace(self, sensor_mm=lo)
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            if replace(self, sensor_mm=mid).lag_s(speed_kmh) < target_s:
                lo = mid
            else:
                hi = mid
        return replace(self, sensor_mm=round(0.5 * (lo + hi), 2))


class StepTable:
    """Φ(v), Γ(v) on a speed grid (0.1 m/s), computed on first use, so a long ride needs only a few
    hundred matrix exponentials."""
    DV = 0.1

    def __init__(self, model: DiscModel, dt: float = 1.0):
        self.model, self.dt = model, dt
        self.Phi: dict[int, np.ndarray] = {}
        self.Gam: dict[int, np.ndarray] = {}

    def index(self, speed_ms) -> np.ndarray:
        v = np.nan_to_num(np.clip(np.asarray(speed_ms, float), 0, None))
        idx = np.rint(v / self.DV).astype(int)
        for i in np.unique(idx):
            if i not in self.Phi:
                self.Phi[i], self.Gam[i] = self.model.discretise(i * self.DV, self.dt)
        return idx


# ====================================================================== inversion
@dataclass(frozen=True)
class InverseSettings:
    smoothing: float = 0.1         # λ relative to ‖G‖² (larger → smoother, slower Q)
    window_s: int = 600            # moving-horizon window …
    keep_s: int = 400              # … of which the first keep_s seconds are kept
    ambient_smooth_s: int = 61     # rolling median on the ambient sensor
    max_gap_s: float = 15.0        # temperature gaps longer than this are not interpolated
    # Physical constraint: no braking heat while stationary (a held brake at a standstill does no
    # work). Without it, a model that cools too slowly "explains" stops with phantom heating.
    constrain: bool = True
    v_stop_ms: float = 0.3         # slower than this (≈1 km/h, GPS noise) counts as stationary
    pad_s: int = 1                 # keep heat allowed this long into / out of each stop


@dataclass(frozen=True)
class AmbientFromDisc:
    """Ambient temperature read off the disc sensor itself whenever it has settled: wherever the sensor
    falls at no more than `max_fall_C_per_min` (and isn't rising), it is taken to be at air temperature.
    One measurement per `block_s` of settled time (the mean sensor temperature over that block); a smooth
    monotone curve (PCHIP) through the measurements gives the ambient at every time, held flat before the
    first and after the last. The slope is a Savitzky–Golay derivative over `window_s` on a 1 s grid."""
    max_fall_C_per_min: float = 0.5
    window_s: int = 61
    block_s: float = 60.0
    min_run_s: float = 20.0           # settled stretches shorter than this are ignored
    rise_tol_C_per_min: float = 0.05  # sensor noise: a hair of rise still counts as settled

    def measurements(self, t_s, disc_C) -> pd.DataFrame:
        """→ DataFrame t_s, amb_C (one row per ambient measurement)."""
        from scipy.signal import savgol_filter
        t_s, y = np.asarray(t_s, float), np.asarray(disc_C, float)
        ok = np.isfinite(t_s) & np.isfinite(y)
        if ok.sum() < self.window_s:
            return pd.DataFrame(columns=["t_s", "amb_C"])
        t, y = t_s[ok], y[ok]
        grid = np.arange(np.ceil(t[0]), t[-1] + 1e-9, 1.0)
        j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        have = (t[j] - t[j - 1] <= 5.0) | np.isin(grid, t)                    # no data across longer gaps
        yg = np.interp(grid, t, y)
        w = self.window_s + (self.window_s + 1) % 2                          # odd
        slope = savgol_filter(yg, w, 2, deriv=1) * 60                        # °C/min
        settled = have & (slope >= -self.max_fall_C_per_min) & (slope <= self.rise_tol_C_per_min)
        settled[: w // 2] = settled[-(w // 2):] = False                      # edges: slope unreliable
        rows = []
        edges = np.flatnonzero(np.diff(np.concatenate([[0], settled.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):                            # settled run grid[a:b]
            if b - a < self.min_run_s:
                continue
            n = max(1, int(round((b - a) / self.block_s)))
            for blk in np.array_split(np.arange(a, b), n):
                rows.append((float(grid[blk].mean()), float(yg[blk].mean())))
        return pd.DataFrame(rows, columns=["t_s", "amb_C"])

    @staticmethod
    def curve(points: pd.DataFrame, t_s) -> np.ndarray:
        """Ambient at times t_s from the measurements (PCHIP through them, flat outside)."""
        t_s = np.asarray(t_s, float)
        if len(points) == 0:
            return np.full(len(t_s), np.nan)
        if len(points) == 1:
            return np.full(len(t_s), float(points["amb_C"].iloc[0]))
        from scipy.interpolate import PchipInterpolator
        p = points.sort_values("t_s")
        tp, yp = p["t_s"].to_numpy(), p["amb_C"].to_numpy()
        return PchipInterpolator(tp, yp, extrapolate=False)(np.clip(t_s, tp[0], tp[-1]))


@dataclass
class BrakeHeatResult:
    """Everything on a uniform 1 s grid. frame columns:
    t_s (s since the first input time), speed_ms, h_W_m2K, amb_C, sensor_C (measured), fit_C
    (model sensor with the recovered Q), ring_C (model braking-track temperature), q_W, energy_kJ."""
    frame: pd.DataFrame
    model: DiscModel
    settings: InverseSettings
    rms_K: float
    lag_s: float

    @property
    def total_kJ(self) -> float:
        return float(self.frame["energy_kJ"].iloc[-1])

    def energy_between(self, t0_s: float, t1_s: float) -> float:
        """Energy into the disc (kJ) between two times (s)."""
        e = np.interp([t0_s, t1_s], self.frame["t_s"], self.frame["energy_kJ"])
        return float(e[1] - e[0])

    def events(self, threshold_W: float = 30.0, merge_gap_s: float = 8.0, min_energy_kJ: float = 0.2,
               mass_kg: float | None = None, t_range_s=None) -> pd.DataFrame:
        """Braking events: runs where Q > threshold (gaps ≤ merge_gap_s merged).
        With mass_kg, adds the kinetic (and, if altitude was given, potential) energy lost over each
        event; disc_share = disc energy / that. Aero, rolling resistance and the rear brake are not
        separated out, so on a hard stop expect roughly the front brake's share (~0.6–0.8)."""
        f = self.frame
        altitude_m = f["altitude_m"].to_numpy() if "altitude_m" in f else None
        on = (f["q_W"] > threshold_W).to_numpy()
        if t_range_s is not None:
            on = on & f["t_s"].between(*t_range_s).to_numpy()
        idx = np.flatnonzero(on)
        if not len(idx):
            return pd.DataFrame()
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > merge_gap_s) + 1)
        rows = []
        dt = 1.0
        v = f["speed_ms"].to_numpy()
        h = altitude_m if altitude_m is not None else np.zeros(len(f))
        e_mech = 0.5 * v ** 2 + G0 * h                    # mechanical energy per kg
        for r in runs:
            i0, i1 = r[0], r[-1] + 1
            e = f["q_W"].iloc[i0:i1].clip(lower=0).sum() * dt / 1000
            if e < min_energy_kJ:
                continue
            # Q is smeared over a few seconds, so the run may extend past the point where the rider
            # sped up again: compare with the lowest mechanical energy reached during the run.
            j = i0 + int(np.argmin(e_mech[i0:i1 + 1]))
            row = {"start_s": f["t_s"].iloc[i0], "duration_s": (i1 - i0) * dt, "energy_kJ": e,
                   "peak_W": f["q_W"].iloc[i0:i1].max(), "mean_W": e * 1000 / ((i1 - i0) * dt),
                   "v_start_kmh": v[i0] * 3.6, "v_end_kmh": v[j] * 3.6,
                   "ring_peak_C": f["ring_C"].iloc[i0:i1 + 30].max()}
            if mass_kg:
                row["dKE_kJ"] = 0.5 * mass_kg * (v[i0] ** 2 - v[j] ** 2) / 1000
                if altitude_m is not None:
                    row["dPE_kJ"] = mass_kg * G0 * (h[i0] - h[j]) / 1000
                avail = row["dKE_kJ"] + row.get("dPE_kJ", 0.0)
                row["disc_share"] = e / avail if avail > 0.05 else np.nan
            rows.append(row)
        return pd.DataFrame(rows)


class BrakeHeatEstimator:
    """Recovers Q_brake(t) (W into the rotor) from speed, spoke temperature and ambient temperature."""

    def __init__(self, model: DiscModel | None = None, settings: InverseSettings | None = None):
        self.model = model or DiscModel()
        self.settings = settings or InverseSettings()

    # ---------------------------------------------------------------- inputs → 1 s grid
    def _grid(self, t_s, speed_ms, sensor_C, ambient_C):
        s = self.settings
        t_s = np.asarray(t_s, float)
        y = np.asarray(sensor_C, float)
        ok = np.isfinite(y)
        if ok.sum() < 10:
            raise ValueError("Need at least 10 valid disc temperatures.")
        t0, t1 = t_s[ok][0], t_s[ok][-1]
        grid = np.arange(t0, t1 + 0.5, 1.0)
        v = np.interp(grid, t_s, np.nan_to_num(np.asarray(speed_ms, float)))
        # speed in recording gaps (auto-pause) → stationary
        gap = np.diff(t_s) > 5
        for a, b in zip(t_s[:-1][gap], t_s[1:][gap]):
            v[(grid > a + 2) & (grid < b - 2)] = 0.0
        # measured sensor: interpolate short gaps only
        ys = np.interp(grid, t_s[ok], y[ok])
        ys[self._nearest_dist(grid, t_s[ok]) > s.max_gap_s / 2] = np.nan
        # ambient: smoothed, NaNs filled; fall back to the coolest disc readings
        if ambient_C is None or np.isscalar(ambient_C):
            a = pd.Series(np.full(len(t_s), np.nan if ambient_C is None else float(ambient_C)))
        else:
            a = pd.Series(np.asarray(ambient_C, float))
        if a.notna().sum() >= 2:
            a = a.rolling(s.ambient_smooth_s, center=True, min_periods=1).median().interpolate(limit_direction="both")
            amb = np.interp(grid, t_s, a.to_numpy())
        else:
            amb = np.full(len(grid), float(np.nanmin(y)))     # coolest spoke reading
        return grid, v, ys, amb

    @staticmethod
    def _nearest_dist(grid, t):
        j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        return np.minimum(np.abs(grid - t[j - 1]), np.abs(t[j] - grid))

    # ---------------------------------------------------------------- one window
    @staticmethod
    def _response(table: StepTable, idx, x0, c):
        """Free response and the response matrix G (rows: y_1..y_W, cols: q_0..q_{W-1})."""
        W, n = len(idx), len(x0)
        S = np.zeros((n, W))
        G = np.zeros((W, W))
        free = np.empty(W)
        x = x0.copy()
        for i, j in enumerate(idx):
            P = table.Phi[j]
            if i:
                S[:, :i] = P @ S[:, :i]
            S[:, i] = table.Gam[j]
            x = P @ x
            G[i, : i + 1] = c @ S[:, : i + 1]
            free[i] = c @ x
        return free, G

    def _solve_window(self, G, r, w, free):
        """Non-negative, smoothed least squares for one window; q is fixed at 0 where free is False."""
        W = G.shape[1]
        q = np.zeros(W)
        if not free.any() or not w.any():
            return q
        Gw = G[w][:, free]
        nf = int(free.sum())
        scale = max(float(np.sum(Gw ** 2)) / nf, 1e-30)
        lam = self.settings.smoothing * scale
        D = np.diff(np.eye(W), axis=0)[:, free]           # still penalises jumps from a fixed zero
        D = D[np.abs(D).sum(axis=1) > 0]
        A = np.vstack([Gw, np.sqrt(lam) * D, np.sqrt(1e-3 * lam) * np.eye(nf)])
        b = np.concatenate([r[w], np.zeros(len(D) + nf)])
        q[free], _ = nnls(A, b, maxiter=50 * nf)
        return q

    def may_brake(self, v) -> np.ndarray:
        """True on the 1 s grid where braking heat is allowed: whenever the bike is moving."""
        s = self.settings
        ok = np.nan_to_num(np.asarray(v, float)) > s.v_stop_ms
        if s.pad_s > 0:
            ok = pd.Series(ok).rolling(2 * s.pad_s + 1, center=True, min_periods=1).max().to_numpy() > 0
        return ok

    # ---------------------------------------------------------------- whole ride
    def estimate(self, t_s, speed_ms, sensor_C, ambient_C=None, altitude_m=None) -> BrakeHeatResult:
        """t_s: sample times (s), speed_ms (m/s), sensor_C (°C, NaN where missing), ambient_C (°C array,
        scalar or None). altitude_m (optional) is resampled into frame['altitude_m'] for events()."""
        s, m = self.settings, self.model
        grid, v, ymeas, amb = self._grid(t_s, speed_ms, sensor_C, ambient_C)
        y = ymeas - amb                                   # sensor rise above ambient
        n_t = len(grid)
        alt = None
        if altitude_m is not None and np.isfinite(np.asarray(altitude_m, float)).sum() > 1:
            a = pd.Series(np.asarray(altitude_m, float)).interpolate(limit_direction="both").to_numpy()
            alt = np.interp(grid, np.asarray(t_s, float), a)
        allowed = self.may_brake(v) if s.constrain else np.ones(n_t, bool)
        table = StepTable(m, 1.0)
        idx = table.index(v)                              # step k uses the speed at k
        c = m.output

        x = np.full(m.n_states, y[np.flatnonzero(np.isfinite(y))[0]])   # start in equilibrium
        X = np.empty((n_t, m.n_states)); X[0] = x
        q_all = np.zeros(n_t)
        k0 = 0
        W, keep = int(s.window_s), int(min(s.keep_s, s.window_s))
        while k0 < n_t - 1:
            k1 = min(k0 + W, n_t - 1)                     # q_k0..q_{k1-1} → y_{k0+1}..y_k1
            steps = idx[k0:k1]
            free, G = self._response(table, steps, x, c)
            r = y[k0 + 1:k1 + 1] - free
            w = np.isfinite(r)
            q = self._solve_window(G, np.nan_to_num(r), w, allowed[k0:k1])
            n_keep = len(steps) if k1 == n_t - 1 else min(keep, len(steps))
            for i in range(n_keep):
                j = steps[i]
                x = table.Phi[j] @ x + table.Gam[j] * q[i]
                X[k0 + i + 1] = x
            q_all[k0:k0 + n_keep] = q[:n_keep]
            k0 += n_keep

        fit = X @ c
        q_all[-1] = 0.0
        frame = pd.DataFrame({
            "t_s": grid, "speed_ms": v, "h_W_m2K": m.cooling.h(v), "amb_C": amb,
            "sensor_C": ymeas, "fit_C": fit + amb, "ring_C": X[:, 0] + amb, "q_W": q_all,
            "energy_kJ": np.concatenate([[0.0], np.cumsum(q_all[:-1])]) / 1000,
            "may_brake": allowed,
        })
        if alt is not None:
            frame["altitude_m"] = alt
        res = ymeas - frame["fit_C"].to_numpy()
        rms = float(np.sqrt(np.nanmean(res ** 2))) if np.isfinite(res).any() else np.nan
        v_typ = float(np.nanmedian(v)) * 3.6 if np.isfinite(v).any() else 20.0
        return BrakeHeatResult(frame, m, s, rms, m.lag_s(max(v_typ, 1.0)))

    # ---------------------------------------------------------------- self-calibration
    CALIBRATABLE = {"h_still": (2.0, 500.0), "h_30": (10.0, 500.0), "sensor_mm": (1.0, None),
                    "sensor_tau_s": (0.5, 30.0)}

    @staticmethod
    def with_param(model: DiscModel, name: str, value: float) -> DiscModel:
        if name in ("h_still", "h_30", "exponent"):
            return replace(model, cooling=replace(model.cooling, **{name: value}))
        return replace(model, **{name: value})

    @staticmethod
    def get_param(model: DiscModel, name: str) -> float:
        return getattr(model.cooling, name) if name in ("h_still", "h_30", "exponent") else getattr(model, name)

    def calibrate(self, t_s, speed_ms, sensor_C, ambient_C=None, altitude_m=None,
                  params=("h_still", "sensor_mm"), max_evals: int = 120,
                  progress=None) -> tuple[DiscModel, pd.DataFrame]:
        """Fit cooling and sensor parameters so the model, driven by the recovered Q, reproduces the
        measured sensor trace. The constraint forbids heat while stationary, so cooling during stops
        must be explained by h_still and the spoke alone; while moving, a model that cools too slowly
        can hide behind phantom heat, so h_30 is NOT identifiable this way (fitting it runs away to
        large values) and is left out by default. Include stops of a minute or more in the region.
        Use a stretch with several clear stops and cooling periods. Returns (model, history)."""
        from scipy.optimize import minimize
        if not self.settings.constrain:
            raise ValueError("Calibration needs settings.constrain=True.")
        base = self.model
        x0 = np.log([self.get_param(base, p) for p in params])
        lo = np.log([self.CALIBRATABLE[p][0] for p in params])
        hi = np.log([self.CALIBRATABLE[p][1] or base.spoke_length_mm for p in params])
        hist = []

        def build(z):
            mdl = base
            for p, val in zip(params, np.exp(np.clip(z, lo, hi))):
                mdl = self.with_param(mdl, p, float(val))
            return mdl

        def cost(z):
            mdl = build(z)
            r = BrakeHeatEstimator(mdl, self.settings).estimate(t_s, speed_ms, sensor_C, ambient_C, altitude_m)
            pen = float(np.sum(np.clip(z - hi, 0, None) ** 2 + np.clip(lo - z, 0, None) ** 2))
            hist.append({**{p: self.get_param(mdl, p) for p in params}, "rms_K": r.rms_K,
                         "energy_kJ": r.total_kJ})
            if progress:
                progress(len(hist), max_evals, hist[-1])
            return r.rms_K + pen

        opt = minimize(cost, x0, method="Nelder-Mead",
                       options=dict(maxfev=max_evals, xatol=0.01, fatol=1e-4,
                                    initial_simplex=x0 + np.vstack([np.zeros(len(x0)), 0.3 * np.eye(len(x0))])))
        best = build(opt.x)
        if "sensor_mm" in params:
            best = replace(best, sensor_mm=round(best.sensor_mm, 2))
        return best, pd.DataFrame(hist)

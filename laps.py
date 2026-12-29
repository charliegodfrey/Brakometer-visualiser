"""laps – laps of a ride (recorded in the FIT file, or found from repeated passes through a start/finish
point) and per-lap rider and braking energy.

Auto-detection: the distance of every GPS fix from the start/finish point. Each pass is a run of fixes
within `radius_m` of the point, counted only after the rider has been more than `min_away_m` away; the
lap boundary is the fix of closest approach in that pass. Consecutive boundaries make a lap, kept if it
lasts at least `min_lap_s`.

Braking score = energy dissipated by the brakes ÷ energy delivered by the rider (at the cranks). The
brakes' energy is the front disc's (inverse heat model) ÷ the front disc's share of all braking.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_R = 6371000.0
MAX_GAP_S = 5.0          # longer recording gaps (auto-pause) count as no pedalling


def rider_energy_kJ(df: pd.DataFrame, t0_min: float, t1_min: float) -> float:
    """∫ power dt between two elapsed times (min), from a ride frame with t_min and power."""
    d = df[(df["t_min"] >= t0_min) & (df["t_min"] <= t1_min)]
    if len(d) < 2 or d["power"].notna().sum() == 0:
        return np.nan
    t = d["t_min"].to_numpy() * 60
    p = d["power"].fillna(0).clip(lower=0).to_numpy()
    dt = np.diff(t)
    seg = 0.5 * (p[:-1] + p[1:]) * dt
    seg[dt > MAX_GAP_S] = 0.0
    return float(seg.sum() / 1000)


@dataclass(frozen=True)
class LapDetector:
    radius_m: float = 25.0
    min_away_m: float = 150.0
    min_lap_s: float = 60.0
    same_direction: bool = True   # count only passes in the same direction (out-and-back laps, approach roads)
    HEADING_S = 5                 # direction of travel from the track ±5 s around the closest approach

    MAX_FILL_S = 15.0        # GPS gaps up to this long are filled at 1 s (smart recording); longer stay gaps

    @classmethod
    def track(cls, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(t_min, lat, lon) on a 1 s grid, so a fast pass isn't missed between sparse fixes; times
        inside longer gaps (auto-pause) are dropped."""
        g = df.dropna(subset=["lat", "lon"])
        if len(g) < 3:
            return np.array([]), np.array([]), np.array([])
        ts = g["t_min"].to_numpy() * 60
        grid = np.arange(np.ceil(ts[0]), ts[-1] + 1e-9, 1.0)
        j = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
        keep = (ts[j] - ts[j - 1] <= cls.MAX_FILL_S) | np.isin(grid, ts)
        grid = grid[keep]
        return grid / 60, np.interp(grid, ts, g["lat"].to_numpy()), np.interp(grid, ts, g["lon"].to_numpy())

    def _passes(self, t, dist, x=None, y=None) -> np.ndarray:
        """Elapsed minutes of closest approach for each pass (each pass once): a pass is a run of points
        within radius_m, counted only after the rider has been more than min_away_m away. With x, y (m) and
        same_direction, only passes in the commoner direction of travel are kept (ties: the first pass's)."""
        state = np.where(dist <= self.radius_m, 1, np.where(dist > self.min_away_m, 2, 0))
        nz = np.flatnonzero(state)
        if not len(nz):
            return np.array([])
        s = state[nz]
        # a pass = consecutive 'within' entries in the non-zero sequence (an excursion beyond min_away ends it)
        brk = np.flatnonzero(np.diff(s) != 0) + 1
        ks = []
        for run in np.split(np.arange(len(s)), brk):
            if s[run[0]] == 1:
                i0, i1 = nz[run[0]], nz[run[-1]]
                ks.append(i0 + int(np.argmin(dist[i0:i1 + 1])))
        ks = np.asarray(ks, int)
        if self.same_direction and x is not None and len(ks) > 1:
            h = self.HEADING_S
            a, b = np.clip(ks - h, 0, len(x) - 1), np.clip(ks + h, 0, len(x) - 1)
            d = np.stack([x[b] - x[a], y[b] - y[a]], axis=1)
            d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
            same = d @ d[0] >= 0                                   # same half-plane as the first pass
            ks = ks[same] if same.sum() >= (~same).sum() else ks[~same]
        return t[ks]

    def boundaries(self, df: pd.DataFrame, ref_lat: float, ref_lon: float) -> np.ndarray:
        """Elapsed minutes at which the rider passes closest to the start/finish point (each pass once);
        passes closer together than min_lap_s are merged into the first."""
        t, lat, lon = self.track(df)
        if not len(t):
            return np.array([])
        x = EARTH_R * np.cos(np.radians(ref_lat)) * np.radians(lon - ref_lon)
        y = EARTH_R * np.radians(lat - ref_lat)
        kept = []
        for b in self._passes(t, np.hypot(x, y), x, y):
            if not kept or (b - kept[-1]) * 60 >= self.min_lap_s:
                kept.append(b)
        return np.asarray(kept)

    def laps(self, df: pd.DataFrame, ref_lat: float, ref_lon: float) -> pd.DataFrame:
        b = self.boundaries(df, ref_lat, ref_lon)
        return pd.DataFrame({"start_min": b[:-1], "end_min": b[1:]})

    def auto_point(self, df: pd.DataFrame, spacing_m: float = 40.0, max_candidates: int = 400) -> tuple[float, float, int] | None:
        """The start/finish point found from the data: of points every ~spacing_m along the route, the one
        passed most often (most laps), ties broken by the most even lap times – i.e. a point on the loop,
        wherever the ride starts. → (lat, lon, n_laps) or None if no point is passed twice."""
        t, lat, lon = self.track(df)
        if len(t) < 10:
            return None
        lat0 = np.radians(np.nanmean(lat))
        x = EARTH_R * np.cos(lat0) * np.radians(lon - lon[0])
        y = EARTH_R * np.radians(lat - lat[0])
        along = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        targets = np.arange(0, along[-1], max(spacing_m, along[-1] / max_candidates))
        cand = np.unique(np.clip(np.searchsorted(along, targets), 0, len(t) - 1))
        best, best_key = None, None
        for i in cand:
            b = []
            for p in self._passes(t, np.hypot(x - x[i], y - y[i]), x, y):
                if not b or (p - b[-1]) * 60 >= self.min_lap_s:
                    b.append(p)
            n = len(b) - 1
            if n < 1:
                continue
            d = np.diff(b)
            key = (n, -float(np.std(d) / np.mean(d)) if n > 1 else 0.0)
            if best_key is None or key > best_key:
                best, best_key = i, key
        return None if best is None else (float(lat[best]), float(lon[best]), int(best_key[0]))


def lap_table(df: pd.DataFrame, laps: pd.DataFrame, brake=None, front_share: float = 0.7) -> pd.DataFrame:
    """One row per lap: time, distance, speed, rider and braking energy, time-averaged powers, score.
    df: ride frame (t_min, dist_km, power); brake: a brakeheat BrakeHeatResult (or None)."""
    rows = []
    dist = np.maximum.accumulate(df["dist_km"].ffill().fillna(0).to_numpy())
    for i, (a, b) in enumerate(zip(laps["start_min"], laps["end_min"]), start=1):
        time_s = (b - a) * 60
        km = float(np.interp(b, df["t_min"], dist) - np.interp(a, df["t_min"], dist))
        rider = rider_energy_kJ(df, a, b)
        disc = brake.energy_between(a * 60, b * 60) if brake is not None else np.nan
        brakes = disc / max(front_share, 1e-6)
        rows.append({
            "lap": i, "start_min": a, "time_s": time_s, "distance_km": km,
            "speed_kmh": km / (time_s / 3600) if time_s > 0 else np.nan,
            "rider_kJ": rider, "pedal_W": rider * 1000 / time_s if time_s > 0 else np.nan,
            "disc_kJ": disc, "brakes_kJ": brakes, "brake_W": brakes * 1000 / time_s if time_s > 0 else np.nan,
            "score": brakes / rider if rider and rider > 0 else np.nan,
        })
    return pd.DataFrame(rows)

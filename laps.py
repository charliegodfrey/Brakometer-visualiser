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

    def boundaries(self, df: pd.DataFrame, ref_lat: float, ref_lon: float) -> np.ndarray:
        """Elapsed minutes at which the rider passes closest to the start/finish point (each pass once)."""
        g = df.dropna(subset=["lat", "lon"])
        if len(g) < 3:
            return np.array([])
        x = EARTH_R * np.cos(np.radians(ref_lat)) * np.radians(g["lon"].to_numpy() - ref_lon)
        y = EARTH_R * np.radians(g["lat"].to_numpy() - ref_lat)
        dist, t = np.hypot(x, y), g["t_min"].to_numpy()
        out, armed, best = [], True, None          # armed: rider has been far enough away for a new pass
        for di, ti in zip(dist, t):
            if di <= self.radius_m:
                if armed:
                    armed, best = False, (di, ti)
                elif best is not None and di < best[0]:
                    best = (di, ti)
            elif di > self.min_away_m:
                if best is not None:
                    out.append(best[1])
                    best = None
                armed = True
        if best is not None:
            out.append(best[1])
        return np.asarray(out)

    def laps(self, df: pd.DataFrame, ref_lat: float, ref_lon: float) -> pd.DataFrame:
        b = self.boundaries(df, ref_lat, ref_lon)
        rows = [(a, c) for a, c in zip(b[:-1], b[1:]) if (c - a) * 60 >= self.min_lap_s]
        return pd.DataFrame(rows, columns=["start_min", "end_min"])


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

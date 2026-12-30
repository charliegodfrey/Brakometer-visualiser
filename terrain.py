"""terrain – elevation along a GPS track from an open digital elevation model (DEM), instead of the
device's (barometric or GPS) altimeter.

Sources (free, no key):
* OpenTopoData public API (https://www.opentopodata.org) – EU-DEM 25 m (Europe) with SRTM 30 m where
  EU-DEM has no data; bilinear interpolation. Limits: 100 points per request, 1 request per second,
  1000 requests per day.
* Open-Meteo elevation API (https://open-meteo.com/en/docs/elevation-api) – Copernicus DEM GLO-90 (90 m),
  worldwide, nearest cell (so a stepped profile on fine sampling). 100 points per request, fast.

The track is sampled every `spacing_m` metres along its length (from the GPS positions, so stops don't
add points), the DEM is queried there, smoothed over `smooth_m` and interpolated back to every record by
distance. Note: this sends the route's GPS points to the chosen service.
DEMs are surface models: bridges, cuttings, tunnels and tree cover can show up as bumps or dips.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

EARTH_R = 6_371_000.0

SOURCES = {
    "eudem25m,srtm30m": "EU-DEM 25 m (SRTM 30 m outside Europe) · OpenTopoData",
    "srtm30m": "SRTM 30 m · OpenTopoData",
    "open-meteo": "Copernicus GLO-90 (90 m) · Open-Meteo",
}


@dataclass
class TerrainElevation:
    source: str = "eudem25m,srtm30m"
    spacing_m: float = 25.0
    smooth_m: float = 50.0            # moving average along the track (0 = none)
    batch: int = 100
    min_interval_s: float = 1.05      # OpenTopoData public API: 1 request per second
    timeout_s: float = 30.0
    session: requests.Session | None = None

    # ------------------------------------------------------------------ geometry
    @staticmethod
    def track_distance(lat, lon) -> np.ndarray:
        """Cumulative distance (m) along the valid GPS points (haversine)."""
        la, lo = np.radians(lat), np.radians(lon)
        a = (np.sin(np.diff(la) / 2) ** 2 + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(np.diff(lo) / 2) ** 2)
        return np.concatenate([[0.0], np.cumsum(2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1))))])

    # ------------------------------------------------------------------ queries
    def _get(self, method: str, url: str, **kw) -> dict:
        s = self.session or requests
        for attempt in range(4):
            r = s.request(method, url, timeout=self.timeout_s, **kw)
            if r.status_code == 429 and attempt < 3:          # rate limited: wait and retry
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code != 200:
                try:
                    msg = r.json().get("error") or r.json().get("reason") or r.text[:200]
                except ValueError:
                    msg = r.text[:200]
                raise RuntimeError(f"{url.split('/')[2]}: HTTP {r.status_code} – {msg}")
            return r.json()
        raise RuntimeError("elevation service: rate limited")

    def query(self, lat, lon, progress=None) -> np.ndarray:
        """DEM elevation (m) at each point; NaN where the model has no data."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        out = np.full(len(lat), np.nan)
        last = 0.0
        n_batches = int(np.ceil(len(lat) / self.batch))
        for b, i in enumerate(range(0, len(lat), self.batch)):
            la, lo = lat[i:i + self.batch], lon[i:i + self.batch]
            if self.source == "open-meteo":
                js = self._get("GET", "https://api.open-meteo.com/v1/elevation",
                               params={"latitude": ",".join(f"{x:.6f}" for x in la),
                                       "longitude": ",".join(f"{x:.6f}" for x in lo)})
                vals = js.get("elevation", [])
            else:
                wait = self.min_interval_s - (time.monotonic() - last)
                if wait > 0:
                    time.sleep(wait)
                js = self._get("POST", f"https://api.opentopodata.org/v1/{self.source}",
                               json={"locations": "|".join(f"{a:.6f},{c:.6f}" for a, c in zip(la, lo))})
                last = time.monotonic()
                if js.get("status") != "OK":
                    raise RuntimeError(f"OpenTopoData: {js.get('error') or js.get('status')}")
                vals = [r.get("elevation") for r in js.get("results", [])]
            if len(vals) != len(la):
                raise RuntimeError("elevation service returned the wrong number of points")
            out[i:i + len(la)] = [np.nan if v is None else float(v) for v in vals]
            if progress:
                progress((b + 1) / n_batches)
        return out

    # ------------------------------------------------------------------ track
    def profile(self, lat, lon, progress=None) -> np.ndarray:
        """Terrain elevation at every record (NaN where there's no GPS fix)."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        ok = np.isfinite(lat) & np.isfinite(lon)
        out = np.full(len(lat), np.nan)
        if ok.sum() < 2:
            return out
        d = self.track_distance(lat[ok], lon[ok])
        n = max(2, int(np.ceil(d[-1] / self.spacing_m)) + 1)
        ds = np.linspace(0.0, d[-1], n)
        du, iu = np.unique(d, return_index=True)                 # stationary points share a distance
        la_s = np.interp(ds, du, lat[ok][iu])
        lo_s = np.interp(ds, du, lon[ok][iu])
        h = pd.Series(self.query(la_s, lo_s, progress)).interpolate(limit_direction="both")
        if self.smooth_m > 0 and len(h) > 2:
            k = max(1, int(round(self.smooth_m / (ds[1] - ds[0]))))
            if k > 1:
                h = h.rolling(k, center=True, min_periods=1).mean()
        if h.isna().all():
            return out
        out[ok] = np.interp(d, ds, h.to_numpy())
        return out

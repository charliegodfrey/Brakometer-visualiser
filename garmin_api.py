"""Minimal client for the Garmin Connect Personal API (read-only).

    api = GarminPersonalAPI(api_key)
    acts = api.list_activities(limit=50)          # DataFrame
    fit_bytes = api.download_fit_bytes(acts.activity_id[0])

Key: Garmin Connect (web) → Settings → Personal API token.
The key is exchanged for a 24 h access token; data calls use that token.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

DEFAULT_BASE_URL = "https://personal.connectapi.garmin.com"   # China accounts: personal.connectapi.garmin.cn
KEY_FILE = Path.home() / ".garmin_personal_api_key"


class GarminAPIError(RuntimeError):
    pass


def find_saved_key() -> str | None:
    """API key from $GARMIN_API_KEY or ~/.garmin_personal_api_key, if present."""
    key = os.environ.get("GARMIN_API_KEY")
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text().strip()
    return key or None


class GarminPersonalAPI:
    TOKEN_PATH = "/personalapitoken-service/personal-api/personal-api-key/token"
    LIST_PATH = "/activitylist-service/activities/search/activities"
    FILE_PATH = "/download-service/files/activity/{id}"

    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL):
        if not api_key:
            raise GarminAPIError("No API key.")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self._token: str | None = None
        self.token_expires_at = 0.0

    # ---------------------------------------------------------------- auth
    @staticmethod
    def _parse_token(text: str) -> tuple[str, float]:
        """The token endpoint returns the bare JWT (tolerate JSON too). Expiry from its 'exp'."""
        text = text.strip()
        if text.startswith("{"):
            body = json.loads(text)
            tok = body.get("access_token") or body.get("accessToken") or body.get("token")
        else:
            tok = text.strip('"')
        if not tok or tok.count(".") != 2:
            raise GarminAPIError(f"Unexpected token response: {text[:80]!r}")
        expires_at = time.time() + 24 * 3600
        try:
            payload = tok.split(".")[1]
            payload += "=" * (-len(payload) % 4)
            exp = json.loads(base64.urlsafe_b64decode(payload)).get("exp")
            if exp:
                expires_at = float(exp)
        except Exception:
            pass
        return tok, expires_at

    def token(self, force_new: bool = False) -> str:
        if self._token and not force_new and self.token_expires_at > time.time() + 300:
            return self._token
        # plain-text JWT response: asking for JSON gives HTTP 406
        r = self.session.post(self.base_url + self.TOKEN_PATH, timeout=30,
                              headers={"Authorization": f"ApiKey {self.api_key}", "Accept": "*/*"})
        if r.status_code in (401, 403):
            raise GarminAPIError(f"API key rejected (HTTP {r.status_code}) – wrong or expired. "
                                 "Create a new one in Garmin Connect → Settings → Personal API token.")
        if r.status_code >= 500:
            raise GarminAPIError(f"Garmin's token service returned HTTP {r.status_code}. "
                                 "This is usually temporary – try again later.")
        r.raise_for_status()
        self._token, self.token_expires_at = self._parse_token(r.text)
        return self._token

    # ---------------------------------------------------------------- requests
    def _get(self, path: str, params: dict | None = None, retries: int = 4) -> requests.Response:
        r = None
        for attempt in range(retries + 1):
            r = self.session.get(self.base_url + path, params=params, timeout=60,
                                 headers={"Authorization": f"Bearer {self.token()}"})
            if r.status_code == 401 and attempt == 0:
                self.token(force_new=True)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(float(r.headers.get("Retry-After", 2 ** attempt * 3)), 30))
                continue
            if r.status_code == 404:
                raise GarminAPIError(f"Not found: {path} (HTTP 404)")
            r.raise_for_status()
            return r
        raise GarminAPIError(f"Request failed after {retries + 1} attempts (HTTP {r.status_code}).")

    # ---------------------------------------------------------------- data
    @staticmethod
    def _activity_rows(data) -> pd.DataFrame:
        if isinstance(data, dict):
            data = data.get("activities") or data.get("activityList") or data.get("items") or []
        rows = []
        for a in data:
            t = a.get("activityType") or {}
            rows.append({
                "activity_id": a.get("activityId"),
                "name": a.get("activityName"),
                "type": t.get("typeKey") if isinstance(t, dict) else t,
                "start_local": a.get("startTimeLocal"),
                "distance_km": round((a.get("distance") or 0) / 1000, 2),
                "duration_min": round((a.get("duration") or 0) / 60, 1),
            })
        df = pd.DataFrame(rows, columns=["activity_id", "name", "type", "start_local",
                                         "distance_km", "duration_min"])
        df["start_local"] = pd.to_datetime(df["start_local"], errors="coerce")
        return df

    def list_activities(self, limit: int = 50, start: int = 0) -> pd.DataFrame:
        """Activities, newest first: activity_id, name, type, start_local, distance_km, duration_min."""
        return self._activity_rows(self._get(self.LIST_PATH, {"start": start, "limit": limit}).json())

    def download_fit_bytes(self, activity_id) -> bytes:
        """Original FIT file of an activity (the API returns it inside a ZIP)."""
        content = self._get(self.FILE_PATH.format(id=activity_id)).content
        if content[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                fits = [n for n in z.namelist() if n.lower().endswith(".fit")]
                if not fits:
                    raise GarminAPIError(f"No .fit in the download, only: {z.namelist()}")
                return z.read(fits[0])
        if content[8:12] == b".FIT":
            return content
        raise GarminAPIError(f"Unexpected download ({len(content)} bytes).")

    def download_fit(self, activity_id, folder: str | Path = "garmin_fit") -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{activity_id}.fit"
        out.write_bytes(self.download_fit_bytes(activity_id))
        return out

"""Settings routes: a key/value table that is the source of truth for things like latency_ms.

Calibration writes latency_ms and audio_output_latency_ms (both whole ms).

GET /api/settings            -> {key: value, ...}
GET /api/settings/{key}      -> {"key": key, "value": value}   (404 if unset)
PUT /api/settings/{key}      body {"value": ...} -> {"key": key, "value": value}
"""

import math
import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path
from pydantic import BaseModel

from . import db

router = APIRouter(prefix="/settings", tags=["settings"])

KEY_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"

# Values outside these ranges mean something went wrong, not that the hardware is slow.
# latency_ms: player + camera delay, measured from when each click is heard.
# audio_output_latency_ms: what the browser reported for the speakers during calibration.
RANGES_MS = {
    "latency_ms": (-500, 1500),
    "audio_output_latency_ms": (0, 2000),
}


class SettingIn(BaseModel):
    value: Any


def _validate(key: str, value: Any) -> Any:
    if key in RANGES_MS:
        lo, hi = RANGES_MS[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise HTTPException(422, f"{key} must be a finite number")
        if not lo <= value <= hi:
            raise HTTPException(422, f"{key} must be between {lo} and {hi}")
        return round(value)
    return value


@router.get("")
def list_settings(conn: sqlite3.Connection = Depends(db.get_db)) -> dict:
    return db.all_settings(conn)


@router.get("/{key}")
def read_setting(key: str = Path(pattern=KEY_PATTERN), conn: sqlite3.Connection = Depends(db.get_db)) -> dict:
    value = db.get_setting(conn, key)
    if value is None:
        raise HTTPException(404, f"setting {key!r} is not set")
    return {"key": key, "value": value}


@router.put("/{key}")
def write_setting(
    body: SettingIn,
    key: str = Path(pattern=KEY_PATTERN),
    conn: sqlite3.Connection = Depends(db.get_db),
) -> dict:
    if body.value is None:
        raise HTTPException(422, "value must not be null")
    value = _validate(key, body.value)
    db.put_setting(conn, key, value)
    return {"key": key, "value": value}

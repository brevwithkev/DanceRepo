"""Play results: the play page POSTs each song's full results JSON here for later analysis.

POST /api/plays   body: a JSON object with "song_id"  ->  {"file": "<song>-<timestamp>.json"}

Stored as data/plays/<song_id>-<YYYYMMDD-HHMMSS>.json (data/ is gitignored); JD_PLAYS_DIR
overrides the folder (tests). The body is stored as sent; scripts/play_table.py prints it.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from .db import REPO_ROOT
from .songs import SONG_ID_PATTERN

router = APIRouter(prefix="/plays", tags=["plays"])

MAX_BYTES = 20 * 1024 * 1024


def plays_dir() -> Path:
    return Path(os.environ.get("JD_PLAYS_DIR") or REPO_ROOT / "data" / "plays")


@router.post("", status_code=201)
async def save_play(request: Request) -> dict:
    raw = await request.body()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"play results larger than {MAX_BYTES} bytes")
    try:
        body = json.loads(raw)
    except ValueError:
        raise HTTPException(422, "body must be JSON") from None
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    song_id = body.get("song_id")
    if not isinstance(song_id, str) or not re.fullmatch(SONG_ID_PATTERN, song_id):
        raise HTTPException(422, "song_id must be a song id (lowercase letters, digits, dashes)")

    folder = plays_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = folder / f"{song_id}-{stamp}.json"
    n = 2
    while path.exists():
        path = folder / f"{song_id}-{stamp}-{n}.json"
        n += 1
    path.write_text(json.dumps(body, indent=1), encoding="utf-8")
    return {"file": path.name}

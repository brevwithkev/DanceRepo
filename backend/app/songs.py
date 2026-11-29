"""Song routes: the map JSON and the normalized video the mapper wrote.

GET /api/songs/{id}/map    -> data/maps/<id>.json (as written by mapper.build)
GET /api/songs/{id}/video  -> data/videos/<id>.mp4, with HTTP Range support (206 partial content)

JD_MAPS_DIR / JD_VIDEOS_DIR override the folders (tests use temp folders). Song ids are the
mapper's --song-id: lowercase letters, digits and dashes, so no path can escape the folders.
"""

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Path as PathParam
from fastapi.responses import FileResponse

from .db import REPO_ROOT

router = APIRouter(prefix="/songs", tags=["songs"])

SONG_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"


def maps_dir() -> Path:
    return Path(os.environ.get("JD_MAPS_DIR") or REPO_ROOT / "data" / "maps")


def videos_dir() -> Path:
    return Path(os.environ.get("JD_VIDEOS_DIR") or REPO_ROOT / "data" / "videos")


def _existing(path: Path, what: str, song_id: str) -> Path:
    if not path.is_file():
        raise HTTPException(404, f"no {what} for song {song_id!r}")
    return path


@router.get("/{song_id}/map")
def song_map(song_id: str = PathParam(pattern=SONG_ID_PATTERN)) -> FileResponse:
    path = _existing(maps_dir() / f"{song_id}.json", "map", song_id)
    return FileResponse(path, media_type="application/json")


@router.get("/{song_id}/video")
def song_video(song_id: str = PathParam(pattern=SONG_ID_PATTERN)) -> FileResponse:
    # FileResponse answers Range requests with 206 + Content-Range, which the browser needs to
    # seek and to start playing before the whole file has downloaded.
    path = _existing(videos_dir() / f"{song_id}.mp4", "video", song_id)
    return FileResponse(path, media_type="video/mp4")

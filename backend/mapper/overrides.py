"""Read/write data/maps/<song_id>.overrides.json (manual per-song settings) and song ids."""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import config


def song_id_from_name(name: str) -> str:
    """'Good Feeling, Flo Rida.mp4' -> 'good-feeling-flo-rida'."""
    stem = Path(name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return slug or "song"


def overrides_path(song_id: str, maps_dir: Path | None = None) -> Path:
    return (maps_dir or config.MAPS_DIR) / f"{song_id}.overrides.json"


def load(song_id: str, maps_dir: Path | None = None) -> dict:
    path = overrides_path(song_id, maps_dir)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def update(song_id: str, values: dict, maps_dir: Path | None = None) -> dict:
    """Merge values into the overrides file (keeping other keys). A value of None removes the key."""
    path = overrides_path(song_id, maps_dir)
    data = load(song_id, maps_dir)
    for k, v in values.items():
        if v is None:
            data.pop(k, None)
        else:
            data[k] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data

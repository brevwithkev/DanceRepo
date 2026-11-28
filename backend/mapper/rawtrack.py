"""Save/load the raw (unmirrored, uncleaned) coach track: data/maps/<song_id>.raw.npz.

Written by `python -m mapper.extract ... --save-raw`; read by `python -m mapper.report`, so
cleaning can be re-run and compared without re-running MediaPipe.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config


def raw_path(song_id: str, maps_dir: Path | None = None) -> Path:
    return (maps_dir or config.MAPS_DIR) / f"{song_id}.raw.npz"


def save_raw(path: Path, times: np.ndarray, world: np.ndarray, vis: np.ndarray, meta: dict,
             img: np.ndarray | None = None) -> Path:
    """img: optional (T, 33, 2) image landmarks, normalized to the FULL video frame (0..1),
    NaN where the coach was not found. Only the debug video uses them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(times=np.asarray(times, float), world=np.asarray(world, float),
                  vis=np.asarray(vis, float), meta=np.array(json.dumps(meta)))
    if img is not None:
        arrays["img"] = np.asarray(img, np.float32)
    np.savez_compressed(path, **arrays)
    return path


def load_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with np.load(Path(path)) as d:
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        return d["times"], d["world"], d["vis"], meta


def load_image(path: Path) -> np.ndarray | None:
    """(T, 33, 2) full-frame normalized image landmarks, or None for tracks saved before Phase 2B."""
    with np.load(Path(path)) as d:
        return d["img"].astype(float) if "img" in d.files else None

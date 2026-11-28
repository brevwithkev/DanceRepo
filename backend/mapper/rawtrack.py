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


def save_raw(path: Path, times: np.ndarray, world: np.ndarray, vis: np.ndarray, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, times=np.asarray(times, float), world=np.asarray(world, float),
                        vis=np.asarray(vis, float), meta=np.array(json.dumps(meta)))
    return path


def load_raw(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with np.load(Path(path)) as d:
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        return d["times"], d["world"], d["vis"], meta

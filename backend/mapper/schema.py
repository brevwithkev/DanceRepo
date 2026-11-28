"""The map format: version, validation and serialization. See PLAN.md "Map file format".

schema_version 1 fields: schema_version, song_id, title, artist (str or null), video_file,
mapper {model, crop, fps_sampled, ...}, duration_s, mirrored (true), landmark_order
("mediapipe_pose_33"), frames [{t, world: 33 x [x,y,z], vis: 33}], beats, bpm,
moves [{id, start, end, source: beats|popups|manual, excluded?: true}].

Changing the format means bumping SCHEMA_VERSION, updating validate_map and running
`python -m mapper.rebuild_all`.
"""

from __future__ import annotations

import json
import math

from . import config
from .landmarks import N

SCHEMA_VERSION = 1
SOURCES = {"beats", "popups", "manual"}
EPS = 1e-6


def dumps_map(m: dict) -> str:
    """Compact JSON, the exact bytes written to data/maps/<song_id>.json."""
    return json.dumps(m, separators=(",", ":"), allow_nan=False)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_map(m: dict) -> list[str]:
    """All problems found (empty list = valid)."""
    errs: list[str] = []
    if not isinstance(m, dict):
        return ["map is not an object"]
    if m.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}, got {m.get('schema_version')!r}")
    for k in ("song_id", "title", "video_file"):
        if not isinstance(m.get(k), str) or not m.get(k):
            errs.append(f"{k} must be a non-empty string")
    if "artist" not in m or not (m["artist"] is None or isinstance(m["artist"], str)):
        errs.append("artist must be a string or null")
    if not isinstance(m.get("mapper"), dict):
        errs.append("mapper must be an object")
    if m.get("mirrored") is not True:
        errs.append("mirrored must be true")
    if m.get("landmark_order") != "mediapipe_pose_33":
        errs.append("landmark_order must be mediapipe_pose_33")
    dur = m.get("duration_s")
    if not _num(dur) or dur <= 0:
        errs.append("duration_s must be a positive number")
        dur = math.inf

    frames = m.get("frames")
    if not isinstance(frames, list) or not frames:
        errs.append("frames must be a non-empty list")
        frames = []
    prev = -math.inf
    for i, f in enumerate(frames):
        if len(errs) > 20:
            errs.append("... (stopping)")
            return errs
        t = f.get("t") if isinstance(f, dict) else None
        if not _num(t):
            errs.append(f"frames[{i}].t is not a number")
            continue
        if t <= prev:
            errs.append(f"frames[{i}].t={t} is not after the previous frame ({prev})")
        if t < 0 or t > dur + EPS:
            errs.append(f"frames[{i}].t={t} is outside 0..duration_s")
        prev = t
        w, v = f.get("world"), f.get("vis")
        if not isinstance(w, list) or len(w) != N or not all(
                isinstance(p, list) and len(p) == 3 and all(_num(c) for c in p) for p in w):
            errs.append(f"frames[{i}].world must be {N} x [x, y, z] numbers")
        if not isinstance(v, list) or len(v) != N or not all(_num(x) and 0 <= x <= 1 for x in v):
            errs.append(f"frames[{i}].vis must be {N} numbers in 0..1")

    beats = m.get("beats")
    if not isinstance(beats, list) or not all(_num(b) for b in beats):
        errs.append("beats must be a list of numbers")
    elif any(b1 <= b0 for b0, b1 in zip(beats, beats[1:])):
        errs.append("beats must be strictly increasing")
    if not _num(m.get("bpm")) or m["bpm"] <= 0:
        errs.append("bpm must be a positive number")

    moves = m.get("moves")
    if not isinstance(moves, list) or not moves:
        errs.append("moves must be a non-empty list")
        return errs
    prev_end, ids = -math.inf, set()
    for i, mv in enumerate(moves):
        if not isinstance(mv, dict) or not _num(mv.get("start")) or not _num(mv.get("end")):
            errs.append(f"moves[{i}] needs numeric start and end")
            continue
        s, e = mv["start"], mv["end"]
        if mv.get("id") != i:
            errs.append(f"moves[{i}].id must be {i}")
        ids.add(mv.get("id"))
        if not s < e:
            errs.append(f"moves[{i}]: start {s} is not before end {e}")
        if s < -EPS or e > dur + EPS:
            errs.append(f"moves[{i}] ({s}-{e}) is outside 0..duration_s")
        if s < prev_end - EPS:
            errs.append(f"moves[{i}] starts at {s}, before the previous move ends ({prev_end})")
        prev_end = max(prev_end, e)
        if mv.get("source") not in SOURCES:
            errs.append(f"moves[{i}].source must be one of {sorted(SOURCES)}")
        if "excluded" in mv and not isinstance(mv["excluded"], bool):
            errs.append(f"moves[{i}].excluded must be a boolean")
    if all(isinstance(mv, dict) and mv.get("excluded") is True for mv in moves):
        errs.append("every move is excluded: nothing to score")
    return errs


def check_map(m: dict) -> str:
    """Validate and serialize. Raises ValueError listing every problem (format or size)."""
    errs = validate_map(m)
    text = dumps_map(m) if not errs else ""
    size = len(text.encode("utf-8"))
    if size > config.MAX_MAP_BYTES:
        errs.append(f"map is {size / 1e6:.2f} MB, over the {config.MAX_MAP_BYTES / 1e6:.0f} MB limit")
    if errs:
        raise ValueError("invalid map:\n  " + "\n  ".join(errs))
    return text

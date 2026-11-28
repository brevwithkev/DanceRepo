"""Build a map: normalize + extract + beats/moves -> data/maps/<song_id>.json.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.build "..\\data\\videos\\raw\\<file>.mp4" --song-id good-feeling
    # normalize:  --start S --end S            (seconds in the raw file)
    # extract:    --crop x,y,w,h|none  --model heavy|full  --fps 15  --coach N
    # moves:      --bpm 107|none  --beats-per-move 2  --popups x,y,w,h|none  --popup-delay 0.3
    # map info:   --title "..." --artist "..."
    # --reuse:    keep the normalized MP4 and the raw pose track if they are still valid
    #             (only re-clean and re-segment: seconds instead of minutes)

Every setting given on the command line is saved in data/maps/<song_id>.overrides.json (with the
raw file name), so a plain re-run and `python -m mapper.rebuild_all` reproduce the same map.
Hand-edited keys in that file:

    "offset_s": 0.05                      shift every beat (and beat move) by this many seconds
    "bpm": 107                            fixed tempo (same as --bpm)
    "moves": [{"at": 41.2, "start": 40.9, "end": 42.0},   edit the move containing 41.2 s
              {"at": 50.0, "delete": true},               delete one
              {"start": 60.0, "end": 61.5}]               add one       (all become "manual")
    "exclude": [[95.0, 101.5]]            moves overlapping these are shown but not scored

The raw pose track (data/maps/<song_id>.raw.npz) is always saved; the debug video needs it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from . import config, overrides, rawtrack
from .extract import as_fraction, build_frames, extract, parse_crop, poses_dict
from .moves import load_audio, make_moves, parse_region, region_signal, shift_beats, song_beats, detect_popups
from .normalize import normalize
from .schema import SCHEMA_VERSION, check_map


def map_path(song_id: str, maps_dir: Path | None = None) -> Path:
    return (maps_dir or config.MAPS_DIR) / f"{song_id}.json"


def default_title(song_id: str) -> str:
    return song_id.replace("-", " ").title()


def assemble_map(song_id: str, poses: dict, bpm: float, beats, moves: list[dict], ov: dict,
                 extra_mapper: dict | None = None) -> dict:
    """The map in the agreed key order (PLAN.md "Map file format")."""
    return {
        "schema_version": SCHEMA_VERSION,
        "song_id": song_id,
        "title": ov.get("title") or default_title(song_id),
        "artist": ov.get("artist"),
        "video_file": poses["video_file"],
        "mapper": {**poses["mapper"], **(extra_mapper or {})},
        "duration_s": poses["duration_s"],
        "mirrored": poses["mirrored"],
        "landmark_order": poses["landmark_order"],
        "frames": poses["frames"],
        "beats": [round(float(b), 3) for b in beats],
        "bpm": round(float(bpm), 2),
        "moves": moves,
    }


def write_map(m: dict, maps_dir: Path | None = None) -> Path:
    text = check_map(m)  # raises listing every problem
    out = map_path(m["song_id"], maps_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    return out


def _video_stamp(video: Path) -> dict:
    st = video.stat()
    return {"video_size": st.st_size, "video_mtime_ns": st.st_mtime_ns}


def _poses(video: Path, song_id: str, crop, model: str, fps: float, coach: int, reuse: bool,
           maps_dir: Path | None) -> dict:
    """Run extract (saving the raw track), or with reuse re-clean a still-valid raw track."""
    raw_out = rawtrack.raw_path(song_id, maps_dir)
    want = {"model": model, "crop": list(crop) if crop else None, "fps_sampled": float(as_fraction(fps)),
            **_video_stamp(video)}
    if reuse and raw_out.exists():
        times, world, vis, meta = rawtrack.load_raw(raw_out)
        stale = [k for k, v in want.items() if meta.get(k) != v]
        if not stale and rawtrack.load_image(raw_out) is not None:
            print(f"reusing raw track {raw_out}")
            frames, stats = build_frames(times, world, vis, meta["fps_sampled"])
            return poses_dict(song_id, video.name, model, crop, meta["fps_sampled"], meta["duration_s"],
                              frames, stats, [tuple(g) for g in meta.get("coach_gaps", [])])
        print(f"raw track is stale ({', '.join(stale) or 'no image landmarks'}): re-extracting")
    return extract(video, song_id, crop, model, as_fraction(fps), coach - 1, raw_out, _video_stamp(video))


def _opt(value: str | None, parse):
    """CLI value -> (given, parsed). 'none' clears the saved setting."""
    if value is None:
        return False, None
    return True, (None if value.lower() == "none" else parse(value))


def build(raw: Path, song_id: str | None = None, *, start=None, end=None, crop: str | None = None,
          model: str | None = None, fps: float | None = None, coach: int | None = None, bpm: str | None = None,
          beats_per_move: int | None = None, popups: str | None = None, popup_delay: float | None = None,
          title: str | None = None, artist: str | None = None, reuse: bool = False,
          videos_dir: Path | None = None, maps_dir: Path | None = None) -> Path:
    raw = Path(raw)
    if not raw.exists():
        raise FileNotFoundError(raw)
    song_id = song_id or overrides.song_id_from_name(raw.name)
    t_start = time.perf_counter()

    # 1. settings: command line (saved) > overrides file > defaults
    updates: dict = {"raw_file": raw.name}
    for key, val, parse in (("crop", crop, lambda s: list(parse_crop(s))),
                            ("bpm", bpm, float),
                            ("popups", popups, lambda s: list(parse_region(s)))):
        given, parsed = _opt(val, parse)
        if given:
            updates[key] = parsed
    for key, val in (("model", model), ("fps", fps), ("coach", coach),
                     ("beats_per_move", beats_per_move), ("popup_delay_s", popup_delay),
                     ("title", title), ("artist", artist)):
        if val is not None:
            updates[key] = val
    ov = overrides.update(song_id, updates, maps_dir)
    crop_t = tuple(ov["crop"]) if ov.get("crop") else None
    model = ov.get("model", "heavy")
    fps = float(ov.get("fps", config.SAMPLE_FPS))
    coach = int(ov.get("coach", 1))
    if model not in ("heavy", "full") or fps <= 0 or coach < 1:
        raise ValueError("model must be heavy|full, fps > 0, coach >= 1")
    bpm_v = ov.get("bpm")
    bpm_v = float(bpm_v) if bpm_v is not None else None
    if bpm_v is not None and bpm_v <= 0:
        raise ValueError("bpm must be > 0")
    bpmove = int(ov.get("beats_per_move", config.BEATS_PER_MOVE))
    delay = float(ov.get("popup_delay_s", config.POPUP_DELAY_S))
    offset = float(ov.get("offset_s", 0.0))
    region = tuple(ov["popups"]) if ov.get("popups") else None

    # 2. normalize (the trim is saved/reused by normalize itself)
    video = (videos_dir or config.VIDEOS_DIR) / f"{song_id}.mp4"
    if reuse and video.exists() and start is None and end is None:
        print(f"reusing {video}")
    else:
        video = normalize(raw, song_id, start, end, videos_dir, maps_dir)
        print(f"normalized -> {video}")

    # 3. poses
    poses = _poses(video, song_id, crop_t, model, fps, coach, reuse, maps_dir)
    duration = poses["duration_s"]

    # 4. beats
    y = load_audio(video)
    tempo, beats, how = song_beats(y, config.AUDIO_SR, duration, bpm_v)
    beats = shift_beats(beats, offset, duration)
    note = ""
    if how == "detected" and not 75 <= tempo <= 170:
        note = "  (unusual: the tracker may have locked onto half or double tempo; check and pass --bpm)"
    print(f"BPM {tempo:.2f} ({how}), {len(beats)} beats, offset {offset:+.3f} s{note}")

    # 5. moves
    found = None
    if region:
        t, b, d = region_signal(video, region)
        found = detect_popups(t, b, d)
        print(f"popups: {len(found)} found in region {list(region)} (delay {delay:.2f} s)")
    moves = make_moves(beats, duration, ov, bpmove, found, delay)
    n_src = {s: sum(m["source"] == s for m in moves) for s in ("beats", "popups", "manual")}
    n_ex = sum(bool(m.get("excluded")) for m in moves)
    print(f"{len(moves)} moves ({', '.join(f'{v} {k}' for k, v in n_src.items() if v)}), {n_ex} excluded")

    m = assemble_map(song_id, poses, tempo, beats, moves, ov, {
        "beats": how, "offset_s": offset, "beats_per_move": bpmove,
        "popups": list(region) if region else None, "popup_delay_s": delay if region else None,
        "popups_found": len(found) if found is not None else None,
    })
    out = write_map(m, maps_dir)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t_start:.0f} s")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build data/maps/<song_id>.json from a raw video")
    ap.add_argument("video", type=Path, help="raw video (data/videos/raw/...)")
    ap.add_argument("--song-id")
    ap.add_argument("--start", type=float, help="trim start, seconds in the raw file")
    ap.add_argument("--end", type=float, help="trim end, seconds in the raw file")
    ap.add_argument("--crop", help="x,y,w,h in pixels of the normalized video, or none")
    ap.add_argument("--model", choices=["heavy", "full"], help="default heavy")
    ap.add_argument("--fps", type=float, help=f"pose sample rate (default {config.SAMPLE_FPS:g})")
    ap.add_argument("--coach", type=int, help="start on person N from extract --pick (default 1)")
    ap.add_argument("--bpm", help="fixed tempo (beat trackers often find half/double), or none")
    ap.add_argument("--beats-per-move", type=int)
    ap.add_argument("--popups", help="x,y,w,h screen region where rating popups appear, or none")
    ap.add_argument("--popup-delay", type=float, help=f"seconds from move end to popup (default {config.POPUP_DELAY_S})")
    ap.add_argument("--title")
    ap.add_argument("--artist")
    ap.add_argument("--reuse", action="store_true",
                    help="keep the normalized MP4 and a still-valid raw pose track")
    a = ap.parse_args(argv)
    try:
        build(a.video, a.song_id, start=a.start, end=a.end, crop=a.crop, model=a.model, fps=a.fps,
              coach=a.coach, bpm=a.bpm, beats_per_move=a.beats_per_move, popups=a.popups,
              popup_delay=a.popup_delay, title=a.title, artist=a.artist, reuse=a.reuse)
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"build failed: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

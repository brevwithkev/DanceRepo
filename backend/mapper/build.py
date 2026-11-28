"""Build a map: normalize + extract + beats/moves -> data/maps/<song_id>.json.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.build "..\\data\\videos\\raw\\<file>.mp4" --song-id good-feeling
    # normalize:  --start S --end S            (seconds in the raw file)
    # extract:    --crop x,y,w,h|none  --model heavy|full  --fps 15  --coach N
    # moves:      --bpm 107|none  --beats-per-move 2  --popups x,y,w,h|none  --popup-delay 0.3
    # map info:   --title "..." --artist "..."  --expected-moves 118  (from the results screen)
    # --pick-popups: save frames with a pixel grid (data/pick/<song_id>.popups.N.jpg) and exit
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
    "expected_moves": 118                 the results screen's move count (same as --expected-moves):
                                          build prints popups/moves found vs expected, warns beyond 3%

The raw pose track (data/maps/<song_id>.raw.npz) is always saved; the debug video needs it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import config, overrides, rawtrack
from .extract import as_fraction, build_frames, extract, parse_crop, poses_dict
from .config import PopupConfig
from .moves import load_audio, make_moves, parse_region, region_signal, shift_beats, song_beats, detect_popups
from .normalize import _start_time, _tool, normalize, probe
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
            "tracker": "new", **_video_stamp(video)}
    if reuse and raw_out.exists():
        times, world, vis, meta = rawtrack.load_raw(raw_out)
        stale = [k for k, v in want.items() if meta.get(k) != v]
        if not stale and rawtrack.load_image(raw_out) is not None:
            print(f"reusing raw track {raw_out}")
            frames, stats = build_frames(times, world, vis, meta["fps_sampled"])
            return poses_dict(song_id, video.name, model, crop, meta["fps_sampled"], meta["duration_s"],
                              frames, stats, [tuple(g) for g in meta.get("coach_gaps", [])])
        print(f"raw track is stale ({', '.join(stale) or 'no image landmarks'}): re-extracting")
    # "tracker" marks raw tracks made before the single-person / scene-cut rules as stale
    return extract(video, song_id, crop, model, as_fraction(fps), coach - 1, raw_out,
                   {**_video_stamp(video), "tracker": "new"})


def count_check(label: str, found: int, expected: int | None,
                tol: float = PopupConfig().count_tolerance) -> tuple[str, bool]:
    """('<label>: 117 found / 118 expected (-1, 0.8%)', off_by_more_than_tol)."""
    if not expected:
        return f"{label}: {found} found (no expected_moves set)", False
    diff = found - expected
    rel = abs(diff) / expected
    off = rel > tol + 1e-12
    line = f"{label}: {found} found / {expected} expected ({diff:+d}, {rel:.1%})"
    if off:
        line += f"  WARNING: off by more than {tol:.0%}"
    return line, off


def pick_times(duration: float, n: int) -> list[float]:
    """n song times spread over the middle of the song (popups are on screen most of the time)."""
    if n == 1:
        return [round(duration / 2, 2)]
    return [round(duration * (0.15 + 0.7 * k / (n - 1)), 2) for k in range(n)]


def _label(img, text, org, scale=1.0):
    import cv2

    fs, th = 0.45 * scale, max(1, round(scale))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), th, cv2.LINE_AA)


def draw_grid(img, region=None):
    """Pixel grid: thin lines every 50 px, labelled lines every 100 px; the saved region in magenta."""
    import cv2

    H, W = img.shape[:2]
    sc = H / 720  # labels readable on 1080p frames too
    over = img.copy()
    for x in range(0, W, 50):
        cv2.line(over, (x, 0), (x, H - 1), (255, 255, 255) if x % 100 == 0 else (150, 150, 150), 1)
    for y in range(0, H, 50):
        cv2.line(over, (0, y), (W - 1, y), (255, 255, 255) if y % 100 == 0 else (150, 150, 150), 1)
    img[:] = cv2.addWeighted(over, 0.5, img, 0.5, 0)
    for x in range(100, W, 100):
        _label(img, str(x), (x + 2, int(14 * sc)), sc)
        _label(img, str(x), (x + 2, H - int(6 * sc)), sc)
    for y in range(100, H, 100):
        _label(img, str(y), (2, y - 3), sc)
        _label(img, str(y), (W - int(40 * sc), y - 3), sc)
    if region:
        x, y, w, h = region
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 255), 2)
    return img


def pick_popups(raw: Path, song_id: str, start: float | None = None, end: float | None = None,
                n: int = 6, maps_dir: Path | None = None, pick_dir: Path | None = None) -> list[Path]:
    """Save n frames of the RAW video (inside the trimmed song, scaled like normalize does so pixel
    coordinates match the normalized video) with a pixel grid, to read off a --popups region."""
    import cv2

    raw = Path(raw)
    if not raw.exists():
        raise FileNotFoundError(raw)
    ov = overrides.load(song_id, maps_dir)
    start = start if start is not None else (ov.get("trim_start_s") or 0.0)
    end = end if end is not None else ov.get("trim_end_s")
    info = probe(raw)
    file_start = _start_time(info.get("format", {}))
    raw_dur = float(info.get("format", {}).get("duration", 0) or 0)
    song_dur = (end if end is not None else raw_dur) - start
    if song_dur <= 0:
        raise ValueError("cannot work out the song length (check --start/--end)")
    region = tuple(ov["popups"]) if ov.get("popups") else None
    out_dir = pick_dir or config.PICK_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, t in enumerate(pick_times(song_dur, n), 1):
        png = subprocess.run(
            [_tool("ffmpeg"), "-v", "error", "-nostdin", "-ss", f"{file_start + start + t:.3f}", "-i", str(raw),
             "-frames:v", "1", "-vf", f"scale=-2:'min({config.MAX_HEIGHT},ih)'", "-f", "image2pipe",
             "-c:v", "png", "-"], check=True, capture_output=True).stdout
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        draw_grid(img, region)
        for color, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(img, f"song t={t:.2f} s", (60, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, th, cv2.LINE_AA)
        path = out_dir / f"{song_id}.popups.{k}.jpg"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths


def _opt(value: str | None, parse):
    """CLI value -> (given, parsed). 'none' clears the saved setting."""
    if value is None:
        return False, None
    return True, (None if value.lower() == "none" else parse(value))


def build(raw: Path, song_id: str | None = None, *, start=None, end=None, crop: str | None = None,
          model: str | None = None, fps: float | None = None, coach: int | None = None, bpm: str | None = None,
          beats_per_move: int | None = None, popups: str | None = None, popup_delay: float | None = None,
          title: str | None = None, artist: str | None = None, expected_moves: str | None = None,
          reuse: bool = False,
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
                            ("popups", popups, lambda s: list(parse_region(s))),
                            ("expected_moves", expected_moves, int)):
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
    expected = ov.get("expected_moves")
    if expected is not None and int(expected) < 1:
        raise ValueError("expected_moves must be >= 1")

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
        print(f"popups in region {list(region)} (delay {delay:.2f} s):")
        print("  " + count_check("popups", len(found), expected)[0])
    moves = make_moves(beats, duration, ov, bpmove, found, delay)
    n_src = {s: sum(m["source"] == s for m in moves) for s in ("beats", "popups", "manual")}
    n_ex = sum(bool(m.get("excluded")) for m in moves)
    print(f"{len(moves)} moves ({', '.join(f'{v} {k}' for k, v in n_src.items() if v)}), {n_ex} excluded")
    if expected:
        print("  " + count_check("moves", len(moves), expected)[0])

    m = assemble_map(song_id, poses, tempo, beats, moves, ov, {
        "beats": how, "offset_s": offset, "beats_per_move": bpmove,
        "popups": list(region) if region else None, "popup_delay_s": delay if region else None,
        "popups_found": len(found) if found is not None else None,
        "expected_moves": expected,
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
    ap.add_argument("--expected-moves", help="move count from the game's results screen (or none)")
    ap.add_argument("--pick-popups", action="store_true",
                    help="save frames with a pixel grid to data/pick/<song_id>.popups.N.jpg, then exit")
    ap.add_argument("--title")
    ap.add_argument("--artist")
    ap.add_argument("--reuse", action="store_true",
                    help="keep the normalized MP4 and a still-valid raw pose track")
    a = ap.parse_args(argv)
    try:
        if a.pick_popups:
            song_id = a.song_id or overrides.song_id_from_name(a.video.name)
            for path in pick_popups(a.video, song_id, a.start, a.end):
                print(f"wrote {path}")
            print("read the popup region off the grid, then: python -m mapper.build ... --popups x,y,w,h")
            return 0
        build(a.video, a.song_id, start=a.start, end=a.end, crop=a.crop, model=a.model, fps=a.fps,
              coach=a.coach, bpm=a.bpm, beats_per_move=a.beats_per_move, popups=a.popups,
              popup_delay=a.popup_delay, title=a.title, artist=a.artist,
              expected_moves=a.expected_moves, reuse=a.reuse)
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"build failed: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

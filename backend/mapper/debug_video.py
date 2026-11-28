"""Debug video: the normalized video with the coach skeleton, move number, time, a flash on
every beat and a click mixed into the audio on every beat (so sync errors are audible).

    cd backend
    .\\.venv\\Scripts\\python -m mapper.debug_video <song_id>
    # options: --raw  (draw the uncleaned MediaPipe track instead, to compare)
    #          --from S --to S  (render only part, e.g. 20 s at the start, middle and end)
    #          --height 720  --out <path>
    #          --track <raw.npz>  (draw a test track from `mapper.extract --from/--to`, e.g.
    #                              data/test/<song_id>.<tracker>.<from>-<to>.raw.npz; beats and moves
    #                              still come from the map. Writes data/debug/<song_id>.<tracker>.<from>-<to>.mp4)

Needs data/maps/<song_id>.json and the raw track data/maps/<song_id>.raw.npz from mapper.build.
Writes data/debug/<song_id>[.raw][.<from>-<to>].mp4.

Joint colors (final track): green = real, visibility >= 0.5; yellow = real, visibility < 0.5;
blue = filled (interpolated); red = flagged bad and not filled (gap too long). A bone takes the
worse color of its two joints. With --raw: green/yellow by MediaPipe's visibility only.

The skeleton is drawn on the coach (un-mirrored back for display). "R" marks the map's RIGHT
wrist: the arm the player raises with their own right hand, so it sits on the coach's LEFT arm
(screen right). Beats click high on a move start, low otherwise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from . import config, rawtrack
from .clean import CleanConfig, clean_track, fill_gaps, smooth_track
from .landmarks import BONES, LR_PAIRS, NAMES, SWAP_PERM
from .mirror import mirror

NONE, GOOD, LOW, FILLED, BAD = 0, 1, 2, 3, 4
# BGR
COLORS = {GOOD: (60, 200, 60), LOW: (0, 220, 255), FILLED: (255, 140, 30), BAD: (40, 40, 240)}
SEVERITY = {NONE: 0, GOOD: 1, LOW: 2, FILLED: 3, BAD: 4}
R_WRIST, L_WRIST = NAMES.index("right_wrist"), NAMES.index("left_wrist")
CLICK_SR = 48000


# --- pure: what to draw -------------------------------------------------------------------


def final_display(times: np.ndarray, world: np.ndarray, vis: np.ndarray, img: np.ndarray, fps: float,
                  cfg: CleanConfig = CleanConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Raw track -> (positions (T, 33, 2), status (T, 33)) in the MAP's joint order.

    Runs the same mirror + clean as the map (extract.clean_raw), then applies the same swap
    repair, gap filling and smoothing to the image landmarks. Mirroring only renames joints
    here: positions stay where the coach really is on screen (un-mirrored for display).
    """
    times = np.asarray(times, float)
    world_m, vis_m = mirror(world, vis)
    res = clean_track(times, world_m, vis_m, cfg)
    pts = np.asarray(img, float)[:, SWAP_PERM].copy()
    v = np.nan_to_num(np.asarray(vis_m, float), nan=0.0)
    sw = res.checks["swapped"]
    for l, r in LR_PAIRS:
        rows = sw[:, l]
        pts[rows, l], pts[rows, r] = pts[rows, r].copy(), pts[rows, l].copy()
        v[rows, l], v[rows, r] = v[rows, r].copy(), v[rows, l].copy()
    bad = res.checks["bad"]
    pts3 = np.concatenate([pts, np.zeros(pts.shape[:2] + (1,))], axis=-1)
    real = np.isfinite(pts3).all(axis=-1)
    filled_pts, _, filled, usable = fill_gaps(times, pts3, v, bad, cfg)
    pos = smooth_track(filled_pts, usable, fps, cfg)[..., :2]
    status = np.full(v.shape, NONE, dtype=np.int8)
    status[real & (v < cfg.good_vis)] = LOW
    status[real & (v >= cfg.good_vis)] = GOOD
    status[real & bad] = BAD
    status[filled] = FILLED
    return pos, status


def raw_display(vis: np.ndarray, img: np.ndarray, good_vis: float = CleanConfig().good_vis
                ) -> tuple[np.ndarray, np.ndarray]:
    """Uncleaned MediaPipe track, renamed to the map's joint order (no swap repair, no filling)."""
    pts = np.asarray(img, float)[:, SWAP_PERM]
    v = np.nan_to_num(np.asarray(vis, float), nan=0.0)[:, SWAP_PERM]
    real = np.isfinite(pts).all(axis=-1)
    status = np.full(v.shape, NONE, dtype=np.int8)
    status[real] = np.where(v[real] >= good_vis, GOOD, LOW)
    return pts, status


def pose_at(t: float, times: np.ndarray, pos: np.ndarray, status: np.ndarray):
    """Positions linearly interpolated between samples (where both have data), nearest status."""
    k = int(np.searchsorted(times, t, side="right")) - 1
    if k < 0:
        return pos[0], status[0]
    if k >= len(times) - 1:
        return pos[-1], status[-1]
    a = (t - times[k]) / (times[k + 1] - times[k])
    p0, p1 = pos[k], pos[k + 1]
    both = (status[k] != NONE) & (status[k + 1] != NONE)
    p = np.where(both[:, None], (1 - a) * p0 + a * p1, p0 if a < 0.5 else p1)
    return p, status[k] if a < 0.5 else status[k + 1]


def move_at(t: float, moves: list[dict]) -> dict | None:
    for m in moves:
        if m["start"] <= t < m["end"]:
            return m
    return None


def click_track(beats, accents, start: float, length_s: float, sr: int = CLICK_SR) -> np.ndarray:
    """Mono float32 clicks at beat times (relative to start). Accented beats click higher."""
    out = np.zeros(int(round(length_s * sr)), np.float32)
    n = int(0.03 * sr)
    tt = np.arange(n) / sr
    env = np.exp(-tt / 0.006)
    acc = set(round(a, 3) for a in accents)
    for b in beats:
        i = int(round((b - start) * sr))
        if i < 0 or i >= len(out):
            continue
        f = 2600.0 if round(b, 3) in acc else 1500.0
        c = (0.6 * env * np.sin(2 * np.pi * f * tt)).astype(np.float32)
        m = min(n, len(out) - i)
        out[i:i + m] += c[:m]
    return np.clip(out, -1, 1)


def write_wav(path: Path, samples: np.ndarray, sr: int = CLICK_SR) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


# --- drawing ------------------------------------------------------------------------------


def _text(img, s, org, scale, color=(255, 255, 255)):
    import cv2

    th = max(1, int(round(scale * 2)))
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_overlay(frame, t: float, p: np.ndarray, st: np.ndarray, m: dict | None, n_moves: int,
                 beat_flash: float, raw_mode: bool, region=None, src_size=None) -> None:
    import cv2

    H, W = frame.shape[:2]
    s = H / 720
    xy = np.column_stack([p[:, 0] * W, p[:, 1] * H])
    for a, b in BONES:
        if st[a] == NONE or st[b] == NONE:
            continue
        worse = st[a] if SEVERITY[st[a]] >= SEVERITY[st[b]] else st[b]
        cv2.line(frame, tuple(np.round(xy[a]).astype(int)), tuple(np.round(xy[b]).astype(int)),
                 COLORS[worse], max(2, int(3 * s)), cv2.LINE_AA)
    for j in range(len(st)):
        if st[j] != NONE:
            r = max(2, int((3 if j <= 10 else 5) * s))
            cv2.circle(frame, tuple(np.round(xy[j]).astype(int)), r, COLORS[st[j]], -1, cv2.LINE_AA)
    for j, lab in ((R_WRIST, "R"), (L_WRIST, "L")):
        if st[j] != NONE:
            x, y = np.round(xy[j]).astype(int)
            _text(frame, lab, (x + int(8 * s), y - int(8 * s)), 0.8 * s,
                  (255, 255, 255) if lab == "R" else (180, 180, 180))
    if region is not None and src_size is not None:
        sx, sy = W / src_size[0], H / src_size[1]
        x, y, w, h = region
        cv2.rectangle(frame, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)),
                      (255, 0, 255), max(1, int(2 * s)))
    if beat_flash > 0:
        th = int(14 * s * beat_flash)
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (255, 255, 255), max(1, th))
    _text(frame, f"t {t:7.2f} s", (int(16 * s), int(40 * s)), 1.0 * s)
    if m is None:
        _text(frame, "no move", (int(16 * s), int(80 * s)), 1.0 * s, (180, 180, 180))
    else:
        col = (80, 80, 255) if m.get("excluded") else (255, 255, 255)
        label = f"move {m['id']}/{n_moves - 1} ({m['source']})" + ("  EXCLUDED" if m.get("excluded") else "")
        _text(frame, label, (int(16 * s), int(80 * s)), 1.0 * s, col)
    mode = "RAW (uncleaned)" if raw_mode else "FINAL"
    _text(frame, mode, (W - int(260 * s), int(40 * s)), 0.9 * s, (0, 200, 255) if raw_mode else (255, 255, 255))
    legend = [("real", GOOD), ("low vis", LOW)] if raw_mode else \
        [("real", GOOD), ("low vis", LOW), ("filled", FILLED), ("bad", BAD)]
    x = int(16 * s)
    for name, code in legend:
        cv2.circle(frame, (x + int(8 * s), H - int(22 * s)), int(8 * s), COLORS[code], -1, cv2.LINE_AA)
        _text(frame, name, (x + int(22 * s), H - int(14 * s)), 0.7 * s)
        x += int((40 + 14 * len(name)) * s)


# --- render -------------------------------------------------------------------------------


def render(song_id: str, raw_mode: bool = False, t_from: float = 0.0, t_to: float | None = None,
           height: int = 720, out: Path | None = None, track: Path | None = None) -> Path:
    import cv2

    from .extract import as_fraction
    from .normalize import _tool

    map_file = config.MAPS_DIR / f"{song_id}.json"
    raw_file = Path(track) if track else rawtrack.raw_path(song_id)
    if not map_file.exists():
        raise FileNotFoundError(f"missing {map_file}; run mapper.build first")
    if not raw_file.exists():
        raise FileNotFoundError(f"missing {raw_file}; run mapper.build first")
    m = json.loads(map_file.read_text(encoding="utf-8"))
    times, world, vis, meta = rawtrack.load_raw(raw_file)
    img = rawtrack.load_image(raw_file)
    if img is None:
        raise ValueError(f"{raw_file} has no image landmarks (saved before Phase 2B): "
                         f"rebuild without --reuse")
    if track is None and len(times) != len(m["frames"]):
        raise ValueError(f"raw track ({len(times)} samples) does not match the map "
                         f"({len(m['frames'])} frames): rebuild the map")
    if raw_mode:
        pos, status = raw_display(vis, img)
    else:
        pos, status = final_display(times, world, vis, img, float(meta["fps_sampled"]))

    video = config.VIDEOS_DIR / m["video_file"]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    fps = as_fraction(cap.get(cv2.CAP_PROP_FPS))
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0 = max(0, int(np.ceil(t_from * fps - 1e-9)))
    i1 = n_frames if t_to is None else min(n_frames, int(np.ceil(t_to * fps - 1e-9)))
    if i1 <= i0:
        raise ValueError("--to must be after --from")
    start, length = float(i0 / fps), float((i1 - i0) / fps)
    out_h = min(height, src_h) // 2 * 2
    out_w = int(round(src_w * out_h / src_h)) // 2 * 2

    beats = np.array(m["beats"], float)
    moves = m["moves"]
    starts = [mv["start"] for mv in moves]
    region = m.get("mapper", {}).get("popups")
    mode = f".{meta['tracker']}" if track and meta.get("tracker") else ""
    suffix = mode + (".raw" if raw_mode else "") + (f".{t_from:g}-{t_to:g}" if (t_from or t_to is not None) else "")
    out = out or config.DEBUG_DIR / f"{song_id}{suffix}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        click = Path(td) / "click.wav"
        accents = [b for b in beats if any(abs(b - s0) < 1e-3 for s0 in starts)]
        write_wav(click, click_track(beats, accents, start, length))
        cmd = [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}",
               "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", "-",
               "-ss", f"{start:.6f}", "-t", f"{length:.6f}", "-i", str(video),
               "-i", str(click),
               "-filter_complex",
               "[1:a]aformat=sample_rates=48000:channel_layouts=stereo[a];"
               "[2:a]aformat=sample_rates=48000:channel_layouts=stereo[c];"
               "[a][c]amix=inputs=2:duration=first:normalize=0[aout]",
               "-map", "0:v", "-map", "[aout]",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out)]
        has_audio = True
        from .normalize import probe
        if not any(s.get("codec_type") == "audio" for s in probe(video)["streams"]):
            has_audio = False  # clicks only
            cmd = cmd[:cmd.index("-ss")] + ["-i", str(click), "-map", "0:v", "-map", "1:a",
                                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for _ in range(i0):  # decode-accurate skip (seeking can land on the wrong frame)
                if not cap.grab():
                    break
            for i in range(i0, i1):
                ok, frame = cap.read()
                if not ok:
                    break
                t = float(i / fps)
                if (out_w, out_h) != (src_w, src_h):
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                p, st = pose_at(t, times, pos, status)
                kb = int(np.searchsorted(beats, t, side="right")) - 1
                since = t - beats[kb] if kb >= 0 else 1e9
                flash = max(0.0, 1.0 - since / 0.12)
                draw_overlay(frame, t, p, st, move_at(t, moves), len(moves), flash, raw_mode,
                             region, (src_w, src_h))
                proc.stdin.write(frame.tobytes())
        finally:
            cap.release()
            proc.stdin.close()
            code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed ({code})")
    print(f"wrote {out} ({length:.1f} s{'' if has_audio else ', no song audio: clicks only'})")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render a debug video for a built map")
    ap.add_argument("song_id")
    ap.add_argument("--raw", action="store_true", help="draw the uncleaned track instead")
    ap.add_argument("--from", dest="t_from", type=float, default=0.0, help="start, song seconds")
    ap.add_argument("--to", dest="t_to", type=float, help="end, song seconds")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--track", type=Path, help="raw track to draw instead of data/maps/<song_id>.raw.npz")
    a = ap.parse_args(argv)
    try:
        render(a.song_id, a.raw, a.t_from, a.t_to, a.height, a.out, a.track)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:  # OSError: ffmpeg pipe
        print(f"debug_video failed: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

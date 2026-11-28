"""Extract the coach's (mirrored, cleaned, smoothed) world landmarks from a normalized video.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.extract "..\\data\\videos\\<song_id>.mp4"
    # options: --fps 15  --model heavy|full  --crop x,y,w,h|none  --pick  --coach N  --song-id <id>
    #          --save-raw   (also write data/maps/<song_id>.raw.npz for `python -m mapper.report`)

--pick saves data/pick/<song_id>.jpg: the first frame with people, each boxed and numbered
(1 = the automatic choice), and prints their pixel boxes for --crop. Then --coach N starts on
person N instead of the automatic choice. A given --crop is saved in the overrides file and reused.

Writes data/maps/<song_id>.poses.json with "mapper", "duration_s", "mirrored", "landmark_order"
and "frames" in the map format; Phase 2B's build adds beats and moves.

Timestamps are song time: frame_index / fps (the normalized file is constant frame rate).
This is the ONLY place mirroring happens (via mirror.py), and only on coach data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import config, overrides, rawtrack
from .clean import CleanConfig, CleanResult, clean_track, smooth_track
from .coach import CoachTracker, Person, person_from_landmarks, rank_people
from .landmarks import N
from .mirror import mirror


# --- pure helpers (tested) ----------------------------------------------------------------


def as_fraction(fps: float) -> Fraction:
    return Fraction(fps).limit_denominator(10000)


def is_sampled(i: int, src_fps: Fraction, target_fps: Fraction) -> bool:
    """Sample frame i when it starts a new 1/target_fps slot. Exact rational arithmetic."""
    if target_fps >= src_fps or i == 0:
        return True
    return (i * target_fps // src_fps) != ((i - 1) * target_fps // src_fps)


def frame_time(i: int, src_fps: Fraction) -> float:
    return float(i / src_fps)


def parse_crop(s: str | None) -> tuple[int, int, int, int] | None:
    if s is None or s.lower() == "none":
        return None
    parts = [int(round(float(p))) for p in s.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0 or parts[0] < 0 or parts[1] < 0:
        raise ValueError("--crop must be x,y,w,h with w,h > 0")
    return tuple(parts)  # type: ignore[return-value]


def clean_raw(times: np.ndarray, world: np.ndarray, vis: np.ndarray,
              cfg: CleanConfig = CleanConfig()) -> CleanResult:
    """Raw (unmirrored) coach track -> mirrored + cleaned. The one place the coach is mirrored;
    mapper.report calls this too, so it sees exactly what the map gets."""
    world_m, vis_m = mirror(world, vis)
    return clean_track(times, world_m, vis_m, cfg)


def build_frames(times: np.ndarray, world: np.ndarray, vis: np.ndarray, fps: float,
                 cfg: CleanConfig = CleanConfig()) -> tuple[list[dict], dict]:
    """Raw (unmirrored) coach track -> mirrored, cleaned, smoothed map frames + clean stats."""
    cleaned = clean_raw(times, world, vis, cfg)
    smooth = smooth_track(cleaned.world, cleaned.usable, fps, cfg)
    frames = [
        {
            "t": round(float(t), 3),
            "world": np.round(smooth[k], 3).tolist(),
            "vis": np.round(np.clip(cleaned.vis[k], 0.0, 1.0), 2).tolist(),
        }
        for k, t in enumerate(times)
    ]
    return frames, cleaned.stats


# --- video / MediaPipe --------------------------------------------------------------------


def _prepare(frame, crop):
    """Crop then downscale to POSE_HEIGHT. Returns (image, (x0, y0, w, h) of the crop in the frame)."""
    import cv2

    H, W = frame.shape[:2]
    if crop:
        x, y, w, h = crop
        x, y = min(x, W - 1), min(y, H - 1)
        w, h = min(w, W - x), min(h, H - y)
        frame = frame[y:y + h, x:x + w]
    else:
        x, y, w, h = 0, 0, W, H
    if frame.shape[0] > config.POSE_HEIGHT:
        scale = config.POSE_HEIGHT / frame.shape[0]
        frame = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)), config.POSE_HEIGHT),
                           interpolation=cv2.INTER_AREA)
    return frame, (x, y, w, h)


def _landmarker(model: str):
    from mediapipe.tasks.python import BaseOptions, vision

    path = config.MODELS_DIR / f"pose_landmarker_{model}.task"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run scripts/fetch_models.py")
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=config.NUM_POSES,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _detect(landmarker, image, t_ms: int):
    import cv2
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms)
    people = [person_from_landmarks(np.array([[lm.x, lm.y] for lm in pose])) for pose in result.pose_landmarks]
    return result, people


def _sampled_frames(cap, src_fps: Fraction, target_fps: Fraction):
    """Yield (frame_index, frame) for sampled frames: grab() every frame, retrieve() only sampled ones."""
    i = 0
    while cap.grab():
        if is_sampled(i, src_fps, target_fps):
            ok, frame = cap.retrieve()
            if ok:
                yield i, frame
        i += 1


def pick(video: Path, song_id: str, crop, model: str, target_fps: Fraction) -> int:
    import cv2

    cap = cv2.VideoCapture(str(video))
    src_fps = as_fraction(cap.get(cv2.CAP_PROP_FPS))
    with _landmarker(model) as lm:
        for i, frame in _sampled_frames(cap, src_fps, target_fps):
            image, (cx, cy, cw, ch) = _prepare(frame, crop)
            _, people = _detect(lm, image, round(i * 1000 / src_fps))
            if not people:
                continue
            H, W = frame.shape[:2]
            thick = max(2, H // 300)
            if crop:
                cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), (255, 255, 0), thick)
            print(f"t={frame_time(i, src_fps):.2f} s: {len(people)} people (1 = automatic coach choice)")
            for n, k in enumerate(rank_people(people), start=1):
                x0, y0, x1, y1 = people[k].box
                px0, py0 = int(cx + x0 * cw), int(cy + y0 * ch)
                px1, py1 = int(cx + x1 * cw), int(cy + y1 * ch)
                color = (0, 220, 0) if n == 1 else (0, 140, 255)
                cv2.rectangle(frame, (px0, py0), (px1, py1), color, thick)
                cv2.putText(frame, str(n), (px0 + 4, py0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, thick + 1)
                pw, ph = px1 - px0, py1 - py0
                sx, sy = max(0, px0 - pw // 4), max(0, py0 - ph // 8)
                sw, sh = min(W - sx, pw + pw // 2), min(H - sy, ph + ph // 4)
                print(f"  {n}: box x={px0} y={py0} w={pw} h={ph}   suggested --crop {sx},{sy},{sw},{sh}")
            out = config.PICK_DIR / f"{song_id}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), frame)
            print(f"wrote {out}\nthen: python -m mapper.extract {video} [--crop x,y,w,h] [--coach N]")
            return 0
    print("no people detected anywhere in the video", file=sys.stderr)
    return 1


def extract(video: Path, song_id: str, crop, model: str, target_fps: Fraction, coach_rank: int = 0,
            raw_out: Path | None = None, raw_meta: dict | None = None) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    src_fps = as_fraction(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / float(src_fps)
    print(f"{video.name}: {n_frames} frames @ {float(src_fps):.3f} fps ({duration:.1f} s), "
          f"sampling {float(target_fps):g} fps, model {model}, crop {crop}")

    tracker = CoachTracker(initial_rank=coach_rank)
    times, worlds, viss, imgs = [], [], [], []
    start = time.perf_counter()
    next_report = 10.0
    with _landmarker(model) as lm:
        for i, frame in _sampled_frames(cap, src_fps, target_fps):
            t = frame_time(i, src_fps)
            image, (cx, cy, cw, ch) = _prepare(frame, crop)
            result, people = _detect(lm, image, round(i * 1000 / src_fps))
            k = tracker.update(t, people)
            w = np.full((N, 3), np.nan)
            v = np.zeros(N)
            xy = np.full((N, 2), np.nan)
            if k is not None:
                pose = result.pose_world_landmarks[k]
                img = result.pose_landmarks[k]
                w = np.array([[p.x, p.y, p.z] for p in pose])
                v = np.array([(p.visibility if p.visibility is not None else q.visibility) or 0.0
                              for p, q in zip(pose, img)])
                # image landmarks of the crop -> normalized to the full frame (debug video only)
                H, W = frame.shape[:2]
                xy = np.array([[(cx + q.x * cw) / W, (cy + q.y * ch) / H] for q in img])
            imgs.append(xy)
            times.append(t)
            worlds.append(w)
            viss.append(v)
            if t >= next_report:
                el = time.perf_counter() - start
                print(f"  {t:6.0f} s  ({t / el:.2f}x real time)")
                next_report += 10.0
    cap.release()
    if not times:
        raise ValueError(f"no frames read from {video}")
    duration = max(duration, times[-1])
    tracker.finish(duration)

    if raw_out is not None:
        rawtrack.save_raw(raw_out, np.array(times), np.array(worlds), np.array(viss),
                          {"song_id": song_id, "video_file": video.name, "model": model,
                           "crop": list(crop) if crop else None, "fps_sampled": float(target_fps),
                           "duration_s": duration,
                           "coach_gaps": [[a, b] for a, b in tracker.gaps], **(raw_meta or {})}, img=np.array(imgs))
        print(f"  saved raw track {raw_out}")
    frames, stats = build_frames(np.array(times), np.array(worlds), np.array(viss), float(target_fps))
    wall = time.perf_counter() - start
    for a, b in tracker.gaps:
        print(f"  coach lost {a:.2f}-{b:.2f} s ({b - a:.2f} s), re-acquired")
    print(f"processed {duration:.1f} s of video in {wall:.1f} s: {duration / wall:.2f}x real time")
    print(f"  clean: {stats}")
    return poses_dict(song_id, video.name, model, crop, float(target_fps), duration, frames, stats,
                      tracker.gaps)


def poses_dict(song_id: str, video_file: str, model: str, crop, fps: float, duration: float,
               frames: list[dict], stats: dict, gaps) -> dict:
    """The pose part of a map (everything except title/artist, beats, bpm, moves)."""
    return {
        "song_id": song_id,
        "video_file": video_file,
        "mapper": {
            "model": model,
            "crop": list(crop) if crop else None,
            "fps_sampled": fps,
            "clean": stats,
            "coach_gaps": [[round(a, 3), round(b, 3)] for a, b in gaps],
        },
        "duration_s": round(duration, 3),
        "mirrored": True,
        "landmark_order": "mediapipe_pose_33",
        "frames": frames,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract the mirrored coach track from a normalized video")
    ap.add_argument("video", type=Path)
    ap.add_argument("--song-id", help="default: the video file name (data/videos/<song_id>.mp4)")
    ap.add_argument("--fps", type=float, default=config.SAMPLE_FPS)
    ap.add_argument("--model", choices=["heavy", "full"], default="heavy")
    ap.add_argument("--crop", help="x,y,w,h in pixels of the normalized video, or 'none' to clear")
    ap.add_argument("--pick", action="store_true", help="save the first frame with people numbered, then exit")
    ap.add_argument("--coach", type=int, default=1, help="start on person N from --pick (default 1 = auto)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--save-raw", action="store_true",
                    help="also save the raw track to data/maps/<song_id>.raw.npz (for mapper.report)")
    args = ap.parse_args(argv)

    song_id = args.song_id or args.video.stem
    try:
        if args.crop is not None:
            crop = parse_crop(args.crop)
            overrides.update(song_id, {"crop": list(crop) if crop else None})
        else:
            saved = overrides.load(song_id).get("crop")
            crop = tuple(saved) if saved else None
        if args.fps <= 0 or args.coach < 1:
            raise ValueError("--fps must be > 0 and --coach >= 1")
        target = as_fraction(args.fps)
        if args.pick:
            return pick(args.video, song_id, crop, args.model, target)
        raw_out = rawtrack.raw_path(song_id) if args.save_raw else None
        data = extract(args.video, song_id, crop, args.model, target, args.coach - 1, raw_out)
    except (FileNotFoundError, ValueError) as e:
        print(f"extract failed: {e}", file=sys.stderr)
        return 1
    out = args.out or config.MAPS_DIR / f"{song_id}.poses.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(data['frames'])} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""THROWAWAY feasibility spike (PLAN.md Prompt 0B). Not part of the mapper pipeline.

Runs MediaPipe Pose Landmarker (full model, VIDEO mode, numPoses 1) on the first
N seconds of a video and writes an MP4 with the skeleton drawn on it, so you can
eyeball whether MediaPipe can track a Just Dance coach.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.spike "..\\data\\videos\\raw\\<file>.mp4"
    # options: --start 0  --seconds 60  --model full|lite|heavy  --out <path>

Output defaults to data/spike/<video name>_spike.mp4 (gitignored).
Draws landmarks as-is: no mirroring, no smoothing.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


def vis_color(v: float) -> tuple[int, int, int]:
    # BGR: green > 0.7, yellow 0.4-0.7, red < 0.4 (same bands as the Phase 1 overlay)
    if v > 0.7:
        return (0, 200, 0)
    if v >= 0.4:
        return (0, 220, 255)
    return (0, 0, 255)


def draw_pose(frame, landmarks) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    vis = [lm.visibility or 0.0 for lm in landmarks]
    thick = max(2, h // 240)
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), thick, cv2.LINE_AA)
    for p, v in zip(pts, vis):
        cv2.circle(frame, p, thick * 2, vis_color(v), -1, cv2.LINE_AA)


def open_writer(out: Path, w: int, h: int, fps: float):
    """Pipe frames to ffmpeg (H.264, plays in Chrome); fall back to OpenCV mp4v."""
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out)],
            stdin=subprocess.PIPE,
        )
        return (lambda f: proc.stdin.write(f.tobytes())), (lambda: (proc.stdin.close(), proc.wait()))
    print("ffmpeg not found; writing mp4v with OpenCV (may not play in Chrome)")
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    return vw.write, vw.release


def main() -> int:
    ap = argparse.ArgumentParser(description="MediaPipe coach-tracking spike")
    ap.add_argument("video", type=Path)
    ap.add_argument("--start", type=float, default=0.0, help="skip this many seconds first (e.g. menus)")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    model_path = MODELS_DIR / f"pose_landmarker_{args.model}.task"
    if not model_path.exists():
        print(f"missing {model_path}; run scripts/fetch_models.py", file=sys.stderr)
        return 1
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"cannot open {args.video}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(args.seconds * fps)
    out = args.out or ROOT / "data" / "spike" / f"{args.video.stem}_spike.mp4"
    write, close = open_writer(out, w, h, fps)
    start_frame = int(round(args.start * fps))
    for _ in range(start_frame):  # grab() decodes without converting; frame-accurate unlike seeking
        if not cap.grab():
            break

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    print(f"{args.video.name}: {w}x{h} @ {fps:.2f} fps, processing {args.seconds:.0f} s from t={args.start:.1f} s "
          f"({max_frames} frames) with the {args.model} model")

    frames = detected = 0
    pose_time = 0.0
    start = time.perf_counter()
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while frames < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            # Song time from frame index (input is constant frame rate), in ms for MediaPipe.
            t_ms = int(round((start_frame + frames) * 1000.0 / fps))
            rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t0 = time.perf_counter()
            result = landmarker.detect_for_video(rgb, t_ms)
            pose_time += time.perf_counter() - t0

            if result.pose_landmarks:
                detected += 1
                draw_pose(frame, result.pose_landmarks[0])
            else:
                cv2.putText(frame, "NO POSE", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            cv2.putText(frame, f"t={t_ms / 1000:6.2f}s", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            write(frame)
            frames += 1
            if frames % int(fps * 10) == 0:
                print(f"  {frames / fps:5.0f} s done")
    cap.release()
    close()

    wall = time.perf_counter() - start
    video_s = frames / fps
    if frames == 0:
        print("no frames read", file=sys.stderr)
        return 1
    print(f"\nprocessed {video_s:.1f} s of video ({frames} frames) in {wall:.1f} s")
    print(f"  total:     {wall / video_s:.2f} s per s of video ({video_s / wall:.2f}x real time)")
    print(f"  pose only: {pose_time / video_s:.2f} s per s of video ({pose_time / frames * 1000:.1f} ms/frame)")
    print(f"  pose detected in {detected}/{frames} frames ({100 * detected / frames:.1f}%)")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

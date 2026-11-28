"""Normalize a downloaded video so the browser and the mapper see the same timestamps.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.normalize "..\\data\\videos\\raw\\<file>.mp4" [--start 12.5] [--end 215]
    # options: --song-id <id>  (default: slug of the file name)

Writes data/videos/<song_id>.mp4: H.264 (yuv420p) + AAC, constant frame rate, at most 1080p,
+faststart, first frame at t=0. --start/--end are seconds in the RAW file (cut menus and the
results screen) and are saved as trim_start_s/trim_end_s in data/maps/<song_id>.overrides.json.
Without --start/--end the trim saved there is reused, so re-running reproduces the same file.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

from . import config, overrides

COMMON_FPS = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
              Fraction(50), Fraction(60000, 1001), Fraction(60)]


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} not found on PATH (winget install ffmpeg, then open a new terminal)")
    return path


def probe(path: Path) -> dict:
    out = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)


def _parse_rate(s: str | None) -> Fraction | None:
    try:
        r = Fraction(s)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return r if r > 0 else None


def choose_fps(avg: str | None, base: str | None) -> Fraction:
    """Output frame rate: the source's average rate snapped to a standard rate, capped at MAX_FPS."""
    rate = _parse_rate(avg) or _parse_rate(base) or Fraction(config.DEFAULT_FPS)
    snapped = min(COMMON_FPS, key=lambda c: abs(float(c - rate)))
    if abs(float(snapped - rate)) / float(rate) < 0.02:
        rate = snapped
    else:
        rate = Fraction(round(float(rate) * 1000), 1000)
    return min(rate, Fraction(config.MAX_FPS))


def _start_time(d: dict) -> float:
    try:
        return float(d.get("start_time", 0.0))
    except (TypeError, ValueError):
        return 0.0


def build_command(raw: Path, out: Path, fps: Fraction, t0: float, t1: float | None, has_audio: bool) -> list[str]:
    """ffmpeg command. t0/t1 are ABSOLUTE timestamps in the raw file (we run with -copyts).

    The fps filter starts its constant-rate grid exactly at t0 and setpts moves it to 0, so the
    first video frame is at 0. Audio is cut (or padded with silence) to the same t0, so A/V sync
    is kept even when the raw streams start at different times (audio priming, edit lists).
    """
    end_v = f",trim=end={t1:.6f}" if t1 is not None else ""
    end_a = f":end={t1:.6f}" if t1 is not None else ""
    cmd = [_tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-copyts",
           "-i", str(raw), "-map", "0:v:0"]
    cmd += [
        "-vf", f"fps={fps.numerator}/{fps.denominator}:start_time={t0:.6f}{end_v},setpts=PTS-STARTPTS,"
               f"scale=-2:'min({config.MAX_HEIGHT},ih)':flags=lanczos,format=yuv420p",
        "-fps_mode", "cfr",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high",
        # No B-frames: pts == dts, so no composition delay can push the first frame past 0.
        "-bf", "0",
    ]
    if has_audio:
        cmd += [
            "-map", "0:a:0",
            "-af", f"atrim=start={t0:.6f}{end_a},asetpts=PTS-{t0:.6f}/TB,aresample=48000:async=1:first_pts=0",
            "-c:a", "aac", "-b:a", "192k", "-ac", "2",
        ]
    cmd += [
        "-movflags", "+faststart",
        # NOT make_zero: the AAC encoder's 1024 priming samples have negative pts, and make_zero
        # shifts EVERY stream forward by that much, so video would start at 0.021 s. With auto,
        # the MP4 muxer hides the priming in an edit list and video and audio both start at 0
        # (the filters above already rebase both streams to 0, which is what make_zero was for).
        "-avoid_negative_ts", "auto",
        "-map_metadata", "-1", "-map_chapters", "-1",
        str(out),
    ]
    return cmd


def normalize(raw: Path, song_id: str | None = None, start: float | None = None, end: float | None = None,
              videos_dir: Path | None = None, maps_dir: Path | None = None) -> Path:
    """Normalize raw -> <videos_dir>/<song_id>.mp4, saving/reusing the trim in the overrides file.

    start/end are seconds in the raw file as a player shows them (from the file's start).
    """
    raw = Path(raw)
    if not raw.exists():
        raise FileNotFoundError(raw)
    song_id = song_id or overrides.song_id_from_name(raw.name)
    explicit = start is not None or end is not None
    if not explicit:
        saved = overrides.load(song_id, maps_dir)
        start, end = saved.get("trim_start_s"), saved.get("trim_end_s")
    if start is not None and start < 0:
        raise ValueError("--start must be >= 0")
    if end is not None and end <= (start or 0.0):
        raise ValueError("--end must be after --start")

    info = probe(raw)
    video = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"{raw} has no video stream")
    has_audio = any(s.get("codec_type") == "audio" for s in info["streams"])
    fps = choose_fps(video.get("avg_frame_rate"), video.get("r_frame_rate"))
    file_start = _start_time(info.get("format", {}))
    video_start = _start_time(video)
    t0 = max(video_start, file_start + (start or 0.0))
    t1 = file_start + end if end is not None else None

    out = (videos_dir or config.VIDEOS_DIR) / f"{song_id}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    try:
        subprocess.run(build_command(raw, tmp, fps, t0, t1, has_audio), check=True)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    if explicit:
        overrides.update(song_id, {"trim_start_s": start, "trim_end_s": end}, maps_dir)
    return out


def first_frame_time(path: Path) -> float:
    """pts (seconds) of the first decoded video frame, as ffprobe reports it."""
    out = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
         "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    return float(out[0].strip(","))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Normalize a raw video to H.264/AAC constant-frame-rate MP4")
    ap.add_argument("video", type=Path)
    ap.add_argument("--song-id")
    ap.add_argument("--start", type=float, help="trim start, seconds in the raw file")
    ap.add_argument("--end", type=float, help="trim end, seconds in the raw file")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    try:
        out = normalize(args.video, args.song_id, args.start, args.end)
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"normalize failed: {e}", file=sys.stderr)
        return 1
    info = probe(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    print(f"wrote {out}")
    print(f"  {v['width']}x{v['height']} @ {v['avg_frame_rate']} fps, {float(info['format']['duration']):.2f} s, "
          f"first frame at {first_frame_time(out):.3f} s ({time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

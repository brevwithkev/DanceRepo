"""Compare the old and new coach tracker (extract --tracker) on a time range of a song.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.compare_detect good-feeling --from 215 --to 235
    # options: --trackers old,new  --rerun  --model heavy|full  --cut-threshold 12

Runs `mapper.extract --from/--to --tracker <t>` for each tracker whose test track
data/test/<song_id>.<t>.<from>-<to>.raw.npz is missing (or all with --rerun), then prints one
row per tracker, computed with the same mirror + clean as the map (extract.clean_raw):

  bad%     scoring-joint samples flagged bad (bone + spike + ceiling)
  filled%  scoring-joint samples interpolated by gap filling
  lowvis%  scoring-joint samples found but with visibility < good_vis
  nopose%  samples with no coach pose at all
  jit raw  median |second difference| (mm) of good raw scoring joints: noise + real acceleration,
           so only compare rows of the same clip
  jit map  the same on the final smoothed track
  rejects  samples where MediaPipe found people but the coach tracker matched none (count)
  runtime  seconds of pose extraction for the range (excludes decoding up to the range start)

Cleaning runs on the clip alone, so bone medians come from the clip, not the whole song.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from . import config, overrides, rawtrack
from .clean import CleanConfig, smooth_track
from .extract import SCORING, as_fraction, clean_raw, extract, range_paths
from .mirror import mirror


def jitter_mm(world: np.ndarray, ok: np.ndarray) -> float:
    """Median |p[t+1] - 2 p[t] + p[t-1]| in mm over scoring joints where `ok` holds at t-1, t, t+1."""
    w = np.asarray(world, float)[:, SCORING]
    m = np.asarray(ok, bool)[:, SCORING]
    if w.shape[0] < 3:
        return float("nan")
    acc = np.linalg.norm(w[2:] - 2 * w[1:-1] + w[:-2], axis=-1)
    valid = m[2:] & m[1:-1] & m[:-2]
    return float(np.median(acc[valid]) * 1000) if valid.any() else float("nan")


def track_metrics(times: np.ndarray, world: np.ndarray, vis: np.ndarray, fps: float,
                  cfg: CleanConfig = CleanConfig()) -> dict:
    """Quality numbers for one raw (unmirrored) coach track, as percentages of scoring-joint samples."""
    res = clean_raw(times, world, vis, cfg)
    c = res.checks
    n = len(times) * len(SCORING)

    def pct(mask):
        return 100.0 * float(mask[:, SCORING].sum()) / n if n else 0.0

    world_m, vis_m = mirror(world, vis)  # same joint order as res.checks
    good = np.isfinite(world_m).all(-1) & (np.nan_to_num(vis_m) >= cfg.good_vis) & ~c["bad"]
    final = smooth_track(res.world, res.usable, fps, cfg)
    no_pose = ~np.isfinite(np.asarray(world, float)).all(-1).any(-1)
    return {
        "bad": pct(c["bad"]),
        "filled": pct(res.filled),
        "low_vis": pct(c["low_vis"]),
        "no_pose": 100.0 * float(no_pose.mean()) if len(times) else 0.0,
        "jitter_raw_mm": jitter_mm(world_m, good),
        "jitter_map_mm": jitter_mm(final, res.usable),
    }


def format_table(rows: list[tuple[str, dict]]) -> str:
    head = (f"{'tracker':>8} {'bad%':>6} {'filled%':>8} {'lowvis%':>8} {'nopose%':>8} "
            f"{'jit raw':>8} {'jit map':>8} {'rejects':>8} {'runtime s':>10}")
    out = [head]
    for name, m in rows:
        rt = m.get("runtime_s")
        out.append(f"{name:>8} {m['bad']:6.1f} {m['filled']:8.1f} {m['low_vis']:8.1f} {m['no_pose']:8.1f} "
                   f"{m['jitter_raw_mm']:8.1f} {m['jitter_map_mm']:8.1f} {m.get('rejects', '-'):>8} "
                   f"{'-' if rt is None else f'{rt:.1f}':>10}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare the old and new coach tracker on a time range")
    ap.add_argument("song_id")
    ap.add_argument("--from", dest="t_from", type=float, required=True)
    ap.add_argument("--to", dest="t_to", type=float, required=True)
    ap.add_argument("--trackers", default="old,new")
    ap.add_argument("--rerun", action="store_true", help="re-extract even if the test track exists")
    ap.add_argument("--model", choices=["heavy", "full"], default="heavy")
    ap.add_argument("--fps", type=float, default=config.SAMPLE_FPS)
    ap.add_argument("--cut-threshold", type=float, default=config.CUT_DIFF)
    a = ap.parse_args(argv)
    modes = [m.strip() for m in a.trackers.split(",") if m.strip()]
    if a.t_to <= a.t_from or any(m not in config.TRACKERS for m in modes):
        print(f"need --to > --from and trackers from {config.TRACKERS}", file=sys.stderr)
        return 1
    video = config.VIDEOS_DIR / f"{a.song_id}.mp4"
    saved = overrides.load(a.song_id).get("crop")
    crop = tuple(saved) if saved else None
    rows = []
    for mode in modes:
        _, raw = range_paths(a.song_id, mode, a.t_from, a.t_to)
        if a.rerun or not raw.exists():
            extract(video, a.song_id, crop, a.model, as_fraction(a.fps), 0, raw,
                    tracker=mode, t_from=a.t_from, t_to=a.t_to, cut_threshold=a.cut_threshold)
        times, world, vis, meta = rawtrack.load_raw(raw)
        m = track_metrics(times, world, vis, float(meta["fps_sampled"]))
        m["runtime_s"] = meta.get("runtime_s")
        m["rejects"] = len(meta.get("tracker_rejected", []))
        rows.append((mode, m))
        print(f"{mode} {raw.name}: {len(meta.get('cuts', []))} possible cuts, "
              f"{meta.get('cut_repicks', 0)} re-picks after a cut, {meta.get('single_jumps', 0)} single-person jumps")
    print(f"\n{a.song_id} {a.t_from:g}-{a.t_to:g} s (scoring joints)")
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

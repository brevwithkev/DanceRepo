"""Report what the cleaning did to a song's coach track, per joint and per check.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.report <song_id>          # reads data/maps/<song_id>.raw.npz
    # options: --raw <path>  --min-fill 0.5

Needs the raw track: run `python -m mapper.extract ... --save-raw` once. The report re-runs the
same cleaning the map gets (extract.clean_raw), so you can change mapper/config.py or
mapper/clean.py and compare without re-running MediaPipe.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import rawtrack
from .clean import CleanResult, _runs
from .landmarks import NAMES

SCORING = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]  # shoulders, elbows, wrists, hips, knees, ankles
REST = [j for j in range(33) if j not in SCORING]
COLUMNS = ["swap", "bone", "spike", "ceiling", "bad", "low_vis", "no_pose", "filled",
           "filled_bad", "filled_low_vis", "filled_no_pose"]


def joint_counts(res: CleanResult, joints: list[int]) -> dict:
    """Sample counts summed over `joints` for each column."""
    c = res.checks
    f = res.filled
    masks = {
        "swap": c["swapped"], "bone": c["bone"], "spike": c["spike"], "ceiling": c["ceiling"],
        "bad": c["bad"], "low_vis": c["low_vis"], "no_pose": c["no_pose"], "filled": f,
        # why a filled sample was invalid (bad wins over low visibility)
        "filled_bad": f & c["bad"], "filled_low_vis": f & ~c["bad"] & c["low_vis"],
        "filled_no_pose": f & c["no_pose"],
    }
    return {k: int(masks[k][:, joints].sum()) for k in COLUMNS}


def joint_table(res: CleanResult) -> list[tuple[str, dict]]:
    rows = [(NAMES[j], joint_counts(res, [j])) for j in SCORING]
    rows.append(("== 12 SCORING", joint_counts(res, SCORING)))
    rows += [(NAMES[j], joint_counts(res, [j])) for j in REST]
    rows.append(("== REST (21)", joint_counts(res, REST)))
    return rows


def filled_ranges(times: np.ndarray, filled: np.ndarray, joints: list[int], min_s: float) -> list:
    """[(start_s, end_s, {joint names})]: runs of filled samples longer than min_s on any of
    `joints`, merged across joints where they overlap. end_s is one sample past the last."""
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    runs = []
    for j in joints:
        for s, e in _runs(filled[:, j]):
            if times[e - 1] - times[s] + dt > min_s + 1e-9:
                runs.append((float(times[s]), float(times[e - 1] + dt), NAMES[j]))
    merged: list = []
    for a, b, n in sorted(runs):
        if merged and a <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2].add(n)
        else:
            merged.append([a, b, {n}])
    return [(a, b, names) for a, b, names in merged]


def format_report(times: np.ndarray, res: CleanResult, min_fill: float = 0.5) -> str:
    T = len(times)
    out = [f"{T} samples, {times[-1]:.1f} s", f"stats: {res.stats}", ""]
    head = (f"{'joint':>18} {'swap':>5} {'bone':>5} {'spike':>5} {'ceil':>5} {'BAD':>5} {'lowvis':>6} "
            f"{'nopose':>6} {'FILLED':>6}  filled because bad/lowvis/nopose")
    out.append(head)
    for name, c in joint_table(res):
        out.append(f"{name:>18} {c['swap']:5d} {c['bone']:5d} {c['spike']:5d} {c['ceiling']:5d} {c['bad']:5d} "
                   f"{c['low_vis']:6d} {c['no_pose']:6d} {c['filled']:6d}  "
                   f"{c['filled_bad']}/{c['filled_low_vis']}/{c['filled_no_pose']}")
        if name.startswith("=="):
            out.append("")
    bad, filled = res.checks["bad"], res.filled
    out.append(f"frames with a bad scoring joint: {int(bad[:, SCORING].any(1).sum())}, "
               f"bad only on other joints: {int((bad[:, REST].any(1) & ~bad[:, SCORING].any(1)).sum())}")
    out.append(f"frames with a filled scoring joint: {int(filled[:, SCORING].any(1).sum())}, "
               f"filled only on other joints: {int((filled[:, REST].any(1) & ~filled[:, SCORING].any(1)).sum())}")
    ranges = filled_ranges(times, filled, SCORING, min_fill)
    out += ["", f"scoring joints filled > {min_fill:g} s: {len(ranges)} ranges"]
    for a, b, names in ranges:
        out.append(f"  {a:7.2f}-{b:7.2f} s ({b - a:.2f} s): {', '.join(sorted(names))}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    from .extract import clean_raw  # the same mirror + clean the map gets

    ap = argparse.ArgumentParser(description="Per-joint cleaning report for a song")
    ap.add_argument("song_id")
    ap.add_argument("--raw", type=Path, help="default: data/maps/<song_id>.raw.npz")
    ap.add_argument("--min-fill", type=float, default=0.5, help="list filled ranges longer than this (s)")
    args = ap.parse_args(argv)
    path = args.raw or rawtrack.raw_path(args.song_id)
    if not path.exists():
        print(f"missing {path}; run: python -m mapper.extract ..\\data\\videos\\{args.song_id}.mp4 --save-raw",
              file=sys.stderr)
        return 1
    times, world, vis, _ = rawtrack.load_raw(path)
    print(format_report(times, clean_raw(times, world, vis), args.min_fill))
    return 0


if __name__ == "__main__":
    sys.exit(main())

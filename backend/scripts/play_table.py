"""Print a saved play (data/plays/<song>-<timestamp>.json) as tables: every move with its pose
score, timing and motion factors, best lag and mean angle error per segment, then averages per
segment and per rating, the loss breakdown and the posture/tilt report.

Only prints numbers the play page saved; it computes no scoring features. To re-score a play
with the current scoring code, see frontend/scripts/rescore-play.mjs (`npm run rescore`).

    cd backend
    .\\.venv\\Scripts\\python -m scripts.play_table ..\\data\\plays\\the-greatest-20261128-203105.json
    .\\.venv\\Scripts\\python -m scripts.play_table <file> --worst 20      # only the 20 lowest moves
    .\\.venv\\Scripts\\python -m scripts.play_table <file> --summary       # no per-move rows
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SEGMENTS = [
    ("leftUpperArm", "LUpA"),
    ("leftForearm", "LFoA"),
    ("rightUpperArm", "RUpA"),
    ("rightForearm", "RFoA"),
    ("leftThigh", "LThi"),
    ("leftShin", "LShi"),
    ("rightThigh", "RThi"),
    ("rightShin", "RShi"),
    ("torso", "Tors"),
]
RATINGS = ["PERFECT", "SUPER", "GOOD", "OK", "X"]
POSTURE = [("torso", "Torso"), ("leftThigh", "LThigh"), ("rightThigh", "RThigh"), ("leftShin", "LShin"), ("rightShin", "RShin")]


def _f(x, fmt="{:.1f}", none="-") -> str:
    return none if x is None else fmt.format(x)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _mmss(t: float) -> str:
    tenths = round(t * 10)
    m, rest = divmod(tenths, 600)
    return f"{m}:{rest / 10:04.1f}"


def judged(moves: list[dict]) -> list[dict]:
    """Scored, scorable moves: the ones the averages are over."""
    return [m for m in moves if m.get("status") == "scored" and not m.get("unscorable")]


def segment_means(moves: list[dict]) -> dict[str, float | None]:
    """Mean over moves of each move's mean angle error, per segment."""
    return {s: _mean([(m.get("segmentErrorDeg") or {}).get(s) for m in moves]) for s, _ in SEGMENTS}


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: "  ".join(c.rjust(w) for c, w in zip(r, widths))  # noqa: E731
    return "\n".join([line(header), line(["-" * w for w in widths]), *map(line, rows)])


def move_rows(moves: list[dict]) -> list[list[str]]:
    rows = []
    for m in moves:
        seg = m.get("segmentErrorDeg") or {}
        status = m.get("status")
        rating = m.get("rating") if status == "scored" else status
        if m.get("unscorable"):
            rating = f"{rating}(unsc)"
        rows.append(
            [
                str(m["id"]),
                f"{_mmss(m['start'])}-{_mmss(m['end'])}",
                str(rating),
                _f(m.get("score")),
                _f(m.get("poseScore")),
                _f(m.get("timingFactor"), "{:.2f}"),
                _f(m.get("motionFactor"), "{:.2f}"),
                _f(m.get("bestLagMs"), "{:+.0f}"),
                _f(m.get("judgedLagMs"), "{:+.0f}"),
                *[_f(seg.get(s), "{:.0f}") for s, _ in SEGMENTS],
            ]
        )
    return rows


# lagMs: the lag with the lowest error (pose score); judged: the lag the timing penalty used.
MOVE_HEADER = ["id", "time", "rating", "score", "pose", "timing", "motion", "lagMs", "judged", *[short for _, short in SEGMENTS]]


def format_play(save: dict, worst: int | None = None, summary: bool = False) -> str:
    r = save["results"]
    moves = r["moves"]
    out = [
        f"{save.get('title', save['song_id'])} ({save['song_id']})  {save.get('createdAt', '')}  "
        f"model {save.get('model', '?')}  latency {save.get('latencyMs', r.get('latencyMs'))} ms",
        f"total {r['total']} / 13333   "
        + "  ".join(f"{k} {r['counts'].get(k, 0)}" for k in RATINGS)
        + f"   (scored {r['scoredMoves']}, paused {r['pausedMoves']}, excluded {r['excludedMoves']})",
        "",
    ]

    if not summary:
        shown = moves
        if worst:
            shown = sorted(judged(moves) + [m for m in moves if m.get("unscorable")], key=lambda m: m.get("score") or 0)[:worst]
        out += ["Moves (segment columns: mean angle error, degrees)", _table(MOVE_HEADER, move_rows(shown)), ""]

    j = judged(moves)
    groups = [("all judged moves", j)] + [(k, [m for m in j if m.get("rating") == k]) for k in RATINGS]
    rows = []
    for name, ms in groups:
        if not ms:
            continue
        means = segment_means(ms)
        rows.append(
            [
                name,
                str(len(ms)),
                _f(_mean([m.get("poseScore") for m in ms])),
                _f(_mean([m.get("timingFactor") for m in ms]), "{:.2f}"),
                _f(_mean([m.get("motionFactor") for m in ms]), "{:.2f}"),
                _f(_mean([m.get("bestLagMs") for m in ms]), "{:+.0f}"),
                *[_f(means[s]) for s, _ in SEGMENTS],
            ]
        )
    out += [
        "Mean per segment (degrees), by rating",
        _table(["moves", "n", "pose", "timing", "motion", "lagMs", *[short for _, short in SEGMENTS]], rows),
        "",
    ]

    b = r.get("breakdown")
    if b:
        g = b["groupErrorDeg"]
        out += [
            "Breakdown",
            f"  mean error   arms {_f(g.get('arms'))}  legs {_f(g.get('legs'))}  torso {_f(g.get('torso'))} deg",
            f"  timing       factor {_f(b.get('meanTimingFactor'), '{:.2f}')}  lag {_f(b.get('meanLagMs'), '{:+.0f}')} ms"
            f"  |lag| {_f(b.get('meanAbsLagMs'), '{:.0f}')} ms",
            f"  judged lag   on {_f(b.get('lagJudgedMoves'), '{}')} moves, else 0"
            f"  |judged lag| {_f(b.get('meanAbsJudgedLagMs'), '{:.0f}')} ms",
            f"  motion       factor {_f(b.get('meanMotionFactor'), '{:.2f}')}",
            "  lost most to " + "  ".join(f"{k} {b['biggestLoss'].get(k, 0)}" for k in ["pose", "timing", "motion", "none"]),
            "  points lost  " + "  ".join(f"{k} {_f(b['meanPointsLost'].get(k))}" for k in ["pose", "timing", "motion"]) + " per move",
            f"  unscorable   {b.get('unscorableMoves', 0)} moves",
            "",
        ]

    t = save.get("tilt")
    if t:
        def cell(v):
            return "-" if not v else f"{v['pitchDeg']:+.1f}/{v['rollDeg']:+.1f}"

        names = [
            ("you, countdown", "countdown"),
            ("coach, standing", "coachStanding"),
            ("offset", "countdownOffset"),
            ("you, whole song", "song"),
            ("coach, whole song", "coachSong"),
            ("offset", "songOffset"),
        ]
        rows = [[label, *[cell((t.get(key) or {}).get(s)) for s, _ in POSTURE]] for label, key in names]
        out += [
            "Lean from vertical, pitch(+ forward)/roll degrees",
            _table(["", *[short for _, short in POSTURE]], rows),
            f"  systematic {t.get('systematic')}  looks like camera tilt {t.get('looksLikeCameraTilt')}  (from {t.get('verdictFrom')})"
            f"  countdown frames seen {save.get('countdownFrames', '?')}",
        ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print a saved play results JSON as tables")
    ap.add_argument("file", type=Path)
    ap.add_argument("--worst", type=int, help="only the N lowest-scoring moves")
    ap.add_argument("--summary", action="store_true", help="no per-move rows")
    a = ap.parse_args(argv)
    save = json.loads(a.file.read_text(encoding="utf-8"))
    print(format_play(save, worst=a.worst, summary=a.summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

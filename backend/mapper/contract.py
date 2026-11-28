"""The contract map: backend/tests/fixtures/contract_map.json.

A tiny map built through the REAL pipeline (extract.build_frames: mirror + clean + smooth, and
build.assemble_map + schema.check_map) from a synthetic coach who raises their LEFT arm.
Python tests check it is up to date; Phase 3 TypeScript tests load the same file and check that
a player raising their RIGHT arm matches it and one raising their LEFT arm does not.

    cd backend
    .\\.venv\\Scripts\\python -m mapper.contract       # regenerate after a format change

Raw coach track (MediaPipe world coords, unmirrored: y down, the coach's left on +x):
  0-1 s arms down, 1-2 s the LEFT arm swings out and up, 2-3 s held straight overhead.
After mirroring, the map's RIGHT wrist is the raised one, at -x.
Moves: [0, 1] arms down, [1, 2] raising, [2, 3] arm up (120 BPM, 2 beats per move).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .landmarks import N, NAMES

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "contract_map.json"
FPS = 15.0
DURATION = 3.0
BPM = 120.0
I = {n: i for i, n in enumerate(NAMES)}
ARM = ("elbow", "wrist", "pinky", "index", "thumb")


def standing_pose() -> np.ndarray:
    """Arms hanging down, metres, hip-centred, y down, the subject's left on +x."""
    p = np.zeros((N, 3))
    for side, s in (("left", 1), ("right", -1)):
        p[I[f"{side}_shoulder"]] = [0.18 * s, -0.50, 0]
        p[I[f"{side}_elbow"]] = [0.21 * s, -0.22, 0]
        p[I[f"{side}_wrist"]] = [0.23 * s, 0.03, 0]
        p[I[f"{side}_pinky"]] = [0.24 * s, 0.11, 0.01]
        p[I[f"{side}_index"]] = [0.23 * s, 0.12, -0.01]
        p[I[f"{side}_thumb"]] = [0.21 * s, 0.09, -0.02]
        p[I[f"{side}_hip"]] = [0.10 * s, 0.0, 0]
        p[I[f"{side}_knee"]] = [0.12 * s, 0.42, 0]
        p[I[f"{side}_ankle"]] = [0.13 * s, 0.82, 0]
        p[I[f"{side}_heel"]] = [0.13 * s, 0.87, 0.05]
        p[I[f"{side}_foot_index"]] = [0.14 * s, 0.88, -0.12]
        p[I[f"{side}_eye_inner"]] = [0.02 * s, -0.75, -0.08]
        p[I[f"{side}_eye"]] = [0.035 * s, -0.75, -0.08]
        p[I[f"{side}_eye_outer"]] = [0.05 * s, -0.75, -0.08]
        p[I[f"{side}_ear"]] = [0.08 * s, -0.73, 0]
    p[I["mouth_left"]] = [0.025, -0.68, -0.08]
    p[I["mouth_right"]] = [-0.025, -0.68, -0.08]
    p[I["nose"]] = [0, -0.72, -0.1]
    return p


def raise_angle(t: float) -> float:
    """Left-arm rotation about the shoulder (radians, toward +x then up): 0 -> pi, smooth."""
    u = np.clip(t - 1.0, 0.0, 1.0)
    return float(np.pi * (1 - np.cos(np.pi * u)) / 2)


def raw_coach_track() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, world, vis) of the synthetic coach, BEFORE mirroring (as MediaPipe gives it)."""
    times = np.arange(int(DURATION * FPS)) / FPS
    base = standing_pose()
    sh = base[I["left_shoulder"]]
    world = np.repeat(base[None], len(times), axis=0)
    for k, t in enumerate(times):
        a = raise_angle(t)
        # rotate in the x-y plane; positive a moves the hanging arm toward +x (out to the side) then up
        rot = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        for j in ARM:
            world[k, I[f"left_{j}"]] = sh + rot @ (base[I[f"left_{j}"]] - sh)
    vis = np.full((len(times), N), 0.95)
    return times, world, vis


def build_contract_map() -> dict:
    from .build import assemble_map
    from .extract import build_frames, poses_dict
    from .moves import even_beats, make_moves

    times, world, vis = raw_coach_track()
    frames, stats = build_frames(times, world, vis, FPS)
    poses = poses_dict("contract", "contract.mp4", "synthetic", None, FPS, DURATION, frames, stats, [])
    beats = even_beats(BPM, 0.0, DURATION)
    moves = make_moves(beats, DURATION, {}, 2)
    return assemble_map("contract", poses, BPM, beats, moves,
                        {"title": "Contract: coach raises LEFT arm", "artist": None})


def contract_text() -> str:
    from .schema import check_map

    return check_map(build_contract_map()) + "\n"


def main() -> int:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(contract_text(), encoding="utf-8", newline="\n")
    print(f"wrote {FIXTURE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

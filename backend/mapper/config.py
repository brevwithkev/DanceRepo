"""Tunable numbers for the mapping pipeline (Phase 2A). Change them here, not inline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "videos" / "raw"
VIDEOS_DIR = DATA_DIR / "videos"
MAPS_DIR = DATA_DIR / "maps"
PICK_DIR = DATA_DIR / "pick"
MODELS_DIR = ROOT / "models"

# normalize.py
MAX_HEIGHT = 1080
MAX_FPS = 60.0
DEFAULT_FPS = 30.0  # used only when ffprobe cannot read the source frame rate

# extract.py
SAMPLE_FPS = 15.0
POSE_HEIGHT = 720  # sampled frames taller than this are downscaled before pose
NUM_POSES = 3


@dataclass(frozen=True)
class TrackConfig:
    """Coach selection and following (mapper/coach.py)."""

    # Coach score = box area * (1 - center_weight * distance_from_center), distance in [0, 1].
    center_weight: float = 0.6
    # Max hip-center movement while following, in frame widths per second.
    max_hip_speed: float = 2.0
    # Never accept a match further than this (frame widths), however long the coach was lost.
    max_hip_jump: float = 0.3
    # Lost for longer than this: re-acquire by largest + most central.
    reacquire_after_s: float = 0.5


@dataclass(frozen=True)
class CleanConfig:
    """Track cleaning (mapper/clean.py)."""

    # a. L/R swap repair: metres of "jump" charged per frame a pair is left swapped. A swap is
    #    repaired only when it removes more jump than this costs, so with jump-in + jump-out of
    #    ~0.8 m (hips), swaps up to ~25 samples get repaired, and normal motion never swaps.
    swap_penalty: float = 0.03
    # b. Sanity check
    bone_tolerance: float = 0.30  # bone more than 30% off its song median marks both joints bad
    # Motion check. Real dance moves reach 8-9 m/s at the wrist, so speed alone is only a hard
    # ceiling for impossible values; wrong poses are caught by the spike test instead.
    max_joint_speed: float = 15.0  # m/s in hip-centred world coords: hard ceiling
    spike_max_len: int = 2  # samples: a spike is 1-2 samples that jump away and come back
    # 0.25 m, not less: at 15 fps a real 130 ms arm accent (~0.2 m out and back, 3 m/s) looks like a
    # 1-sample spike. On the Good Feeling clip, 0.15 m flagged 10 such high-visibility left-wrist samples.
    spike_min_dist: float = 0.25  # m: smallest deviation from the neighbours' prediction that counts
    spike_ratio: float = 0.5  # deviation must exceed this times how much the neighbours move
    good_vis: float = 0.5  # joints at or above this visibility count as trustworthy
    # c. Gap filling
    max_fill_s: float = 0.7
    filled_vis: float = 0.4
    bad_vis: float = 0.0  # bad joints that are NOT filled get this visibility
    # Smoothing (Savitzky-Golay, zero phase)
    smooth_window_s: float = 0.35
    smooth_polyorder: int = 2

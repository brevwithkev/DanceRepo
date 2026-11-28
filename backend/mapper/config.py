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

    # a. L/R swap repair: metres of "jump" charged per pair per frame a group is left flipped.
    #    A flip must also leave its frames with fewer bad joints (see clean.repair_swaps).
    swap_penalty: float = 0.03
    # b. Sanity check
    bone_tolerance: float = 0.30  # bone more than 30% LONGER than its song median (short is never bad)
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


# build.py / moves.py (Phase 2B)
DEBUG_DIR = DATA_DIR / "debug"
AUDIO_SR = 22050  # beat tracking sample rate
BEATS_PER_MOVE = 2
POPUP_DELAY_S = 0.3  # a rating popup appears this long after its move ends
MAX_MAP_BYTES = 5_000_000
# With --bpm, beat_track still aligns beats to onsets. If it finds fewer than this fraction of the
# beats the tempo implies (silent or beatless audio), use an even grid at that tempo instead.
MIN_BEAT_COVERAGE = 0.5


@dataclass(frozen=True)
class PopupConfig:
    """Rating popup detection in a screen region (moves.detect_popups)."""

    baseline_s: float = 3.0  # rolling-median window for the region's background brightness
    bright_k: float = 4.0  # brightness rise must exceed this many robust std devs of the signal...
    bright_min: float = 12.0  # ...and at least this many gray levels (0-255)
    diff_k: float = 4.0  # frame difference must exceed median + this many robust std devs...
    diff_min: float = 6.0  # ...and at least this many gray levels
    min_gap_s: float = 0.5  # two popups closer than this are one popup
    max_move_s: float = 4.0  # a popup move starts at the previous popup's move end if it is this close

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
# Scene-cut detection (tells the coach tracker the coach may have jumped; see TrackConfig).
CUT_SIZE = (64, 36)  # sampled frames are shrunk to this (grayscale) for cut detection
# Mean absolute grayscale difference (0-255) between consecutive 15 fps samples that counts as a
# cut. Good Feeling 215-235 s real cuts/zooms: 12-25. It cannot be told apart from effects by this
# measure (The Greatest's PERFECT-popup + coach flashes reach 11-19, Maps' moving backgrounds give
# 600+ samples over 12), so a cut only lets the tracker re-pick when nobody is within the hip-jump
# limits; a false cut then changes nothing.
CUT_DIFF = 12.0
# --tracker: "new" = single-person rule + re-pick on scene cuts (default); "old" = before them,
# kept only so mapper.compare_detect can compare.
TRACKERS = ("new", "old")
TEST_DIR = DATA_DIR / "test"  # --from/--to extractions go here, never over data/maps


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
    # Exactly one detected person of plausible coach size: accept them however far the hip moved
    # (camera cuts and zooms). Plausible = box at least single_min_height frame heights tall and
    # within single_size_ratio of the last match's height (on-screen pictograms are ~0.1-0.15).
    single_person_any_jump: bool = True
    single_min_height: float = 0.2
    single_size_ratio: float = 2.5
    # ...but only in a solo scene: no second plausible-size person seen for this long. Otherwise a
    # backup dancer would be taken whenever the coach is missed for a moment.
    single_solo_s: float = 2.0
    # After a detected scene cut, if nobody is within the jump limits, re-pick by size + centre.
    repick_on_cut: bool = True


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
    # After an impossible step, at most this many samples are blamed before a consistent run
    # (ceiling_confirm samples, plausible bones, below the ceiling between them) may start fresh.
    # Before: everything stayed bad until the joint came back or max_fill_s passed, so one rough
    # frame after a camera cut held up to 0.7 s of good frames bad.
    ceiling_max_run: int = 3
    ceiling_confirm: int = 3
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
    """Rating popup detection in a screen region (moves.detect_popups).

    Tuned on three gameplay recordings (results-screen move counts in brackets):
    The Greatest JD2017 118/118, Good Feeling JD4 288/291, Maps JD2015 152/151.
    """

    # A popup appears with a burst: mean brightness jumps within a few frames.
    rise_window_s: float = 0.07
    rise_min: float = 18.0  # dim "GOOD" popups rise 24-31 gray levels
    diff_window_s: float = 0.035  # a frame-difference spike must be within this of the rise...
    diff_min: float = 6.0  # ...and at least this big (mean abs difference, gray levels)
    peak_window_s: float = 0.1  # the popup's peak brightness is taken over this long after the jump
    pre_from_s: float = 0.2  # "before" level = median brightness from this long before the jump...
    pre_to_s: float = 0.04  # ...to this long before it
    nms_s: float = 0.3  # one popup animation = one onset (the strongest rise within this window)
    # Star-earned bursts decorate a popup 0.47-0.63 s after it, with < 0.4x its rise and a lower
    # peak; real one-beat popups 0.45 s apart rise >= 0.55x and peak about as high.
    follow_s: float = 0.7
    follow_rise_ratio: float = 0.5
    follow_peak_ratio: float = 0.8
    # Fade-ins keep brightening after the jump; popups peak within ~0.1 s.
    late_from_s: float = 0.15
    late_to_s: float = 0.4
    late_margin_s: float = 0.05  # the late window stops this long before the next popup
    late_ratio: float = 0.5
    max_move_s: float = 4.0  # a popup move starts at the previous popup's move end if it is this close
    # A popup's rise peaks up to rise_window_s late; the onset is the first frame of the jump
    # that reaches this fraction of the rise.
    onset_fraction: float = 0.25
    count_tolerance: float = 0.03  # warn when found and expected move counts differ by more

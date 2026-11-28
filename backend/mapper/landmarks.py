"""MediaPipe Pose 33-landmark names, left/right pairs and bones (no MediaPipe import needed)."""

from __future__ import annotations

NAMES = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]
N = len(NAMES)
assert N == 33

# Every left/right pair as (left index, right index).
LR_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]

# Index permutation that swaps every left/right pair (nose maps to itself).
SWAP_PERM = list(range(N))
for _l, _r in LR_PAIRS:
    SWAP_PERM[_l], SWAP_PERM[_r] = _r, _l

LEFT_HIP, RIGHT_HIP = 23, 24

# Skeleton bones (without the face).
BONES = [
    (11, 12), (23, 24), (11, 23), (12, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
]

# Bones the sanity check judges: torso and limbs. Hand (3-11 cm) and foot (4-13 cm) segments
# are left out: on real coach video MediaPipe's noise alone puts 25-45% of their samples more
# than 30% off the median, which would mark the wrists and ankles bad most of the song.
# Hand and foot points are still covered by the speed check.
SANITY_BONES = [
    (11, 12), (23, 24), (11, 23), (12, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

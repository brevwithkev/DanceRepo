"""Clean and smooth the (already mirrored) coach track. Pure numpy functions, no I/O.

Order: b. sanity check (bone + spike + ceiling) on the raw track, a. L/R swap repair (a whole
limb chain or the whole body, accepted only if the swapped frames have fewer bad joints), the
sanity check again on the repaired track, c. gap filling, then smoothing. The swap repair runs
after the checks because it is judged by them (revised after the full Maps run).

Arrays: times (T,) seconds, world (T, 33, 3) metres with NaN where no pose was found,
vis (T, 33) in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from .config import CleanConfig
from .landmarks import LR_PAIRS, SANITY_BONES

# Pair groups the swap repair may flip. A swap must flip a whole chain or the whole body;
# a lone wrist "swap" is a wrong pose, not a left/right mix-up.
ARM_PAIRS = [k for k, (l, _) in enumerate(LR_PAIRS) if 11 <= l <= 22]  # shoulder..hand
LEG_PAIRS = [k for k, (l, _) in enumerate(LR_PAIRS) if l >= 23]  # hip..foot
BODY_PAIRS = list(range(len(LR_PAIRS)))  # everything, face included
SWAP_GROUPS = (("body", BODY_PAIRS), ("arms", ARM_PAIRS), ("legs", LEG_PAIRS))

# Distal end of each limb bone (blamed when both ends' other bones look fine).
DISTAL = {(11, 13): 13, (13, 15): 15, (12, 14): 14, (14, 16): 16,
          (23, 25): 25, (25, 27): 27, (24, 26): 26, (26, 28): 28}


@dataclass
class CleanResult:
    world: np.ndarray  # (T, 33, 3), all finite
    vis: np.ndarray  # (T, 33)
    filled: np.ndarray  # (T, 33) bool: interpolated joints
    usable: np.ndarray  # (T, 33) bool: real or filled positions (smoothing runs over these)
    stats: dict
    # (T, 33) bool masks on the repaired track: "swapped", "bone", "spike", "ceiling", "bad",
    # "low_vis", "no_pose" (used by mapper.report)
    checks: dict


def _finite(world: np.ndarray) -> np.ndarray:
    return np.isfinite(world).all(axis=-1)


# --- a. L/R swap repair -------------------------------------------------------------------


def _swap_pairs(world: np.ndarray, rows, pair_ks) -> np.ndarray:
    """Copy of world with the given pairs swapped on the given rows."""
    out = np.array(world, copy=True)
    for k in pair_ks:
        l, r = LR_PAIRS[k]
        out[rows, l], out[rows, r] = world[rows, r], world[rows, l]
    return out


def _group_viterbi(world: np.ndarray, pair_ks, penalty: float) -> np.ndarray:
    """(T,) bool: frames where flipping the whole group gives the smallest total jump.

    2-state Viterbi over frames where every joint of the group is finite: the cost is the total
    jump between consecutive frames plus `penalty` metres for every frame left flipped, so one
    garbage frame cannot flip the rest of the song.
    """
    T = world.shape[0]
    joints_l = [LR_PAIRS[k][0] for k in pair_ks]
    joints_r = [LR_PAIRS[k][1] for k in pair_ks]
    fin = _finite(world)
    rows = np.flatnonzero(fin[:, joints_l + joints_r].all(axis=1))
    flip = np.zeros(T, dtype=bool)
    if rows.size < 2:
        return flip
    a, b = world[rows][:, joints_l], world[rows][:, joints_r]

    def norm(x):
        return np.linalg.norm(x, axis=-1).sum(axis=-1)

    same = norm(a[1:] - a[:-1]) + norm(b[1:] - b[:-1])
    cross = norm(a[1:] - b[:-1]) + norm(b[1:] - a[:-1])
    n = rows.size
    cost = np.array([0.0, penalty])
    back = np.zeros((n, 2), dtype=np.int8)
    for i in range(1, n):
        c0 = (cost[0] + same[i - 1], cost[1] + cross[i - 1])
        c1 = (cost[0] + cross[i - 1], cost[1] + same[i - 1])
        back[i] = (int(c0[1] < c0[0]), int(c1[1] < c1[0]))
        cost = np.array([min(c0), min(c1) + penalty])
    state = np.zeros(n, dtype=np.int8)
    state[-1] = int(cost[1] < cost[0])
    for i in range(n - 1, 0, -1):
        state[i - 1] = back[i, state[i]]
    flip[rows[state == 1]] = True
    return flip


def _jump(world: np.ndarray) -> float:
    """Total movement between consecutive frames, all joints (NaN steps ignored)."""
    return float(np.nansum(np.linalg.norm(np.diff(world, axis=0), axis=-1)))


def check_bad(times: np.ndarray, world: np.ndarray, medians: dict,
              cfg: CleanConfig = CleanConfig()) -> dict:
    """Run the bad-joint checks. Returns {"bone", "spike", "ceiling", "bad"} (T, 33) masks."""
    bone = bone_check(world, None, cfg, medians=medians)
    ceiling = ceiling_check(times, world, cfg, bone_bad=bone)
    spike = spike_check(times, world, cfg, known_bad=ceiling)
    return {"bone": bone, "spike": spike, "ceiling": ceiling, "bad": bone | spike | ceiling}


def repair_swaps(times: np.ndarray, world: np.ndarray, cfg: CleanConfig = CleanConfig(),
                 medians: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Flip back whole-chain or whole-body left/right swaps, judged by the bad-joint checks.

    For each group (whole body, then both arm chains shoulder..hand, then both leg chains
    hip..foot) a Viterbi pass proposes runs of frames to flip. A run is accepted only if, after
    flipping, its frames have FEWER bad joints (bone + spike + ceiling checks, evaluated with a
    few frames of context) than before. Partial swaps (e.g. only the wrists) are never applied.

    Returns (repaired world, swapped (T, n_pairs) bool).
    """
    times = np.asarray(times, dtype=float)
    out = np.array(world, dtype=float, copy=True)
    T = out.shape[0]
    swapped = np.zeros((T, len(LR_PAIRS)), dtype=bool)
    if medians is None:
        medians = bone_medians(out, None, cfg)
    ctx = cfg.spike_max_len + 2
    for name, pair_ks in SWAP_GROUPS:
        flip = _group_viterbi(out, pair_ks, cfg.swap_penalty * len(pair_ks))
        # A run proposed for the whole body may really be only the arms or only the legs:
        # try each and keep the one with the fewest bad joints (ties: smallest total jump).
        options = [BODY_PAIRS, ARM_PAIRS, LEG_PAIRS] if name == "body" else [pair_ks]
        for s0, e0 in _runs(flip):
            lo, hi = max(0, s0 - ctx), min(T, e0 + ctx)
            run = slice(s0 - lo, e0 - lo)
            before = check_bad(times[lo:hi], out[lo:hi], medians, cfg)["bad"][run].sum()
            best = None
            for ks in options:
                cand = _swap_pairs(out[lo:hi], np.arange(s0 - lo, e0 - lo), ks)
                after = check_bad(times[lo:hi], cand, medians, cfg)["bad"][run].sum()
                key = (after, _jump(cand))
                if best is None or key < best[0]:
                    best = (key, ks, cand)
            if best[0][0] < before:
                out[lo:hi] = best[2]
                swapped[s0:e0, best[1]] ^= True
    return out, swapped


def apply_pair_swaps(vis: np.ndarray, swapped: np.ndarray) -> np.ndarray:
    """Apply the same pair swaps to visibility."""
    out = np.array(vis, dtype=float, copy=True)
    for k, (l, r) in enumerate(LR_PAIRS):
        rows = swapped[:, k]
        out[rows, l], out[rows, r] = vis[rows, r], vis[rows, l]
    return out


# --- b. Sanity check ----------------------------------------------------------------------


def bone_medians(world: np.ndarray, vis: np.ndarray | None, cfg: CleanConfig = CleanConfig()) -> dict:
    """Median length of each bone over frames where both ends are finite and visible."""
    fin = _finite(world)
    good = fin if vis is None else fin & (vis >= cfg.good_vis)
    med = {}
    for a, b in SANITY_BONES:
        rows = good[:, a] & good[:, b]
        if rows.any():
            med[(a, b)] = float(np.median(np.linalg.norm(world[rows, a] - world[rows, b], axis=-1)))
    return med


def bone_check(world: np.ndarray, vis: np.ndarray | None, cfg: CleanConfig = CleanConfig(),
               medians: dict | None = None) -> np.ndarray:
    """(T, 33) bool: joints blamed for a bone more than bone_tolerance LONGER than its median.

    Too-short bones are never flagged: MediaPipe underestimates depth, so a limb pointing at
    the camera comes out short in 3D (on Maps, 3D length fell to 0.4-0.7x when the on-screen
    length was under 0.4x).

    Only the wrong end is blamed. An end whose OTHER sanity bones are fine is kept, so:
      - one end fine, the other not -> flag the other (e.g. upper arm and forearm both long ->
        the elbow, not the shoulder or wrist);
      - both ends fine -> flag the distal end of a limb bone (stretched forearm -> wrist), or
        both ends of a torso bone;
      - neither end fine -> flag both.
    """
    fin = _finite(world)
    T, J = fin.shape
    bad = np.zeros((T, J), dtype=bool)
    if medians is None:
        medians = bone_medians(world, vis, cfg)
    long_ = {}
    for (a, b), m in medians.items():
        if m <= 1e-6:
            continue
        rows = fin[:, a] & fin[:, b]
        length = np.linalg.norm(np.where(rows[:, None], world[:, a] - world[:, b], 0.0), axis=-1)
        long_[(a, b)] = rows & (length > m * (1.0 + cfg.bone_tolerance))

    def others_bad(j, bone):
        out = np.zeros(T, dtype=bool)
        for other, lg in long_.items():
            if other != bone and j in other:
                out |= lg
        return out

    for bone, lg in long_.items():
        if not lg.any():
            continue
        a, b = bone
        a_ok, b_ok = ~others_bad(a, bone), ~others_bad(b, bone)
        both_ok = lg & a_ok & b_ok
        neither = lg & ~a_ok & ~b_ok
        flag_a = (lg & b_ok & ~a_ok) | neither
        flag_b = (lg & a_ok & ~b_ok) | neither
        distal = DISTAL.get(bone)
        if distal is None:
            flag_a |= both_ok
            flag_b |= both_ok
        elif distal == a:
            flag_a |= both_ok
        else:
            flag_b |= both_ok
        bad[flag_a, a] = True
        bad[flag_b, b] = True
    return bad


def spike_check(times: np.ndarray, world: np.ndarray, cfg: CleanConfig = CleanConfig(),
                known_bad: np.ndarray | None = None) -> np.ndarray:
    """(T, 33) bool: 1..spike_max_len samples that jump away from their neighbours and come back.

    For a run t..t+k-1, the neighbours t-2, t-1 (before) and t+k, t+k+1 (after) predict the run
    by linear interpolation in time between t-1 and t+k. The run is a spike when EVERY sample in
    it is at least d from that prediction, with d >= spike_min_dist AND large compared with how
    much the neighbours themselves move:

        d > spike_ratio * (|p[t+k] - p[t-1]| + |p[t-1] - p[t-2]| + |p[t+k+1] - p[t+k]|)

    A fast continuous move (any speed) moves the neighbours a lot and the sample lies near the
    chord, so it passes. A static or slow joint with one wild sample does not. Candidates are
    accepted strongest first, and a candidate whose neighbour window touches an accepted spike
    is dropped, so the good frames next to a spike are never blamed for it. Neighbours must be
    good: finite and not in known_bad (e.g. the ceiling check's flags).
    """
    times = np.asarray(times, dtype=float)
    T, J = world.shape[:2]
    bad = np.zeros((T, J), dtype=bool)
    fin = _finite(world)
    if known_bad is not None:
        good = fin & ~known_bad
    else:
        good = fin
    norm = lambda x: np.linalg.norm(x, axis=-1)  # noqa: E731
    for j in range(J):
        p = world[:, j]
        cands = []  # (score, start, k)
        for k in range(1, cfg.spike_max_len + 1):
            n = T - k - 3  # starts t = 2 .. T-k-2
            if n <= 0:
                continue
            t = np.arange(2, 2 + n)
            a, b = t - 1, t + k  # last neighbour before, first after
            win = np.ones(n, dtype=bool)
            for off in range(-2, k + 2):
                win &= (fin if 0 <= off < k else good)[t + off, j]
            pa, pb = p[a], p[b]
            dev = np.full(n, np.inf)
            for i in range(k):
                w = ((times[t + i] - times[a]) / (times[b] - times[a]))[:, None]
                dev = np.minimum(dev, norm(p[t + i] - ((1 - w) * pa + w * pb)))
            motion = norm(pb - pa) + norm(pa - p[a - 1]) + norm(p[b + 1] - pb)
            with np.errstate(invalid="ignore"):
                hit = win & (dev >= cfg.spike_min_dist) & (dev > cfg.spike_ratio * motion)
            for i in np.flatnonzero(hit):
                cands.append((dev[i] / (motion[i] + 1e-9), int(t[i]), k))
        for _, s0, k in sorted(cands, reverse=True):
            if bad[s0 - 2:s0 + k + 2, j].any():
                continue
            bad[s0:s0 + k, j] = True
    return bad


def _new_run(times: np.ndarray, p: np.ndarray, ok: np.ndarray, k: int, n: int, speed: float) -> bool:
    """Samples k..k+n-1 of one joint (p (T, 3)) are all `ok` and every step between them is
    below `speed`: they can start a new good run."""
    if k + n > len(p) or not ok[k:k + n].all():
        return False
    steps = np.linalg.norm(np.diff(p[k:k + n], axis=0), axis=-1)
    return bool((steps <= speed * np.diff(times[k:k + n]) + 1e-9).all())


def ceiling_check(times: np.ndarray, world: np.ndarray, cfg: CleanConfig = CleanConfig(),
                  bone_bad: np.ndarray | None = None) -> np.ndarray:
    """(T, 33) bool: impossible values, a step faster than max_joint_speed (hard ceiling).

    An impossible step from the previous sample starts an excursion, and its first sample is bad.
    The excursion ends (and that sample is good again) when the joint is
      - back near its last good position (closer to it than to the excursion), or
      - after at most ceiling_max_run bad samples, at a sample that starts a consistent run:
        it and the next ceiling_confirm - 1 samples are present, not blamed by the bone check
        (`bone_bad`), and move slower than max_joint_speed between each other. So one rough
        frame (e.g. right after a camera cut) is blamed by itself instead of holding the good
        frames after it bad, or
      - max_fill_s after the last good sample: the new position is accepted.
    A garbage stretch that keeps jumping (or has implausible bones) stays bad as before.
    """
    times = np.asarray(times, dtype=float)
    T, J = world.shape[:2]
    bad = np.zeros((T, J), dtype=bool)
    fin = _finite(world)
    plausible = fin if bone_bad is None else fin & ~bone_bad
    for j in range(J):
        idx = np.flatnonzero(fin[:, j])  # only present samples take part
        p, ts, ok = world[idx, j], times[idx], plausible[idx, j]
        anchor = anchor_t = None
        excursion, run = False, 0
        for k in range(len(idx)):
            now = ts[k]
            if anchor is None:
                anchor, anchor_t = p[k], now
                continue
            prev, prev_t = p[k - 1], ts[k - 1]
            accept = True
            if excursion:
                d_anchor = np.linalg.norm(p[k] - anchor)
                back = d_anchor <= cfg.max_joint_speed * (now - prev_t) or d_anchor < np.linalg.norm(p[k] - prev)
                fresh = run <= cfg.ceiling_max_run and _new_run(ts, p, ok, k, cfg.ceiling_confirm,
                                                                 cfg.max_joint_speed)
                if back or fresh or now - anchor_t > cfg.max_fill_s:
                    excursion = False
                else:
                    accept = False
            elif np.linalg.norm(p[k] - prev) > cfg.max_joint_speed * (now - prev_t):
                excursion, run = True, 0
                accept = False
            if accept:
                anchor, anchor_t = p[k], now
            else:
                bad[idx[k], j] = True
                run += 1
    return bad


def speed_check(times: np.ndarray, world: np.ndarray, cfg: CleanConfig = CleanConfig()) -> np.ndarray:
    """(T, 33) bool: the motion part of the sanity check = spike test | hard speed ceiling."""
    ceiling = ceiling_check(times, world, cfg)
    return spike_check(times, world, cfg, known_bad=ceiling) | ceiling


# --- c. Gap filling -----------------------------------------------------------------------


def _runs(mask: np.ndarray):
    """Yield (start, end_exclusive) for each run of True in a 1-D bool array."""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return zip(idx[::2], idx[1::2])


def fill_gaps(times: np.ndarray, world: np.ndarray, vis: np.ndarray, bad: np.ndarray,
              cfg: CleanConfig = CleanConfig()):
    """Interpolate short gaps; leave long gaps low-visibility.

    Returns (world, vis, filled, usable). Positions with no data at all are held from the
    nearest finite sample (or 0) with visibility 0 so the output is finite; they are not usable.
    """
    world = np.array(world, dtype=float, copy=True)
    vis = np.array(vis, dtype=float, copy=True)
    T, J = vis.shape
    fin = _finite(world)
    invalid = ~fin | bad | (vis < cfg.good_vis)
    filled = np.zeros((T, J), dtype=bool)
    usable = fin & ~bad
    dt = float(np.median(np.diff(times))) if T > 1 else 0.0
    for j in range(J):
        for s, e in _runs(invalid[:, j]):
            span = times[e - 1] - times[s] + dt
            if s > 0 and e < T and span <= cfg.max_fill_s + 1e-6:
                t0, t1 = times[s - 1], times[e]
                w = ((times[s:e] - t0) / (t1 - t0))[:, None]
                world[s:e, j] = (1 - w) * world[s - 1, j] + w * world[e, j]
                vis[s:e, j] = cfg.filled_vis
                filled[s:e, j] = True
                usable[s:e, j] = True
        # Long gaps: never invent poses.
        long_bad = bad[:, j] & ~filled[:, j]
        vis[long_bad, j] = np.minimum(vis[long_bad, j], cfg.bad_vis)
        missing = ~np.isfinite(world[:, j]).all(axis=-1)
        if missing.any():
            vis[missing, j] = 0.0
            have = np.flatnonzero(~missing)
            if have.size == 0:
                world[:, j] = 0.0
            else:
                nearest = have[np.clip(np.searchsorted(have, np.flatnonzero(missing)), 0, have.size - 1)]
                world[missing, j] = world[nearest, j]
    return world, vis, filled, usable


def clean_track(times: np.ndarray, world: np.ndarray, vis: np.ndarray,
                cfg: CleanConfig = CleanConfig()) -> CleanResult:
    """Checks -> swap repair (judged by the checks) -> checks again -> gap filling. Input mirrored."""
    times = np.asarray(times, dtype=float)
    world = np.asarray(world, dtype=float)
    vis = np.nan_to_num(np.asarray(vis, dtype=float), nan=0.0)
    no_pose_frames = ~_finite(world).any(axis=1)

    medians = bone_medians(world, vis, cfg)
    world, swapped = repair_swaps(times, world, cfg, medians)
    vis = apply_pair_swaps(vis, swapped)
    checks = check_bad(times, world, medians, cfg)
    bad = checks["bad"]
    fin = _finite(world)
    checks["low_vis"] = fin & (vis < cfg.good_vis)
    checks["no_pose"] = ~fin
    sw_j = np.zeros_like(bad)
    for k, (l, r) in enumerate(LR_PAIRS):
        sw_j[:, l] |= swapped[:, k]
        sw_j[:, r] |= swapped[:, k]
    checks["swapped"] = sw_j
    world, vis, filled, usable = fill_gaps(times, world, vis, bad, cfg)

    stats = {
        "swap_frames": int(swapped.any(axis=1).sum()),
        "swapped_pairs": int(swapped.sum()),
        "bad_joints": int(bad.sum()),
        "bad_frames": int(bad.any(axis=1).sum()),
        "bone_bad": int(checks["bone"].sum()),
        "spike_bad": int(checks["spike"].sum()),
        "ceiling_bad": int(checks["ceiling"].sum()),
        "low_vis_joints": int(checks["low_vis"].sum()),
        "filled_joints": int(filled.sum()),
        "filled_frames": int(filled.any(axis=1).sum()),
        "no_pose_frames": int(no_pose_frames.sum()),
    }
    return CleanResult(world, vis, filled, usable, stats, checks)


# --- Smoothing ----------------------------------------------------------------------------


def smooth_window(fps: float, cfg: CleanConfig = CleanConfig()) -> int:
    """Odd Savitzky-Golay window in samples for this sample rate."""
    n = max(cfg.smooth_polyorder + 2, int(round(cfg.smooth_window_s * fps)))
    return n if n % 2 == 1 else n + 1


def smooth_track(world: np.ndarray, usable: np.ndarray, fps: float,
                 cfg: CleanConfig = CleanConfig()) -> np.ndarray:
    """Zero-phase Savitzky-Golay over time, per joint, within runs of usable samples only."""
    out = np.array(world, dtype=float, copy=True)
    win = smooth_window(fps, cfg)
    for j in range(out.shape[1]):
        for s, e in _runs(usable[:, j]):
            if e - s >= win:
                out[s:e, j] = savgol_filter(out[s:e, j], win, cfg.smooth_polyorder, axis=0)
    return out

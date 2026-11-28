"""Clean and smooth the (already mirrored) coach track. Pure numpy functions, no I/O.

Order (PLAN.md Phase 2A): a. L/R swap repair, b. sanity check, c. gap filling, then smoothing.

Arrays: times (T,) seconds, world (T, 33, 3) metres with NaN where no pose was found,
vis (T, 33) in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from .config import CleanConfig
from .landmarks import LR_PAIRS, SANITY_BONES


@dataclass
class CleanResult:
    world: np.ndarray  # (T, 33, 3), all finite
    vis: np.ndarray  # (T, 33)
    filled: np.ndarray  # (T, 33) bool: interpolated joints
    usable: np.ndarray  # (T, 33) bool: real or filled positions (smoothing runs over these)
    stats: dict


def _finite(world: np.ndarray) -> np.ndarray:
    return np.isfinite(world).all(axis=-1)


# --- a. L/R swap repair -------------------------------------------------------------------


def repair_swaps(world: np.ndarray, cfg: CleanConfig = CleanConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Swap a left/right pair back where the swapped version matches the neighbouring frames much better.

    Per pair, choose for every frame "as detected" or "swapped" so that the total jump
    between consecutive frames, plus swap_penalty metres for every frame left swapped, is
    smallest (2-state Viterbi). A short swap is repaired because repairing it removes two large
    jumps; one garbage frame cannot flip the rest of the song, because staying swapped costs
    swap_penalty on every frame. Frames where the pair is missing are skipped.

    Returns (repaired world, swapped (T, n_pairs) bool).
    """
    out = np.array(world, dtype=float, copy=True)
    T = out.shape[0]
    swapped = np.zeros((T, len(LR_PAIRS)), dtype=bool)
    fin = _finite(out)
    for k, (l, r) in enumerate(LR_PAIRS):
        rows = np.flatnonzero(fin[:, l] & fin[:, r])
        if rows.size < 2:
            continue
        a, b = out[rows, l], out[rows, r]
        # step[s_prev, s_cur, i]: jump from frame i-1 (state s_prev) to frame i (state s_cur)
        same = np.linalg.norm(a[1:] - a[:-1], axis=-1) + np.linalg.norm(b[1:] - b[:-1], axis=-1)
        cross = np.linalg.norm(a[1:] - b[:-1], axis=-1) + np.linalg.norm(b[1:] - a[:-1], axis=-1)
        n = rows.size
        cost = np.array([0.0, cfg.swap_penalty])
        back = np.zeros((n, 2), dtype=np.int8)
        for i in range(1, n):
            # to state 0: from 0 (same) or from 1 (cross); to state 1: from 0 (cross) or 1 (same)
            c0 = (cost[0] + same[i - 1], cost[1] + cross[i - 1])
            c1 = (cost[0] + cross[i - 1], cost[1] + same[i - 1])
            back[i] = (int(c0[1] < c0[0]), int(c1[1] < c1[0]))
            cost = np.array([min(c0), min(c1) + cfg.swap_penalty])
        state = np.zeros(n, dtype=np.int8)
        state[-1] = int(cost[1] < cost[0])
        for i in range(n - 1, 0, -1):
            state[i - 1] = back[i, state[i]]
        sw_rows = rows[state == 1]
        out[sw_rows, l], out[sw_rows, r] = world[sw_rows, r], world[sw_rows, l]
        swapped[sw_rows, k] = True
    return out, swapped


def apply_pair_swaps(vis: np.ndarray, swapped: np.ndarray) -> np.ndarray:
    """Apply the same pair swaps to visibility."""
    out = np.array(vis, dtype=float, copy=True)
    for k, (l, r) in enumerate(LR_PAIRS):
        rows = swapped[:, k]
        out[rows, l], out[rows, r] = vis[rows, r], vis[rows, l]
    return out


# --- b. Sanity check ----------------------------------------------------------------------


def bone_medians(world: np.ndarray, vis: np.ndarray, cfg: CleanConfig = CleanConfig()) -> dict:
    """Median length of each bone over frames where both ends are finite and visible."""
    fin = _finite(world)
    good = fin & (vis >= cfg.good_vis)
    med = {}
    for a, b in SANITY_BONES:
        rows = good[:, a] & good[:, b]
        if rows.any():
            med[(a, b)] = float(np.median(np.linalg.norm(world[rows, a] - world[rows, b], axis=-1)))
    return med


def bone_check(world: np.ndarray, vis: np.ndarray, cfg: CleanConfig = CleanConfig()) -> np.ndarray:
    """(T, 33) bool: joint touches a bone more than bone_tolerance off its median length."""
    fin = _finite(world)
    bad = np.zeros(fin.shape, dtype=bool)
    for (a, b), m in bone_medians(world, vis, cfg).items():
        if m <= 1e-6:
            continue
        rows = fin[:, a] & fin[:, b]
        length = np.linalg.norm(world[:, a] - world[:, b], axis=-1)
        off = rows & (np.abs(np.where(rows, length, m) / m - 1.0) > cfg.bone_tolerance)
        bad[off, a] = True
        bad[off, b] = True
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


def ceiling_check(times: np.ndarray, world: np.ndarray, cfg: CleanConfig = CleanConfig()) -> np.ndarray:
    """(T, 33) bool: impossible values, a step faster than max_joint_speed (hard ceiling).

    An impossible step from the previous sample starts an excursion. Samples stay bad until the
    joint is back near its last good position (closer to it than to the excursion), or until
    max_fill_s has passed, after which the new position is accepted.
    """
    T, J = world.shape[:2]
    bad = np.zeros((T, J), dtype=bool)
    fin = _finite(world)
    for j in range(J):
        anchor = anchor_t = prev = prev_t = None
        excursion = False
        for t in range(T):
            if not fin[t, j]:
                continue
            p, now = world[t, j], times[t]
            if anchor is None:
                anchor, anchor_t, prev, prev_t = p, now, p, now
                continue
            accept = True
            if excursion:
                d_anchor = np.linalg.norm(p - anchor)
                back = d_anchor <= cfg.max_joint_speed * (now - prev_t) or d_anchor < np.linalg.norm(p - prev)
                if back or now - anchor_t > cfg.max_fill_s:
                    excursion = False
                else:
                    accept = False
            elif np.linalg.norm(p - prev) > cfg.max_joint_speed * (now - prev_t):
                excursion = True
                accept = False
            if accept:
                anchor, anchor_t = p, now
            else:
                bad[t, j] = True
            prev, prev_t = p, now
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
    """Steps a-d. Input should already be mirrored."""
    times = np.asarray(times, dtype=float)
    vis = np.nan_to_num(np.asarray(vis, dtype=float), nan=0.0)
    no_pose = ~_finite(np.asarray(world, dtype=float)).any(axis=1)

    world, swapped = repair_swaps(world, cfg)
    vis = apply_pair_swaps(vis, swapped)
    bad = bone_check(world, vis, cfg) | speed_check(times, world, cfg)
    world, vis, filled, usable = fill_gaps(times, world, vis, bad, cfg)

    stats = {
        "swap_frames": int(swapped.any(axis=1).sum()),
        "swapped_pairs": int(swapped.sum()),
        "bad_joints": int(bad.sum()),
        "bad_frames": int(bad.any(axis=1).sum()),
        "filled_joints": int(filled.sum()),
        "filled_frames": int(filled.any(axis=1).sum()),
        "no_pose_frames": int(no_pose.sum()),
    }
    return CleanResult(world, vis, filled, usable, stats)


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

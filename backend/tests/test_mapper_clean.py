import numpy as np
import pytest

from mapper.clean import (CleanConfig, bone_check, ceiling_check, clean_track, fill_gaps, repair_swaps,
                          smooth_track, smooth_window, speed_check, spike_check)
from mapper.landmarks import LR_PAIRS, N, NAMES

FPS = 15.0
I = {n: i for i, n in enumerate(NAMES)}


def skeleton():
    """A plausible T-ish pose in metres (x right, y down), with left on +x."""
    p = np.zeros((N, 3))
    for side, s in (("left", 1), ("right", -1)):
        p[I[f"{side}_shoulder"]] = [0.18 * s, -0.5, 0]
        p[I[f"{side}_elbow"]] = [0.45 * s, -0.5, 0]
        p[I[f"{side}_wrist"]] = [0.70 * s, -0.5, 0]
        p[I[f"{side}_pinky"]] = [0.78 * s, -0.48, 0]
        p[I[f"{side}_index"]] = [0.79 * s, -0.5, 0]
        p[I[f"{side}_thumb"]] = [0.76 * s, -0.53, 0]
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


def track(T=60):
    """Slowly swaying arms (rigid rotation about the shoulder keeps bone lengths)."""
    times = np.arange(T) / FPS
    base = skeleton()
    world = np.repeat(base[None], T, axis=0)
    for t in range(T):
        a = 0.4 * np.sin(2 * np.pi * 0.5 * times[t])
        for side in ("left", "right"):
            sh = base[I[f"{side}_shoulder"]]
            for j in ("elbow", "wrist", "pinky", "index", "thumb"):
                d = base[I[f"{side}_{j}"]] - sh
                rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                world[t, I[f"{side}_{j}"]] = sh + rot @ d
    vis = np.full((T, N), 0.95)
    return times, world, vis


def swap_all(frame):
    out = frame.copy()
    for l, r in LR_PAIRS:
        out[[l, r]] = frame[[r, l]]
    return out


def test_five_frame_swap_is_repaired():
    times, world, vis = track()
    bad = world.copy()
    bad[20:25] = [swap_all(f) for f in world[20:25]]
    fixed, swapped = repair_swaps(times, bad)
    assert np.allclose(fixed, world)
    assert swapped[20:25].all()
    assert not swapped[:20].any() and not swapped[25:].any()
    res = clean_track(times, bad, vis)
    assert res.stats["swap_frames"] == 5
    assert res.stats["swapped_pairs"] == 5 * len(LR_PAIRS)
    assert res.stats["bad_joints"] == 0 and res.stats["filled_frames"] == 0
    assert np.allclose(res.world, world)


def test_one_garbage_frame_does_not_flip_the_rest_of_the_song():
    """Regression (real coach video): a collapsed frame made every later hip pair 'swapped'."""
    times, world, vis = track(T=90)
    bad = world.copy()
    bad[30] = -world[30] * 0.7  # garbage: everything inverted through the hip centre
    _, swapped = repair_swaps(times, bad)
    assert not swapped[31:].any()
    assert swapped.sum() <= len(swapped[30])  # at most the garbage frame itself


def test_swap_repair_ignores_normal_motion():
    times, world, vis = track()
    _, swapped = repair_swaps(times, world)
    assert not swapped.any()


def test_wrist_jumping_away_for_three_frames_is_filled():
    times, world, vis = track()
    w = I["left_wrist"]
    bad = world.copy()
    bad[30:33, w] += [0.0, 1.0, 0.6]  # high visibility but wrong
    # speed check alone catches all three samples (not only the jump-in)
    sc = speed_check(times, bad)
    assert sc[30:33, w].all() and not sc[33:, w].any() and not sc[:30, w].any()
    res = clean_track(times, bad, vis)
    assert res.filled[30:33, w].all()
    assert np.allclose(res.vis[30:33, w], 0.4)
    # interpolated between the last and next good positions, close to the truth
    assert np.abs(res.world[30:33, w] - world[30:33, w]).max() < 0.05
    assert res.stats["filled_frames"] >= 3
    assert res.stats["bad_joints"] >= 3


ARM = ("elbow", "wrist", "pinky", "index", "thumb")


def swinging(angle_fn, T=90, side="right"):
    """Rigidly rotate one arm about its shoulder by angle_fn(t) (radians, in the x-y plane)."""
    times = np.arange(T) / FPS
    base = skeleton()
    world = np.repeat(base[None], T, axis=0)
    sh = base[I[f"{side}_shoulder"]]
    for t in range(T):
        a = angle_fn(times[t])
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        for j in ARM:
            world[t, I[f"{side}_{j}"]] = sh + rot @ (base[I[f"{side}_{j}"]] - sh)
    return times, world, np.full((T, N), 0.95)


def wrist_speed(times, world, side="right"):
    return np.linalg.norm(np.diff(world[:, I[f"{side}_wrist"]], axis=0), axis=-1) / np.diff(times)


def test_fast_continuous_arm_circle_at_9_mps_is_not_flagged():
    r = np.linalg.norm(skeleton()[I["right_wrist"]] - skeleton()[I["right_shoulder"]])
    times, world, vis = swinging(lambda t: (9.0 / r) * t)  # windmill at 9 m/s
    assert wrist_speed(times, world).max() == pytest.approx(8.5, abs=0.6)  # chord speed at 15 fps
    assert not speed_check(times, world).any()
    res = clean_track(times, world, vis)
    assert res.stats["bad_joints"] == 0 and res.stats["filled_joints"] == 0


def test_fast_back_and_forth_swing_peaking_at_9_mps_is_not_flagged():
    r = np.linalg.norm(skeleton()[I["right_wrist"]] - skeleton()[I["right_shoulder"]])
    amp = 1.2
    omega = 9.0 / (r * amp)  # peak speed r * amp * omega = 9 m/s (~2.3 Hz swing)
    times, world, vis = swinging(lambda t: amp * np.sin(omega * t))
    assert not speed_check(times, world).any()
    assert clean_track(times, world, vis).stats["bad_joints"] == 0


@pytest.mark.parametrize("length", [1, 2])
@pytest.mark.parametrize("moving", [False, True])
def test_short_spike_that_returns_is_flagged(length, moving):
    times, world, vis = swinging((lambda t: 4.0 * t) if moving else (lambda t: 0.0))  # ~2 m/s or still
    w = I["right_wrist"]
    bad = world.copy()
    bad[40:40 + length, w] += [0.0, 0.35, 0.2]  # 0.4 m away, then back (well under 15 m/s)
    assert wrist_speed(times, bad).max() < 15
    sc = speed_check(times, bad)
    assert sc[40:40 + length, w].all()
    assert sc[:, w].sum() == length  # the good neighbours are not blamed
    res = clean_track(times, bad, vis)
    assert res.filled[40:40 + length, w].all()
    assert np.abs(res.world[40:40 + length, w] - world[40:40 + length, w]).max() < 0.05


def test_spike_check_ignores_small_jitter():
    times, world, vis = track()
    rng = np.random.default_rng(3)
    noisy = world + rng.normal(0, 0.01, world.shape)
    assert not spike_check(times, noisy).any()


def test_ceiling_flags_impossible_step_only():
    times, world, vis = track()
    bad = world.copy()
    bad[20:, I["left_wrist"]] += [1.2, 0.0, 0.0]  # 18 m/s step, and it never comes back
    cc = ceiling_check(times, bad)
    assert cc[20, I["left_wrist"]]
    assert not cc[:20].any()
    # after max_fill_s the new position is accepted
    assert not cc[20 + int(np.ceil(0.7 * FPS)) + 1:, I["left_wrist"]].any()


def test_ceiling_blames_one_rough_frame_not_the_good_frames_after_it():
    """Camera cut: one rough sample, then the joint is consistently somewhere new (1.2 m away,
    too far to count as 'back'). Only the rough sample is bad; the next ones start a new run."""
    times, world, vis = track()
    w = I["left_wrist"]
    bad = world.copy()
    bad[20, w] += [2.0, 0.0, 0.0]
    bad[21:, w] += [1.2, 0.0, 0.0]
    cc = ceiling_check(times, bad)
    assert np.flatnonzero(cc[:, w]).tolist() == [20]
    assert cc.sum() == 1


def test_ceiling_blames_a_short_rough_run_only():
    times, world, vis = track()
    w = I["left_wrist"]
    bad = world.copy()
    bad[20, w] += [2.0, 0.0, 0.0]
    bad[21, w] += [2.5, 1.0, 0.0]  # two rough samples, far from the good positions
    bad[22:, w] += [1.2, 0.0, 0.0]
    assert np.flatnonzero(ceiling_check(times, bad)[:, w]).tolist() == [20, 21]


def test_ceiling_still_flags_a_long_garbage_stretch():
    times, world, vis = track()
    w = I["left_wrist"]
    bad = world.copy()
    for k, t in enumerate(range(20, 36)):  # 16 samples, 2-3.5 m away, jumping 1.5 m each sample
        bad[t, w] += [3.5 if k % 2 else 2.0, 0.0, 0.0]
    cc = ceiling_check(times, bad)
    limit = 20 + int(np.floor(0.7 * FPS))  # held bad up to max_fill_s after the last good sample
    assert cc[20:limit, w].all()
    assert not cc[:20].any()


def test_ceiling_new_run_needs_plausible_bones():
    """Consistent after the jump, but the bone check blames those samples (stretched arm):
    no fresh start, held bad as before."""
    times, world, vis = track()
    w = I["left_wrist"]
    bad = world.copy()
    bad[20:, w] += [1.2, 0.0, 0.0]
    bone_bad = np.zeros(bad.shape[:2], dtype=bool)
    bone_bad[20:, w] = True
    cc = ceiling_check(times, bad, bone_bad=bone_bad)
    assert cc[20:20 + int(np.floor(0.7 * FPS)), w].all()
    assert np.flatnonzero(ceiling_check(times, bad)[:, w]).tolist() == [20]  # without bone info


def test_clean_track_one_rough_frame_after_a_gap():
    """The pattern the new coach tracker creates at a cut: no pose, one rough pose, then good
    poses of the coach in a new position. Only the rough frame's moved joints are bad."""
    times, world, vis = track()
    w = I["left_wrist"]
    world = world.copy()
    world[18:20] = np.nan
    vis[18:20] = 0.0
    world[20, w] += [2.0, 0.0, 0.0]
    for j in (I["left_wrist"], I["left_pinky"], I["left_index"], I["left_thumb"], I["left_elbow"]):
        world[21:, j] += [0.0, -0.9, 0.0]  # the arm is now raised: a different, valid pose
    world[21:, I["left_elbow"]] -= [0.0, -0.45, 0.0]
    res = clean_track(times, world, vis)
    assert not res.checks["ceiling"][22:].any()
    assert res.checks["bad"][20, w]


def test_stretched_forearm_flags_only_the_wrist_and_fills():
    """Changed from 'marks both ends': the elbow's upper arm is fine, so only the wrist is blamed."""
    times, world, vis = track()
    e, w = I["right_elbow"], I["right_wrist"]
    bad = world.copy()
    for t in range(40, 44):  # wrist slides out along the forearm: forearm 60% too long, slowly
        d = bad[t, w] - bad[t, e]
        bad[t, w] = bad[t, e] + d * 1.6
        bad[t, [I["right_pinky"], I["right_index"], I["right_thumb"]]] += d * 0.6
    flags = bone_check(bad, vis)
    assert flags[40:44, w].all()
    assert not flags[:, e].any() and not flags[:, I["right_shoulder"]].any()
    assert flags.sum() == 4  # nothing else
    res = clean_track(times, bad, vis)
    assert res.filled[40:44, w].all() and not res.filled[:, e].any()
    assert np.allclose(res.vis[40:44, w], 0.4)
    assert np.abs(res.world[40:44, w] - world[40:44, w]).max() < 0.05


def test_misplaced_elbow_flags_only_the_elbow():
    """Upper arm AND forearm too long: the shared joint (elbow) is wrong, not shoulder or wrist."""
    times, world, vis = track()
    e = I["left_elbow"]
    bad = world.copy()
    bad[40:43, e] += [0.0, 0.25, 0.0]  # elbow pushed 25 cm off the arm line
    flags = bone_check(bad, vis)
    assert flags[40:43, e].all()
    assert flags.sum() == 3


def test_foreshortened_arm_is_not_flagged():
    """Arm pointing at the camera: short on screen AND short in 3D (depth underestimated)."""
    times, world, vis = track()
    sh, e, w = I["right_shoulder"], I["right_elbow"], I["right_wrist"]
    fs = world.copy()
    for t in range(30, 45):
        for j, k in ((e, 0.35), (w, 0.3)):  # x/y collapse towards the shoulder, little depth
            d = world[t, j] - world[t, sh]
            fs[t, j] = world[t, sh] + [d[0] * k, d[1] * k, -0.05]
        for j in (I["right_pinky"], I["right_index"], I["right_thumb"]):
            fs[t, j] = fs[t, w] + (world[t, j] - world[t, w]) * 0.3
    # sanity: the 3D upper arm and forearm really are much shorter than normal
    assert np.linalg.norm(fs[35, e] - fs[35, sh]) < 0.5 * np.linalg.norm(world[35, e] - world[35, sh])
    assert not bone_check(fs, vis).any()
    res = clean_track(times, fs, vis)
    assert not res.checks["bone"].any()
    assert not res.filled[30:45, [e, w]].any()


def test_single_wrist_swap_is_rejected():
    """Only the wrists swap sides: not a whole chain, so it is never 'repaired' by swapping."""
    times, world, vis = track()
    l, r = I["left_wrist"], I["right_wrist"]
    bad = world.copy()
    bad[30:32, [l, r]] = world[30:32, [r, l]]
    fixed, swapped = repair_swaps(times, bad)
    assert not swapped.any()
    assert np.allclose(fixed, bad)
    res = clean_track(times, bad, vis)
    assert res.stats["swap_frames"] == 0
    assert res.checks["bad"][30:32, [l, r]].all()  # caught as bad joints instead
    assert res.filled[30:32, [l, r]].all()


def test_whole_arm_swap_is_repaired():
    times, world, vis = track()
    arm = [I[f"{s}_{j}"] for j in ("shoulder", "elbow", "wrist", "pinky", "index", "thumb") for s in ("left",)]
    other = [I[n.replace("left", "right")] for n in [NAMES[j] for j in arm]]
    bad = world.copy()
    bad[30:33, arm + other] = world[30:33, other + arm]
    fixed, swapped = repair_swaps(times, bad)
    assert np.allclose(fixed, world)
    assert swapped[30:33].sum() == 3 * 6 and not swapped[:30].any() and not swapped[33:].any()
    res = clean_track(times, bad, vis)
    assert res.stats["swap_frames"] == 3 and res.stats["bad_joints"] == 0


def test_swap_is_only_applied_when_it_reduces_bad_joints(monkeypatch):
    """The Viterbi pass proposes the whole-arm flip, but if the checks see no bad joints either
    way (no improvement), the flip must not be applied."""
    import mapper.clean as clean
    times, world, vis = track()
    arm = [I[f"left_{j}"] for j in ("shoulder", "elbow", "wrist", "pinky", "index", "thumb")]
    other = [I[NAMES[j].replace("left", "right")] for j in arm]
    bad = world.copy()
    bad[30:33, arm + other] = world[30:33, other + arm]
    assert clean._group_viterbi(bad, clean.ARM_PAIRS, 0.18)[30:33].all()  # it IS proposed
    zero = lambda t, w, m, cfg=None: {k: np.zeros(w.shape[:2], dtype=bool) for k in ("bone", "spike", "ceiling", "bad")}
    monkeypatch.setattr(clean, "check_bad", zero)
    _, swapped = clean.repair_swaps(times, bad)
    assert not swapped.any()


def test_long_gap_is_not_invented():
    times, world, vis = track(T=60)
    w = I["left_wrist"]
    vis = vis.copy()
    vis[10:25, w] = 0.2  # 1.0 s at 15 fps: longer than max_fill_s
    res = clean_track(times, world, vis)
    assert not res.filled[10:25, w].any()
    assert np.allclose(res.vis[10:25, w], 0.2)  # stays low-visibility
    assert np.allclose(res.world[10:25, w], world[10:25, w], atol=1e-9)  # positions untouched
    # short low-visibility gap IS filled
    vis2 = np.full_like(vis, 0.95)
    vis2[10:20, w] = 0.2  # 10 samples = 0.667 s
    res2 = clean_track(times, world, vis2)
    assert res2.filled[10:20, w].all()


def test_missing_pose_frames_are_finite_and_short_gaps_filled():
    times, world, vis = track(T=60)
    w = world.copy()
    v = vis.copy()
    w[5:8] = np.nan
    v[5:8] = 0.0
    w[30:50] = np.nan  # 1.33 s with no pose at all
    v[30:50] = 0.0
    res = clean_track(times, w, v)
    assert np.isfinite(res.world).all()
    assert res.filled[5:8].all()
    assert np.allclose(res.vis[30:50], 0.0)
    assert not res.usable[30:50].any()
    assert res.stats["no_pose_frames"] == 23


def test_edge_gap_stays_low_visibility():
    times, world, vis = track(T=30)
    v = vis.copy()
    v[:3, 0] = 0.1
    world2, vis2, filled, _ = fill_gaps(times, world, v, np.zeros_like(v, dtype=bool))
    assert not filled[:3, 0].any() and np.allclose(vis2[:3, 0], 0.1)


def test_smoothing_is_zero_phase_and_preserves_quadratics():
    times = np.arange(90) / FPS
    world = np.zeros((90, N, 3))
    world[:, :, 0] = (0.3 * times**2 - times)[:, None]  # quadratic: SG order 2 keeps it exactly
    usable = np.ones((90, N), dtype=bool)
    assert np.allclose(smooth_track(world, usable, FPS), world)
    # noise is reduced and there is no lag on a sine
    rng = np.random.default_rng(1)
    sine = np.sin(2 * np.pi * 0.5 * times)
    noisy = world.copy()
    noisy[:, :, 0] = (sine + rng.normal(0, 0.05, 90))[:, None]
    sm = smooth_track(noisy, usable, FPS)[:, 0, 0]
    assert np.abs(sm - sine).mean() < np.abs(noisy[:, 0, 0] - sine).mean()
    lag = np.argmax(np.correlate(sm - sm.mean(), sine - sine.mean(), "full")) - (90 - 1)
    assert lag == 0
    assert smooth_window(15.0) % 2 == 1 and smooth_window(30.0) % 2 == 1


def test_smoothing_skips_unusable_runs():
    world = np.zeros((40, N, 3))
    world[10, 0] = [5, 5, 5]
    usable = np.ones((40, N), dtype=bool)
    usable[10, 0] = False
    out = smooth_track(world, usable, FPS)
    assert np.allclose(out[10, 0], [5, 5, 5]) and np.allclose(out[:10, 0], 0) and np.allclose(out[11:, 0], 0)


def test_config_thresholds():
    cfg = CleanConfig()
    assert cfg.bone_tolerance == 0.30 and cfg.max_fill_s == 0.7 and cfg.filled_vis == 0.4
    assert cfg.good_vis == 0.5

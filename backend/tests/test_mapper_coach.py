import numpy as np
import pytest

from mapper.coach import CoachTracker, Person, coach_score, person_from_landmarks, rank_people, select_coach


def box(cx, cy, w, h):
    return Person((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), (cx, cy + h * 0.05))


def test_picks_largest_central_person():
    coach = box(0.5, 0.5, 0.25, 0.8)
    backup_left = box(0.2, 0.55, 0.15, 0.5)
    backup_right = box(0.8, 0.55, 0.15, 0.5)
    assert select_coach([backup_left, coach, backup_right]) == 1
    assert rank_people([backup_left, coach, backup_right])[0] == 1


def test_central_beats_slightly_larger_edge_person():
    central = box(0.5, 0.5, 0.2, 0.7)
    edge = box(0.9, 0.5, 0.21, 0.72)
    assert coach_score(central) > coach_score(edge)
    assert select_coach([edge, central]) == 1


def test_select_coach_empty():
    assert select_coach([]) is None


def test_person_from_landmarks():
    xy = np.full((33, 2), 0.5)
    xy[0] = [0.4, 0.1]
    xy[32] = [0.6, 0.9]
    xy[23], xy[24] = [0.45, 0.5], [0.55, 0.6]
    p = person_from_landmarks(xy)
    assert p.box == pytest.approx((0.4, 0.1, 0.6, 0.9))
    assert p.hip == pytest.approx((0.5, 0.55))


def test_tracker_follows_coach_even_when_backup_gets_bigger():
    tr = CoachTracker()
    dt = 1 / 15
    coach_x = 0.5
    for k in range(30):
        coach = box(coach_x, 0.5, 0.22, 0.75)
        backup = box(0.75, 0.5, 0.18 + 0.01 * k, 0.6 + 0.02 * k)  # grows past the coach
        people = [backup, coach] if k % 2 else [coach, backup]  # detection order changes
        i = tr.update(k * dt, people)
        assert people[i] is coach
        coach_x += 0.005


def test_tracker_short_loss_does_not_jump_to_backup():
    tr = CoachTracker()
    dt = 1 / 15
    coach, backup = box(0.5, 0.5, 0.22, 0.75), box(0.85, 0.5, 0.15, 0.5)
    assert tr.update(0.0, [coach, backup]) == 0
    for k in range(1, 6):  # 0.33 s: only the backup is visible
        assert tr.update(k * dt, [backup]) is None
    assert tr.update(6 * dt, [backup, coach]) == 1
    assert tr.gaps == []


def test_tracker_reacquires_after_long_loss_and_logs_gap():
    tr = CoachTracker()
    dt = 1 / 15
    assert tr.update(0.0, [box(0.3, 0.5, 0.22, 0.75)]) == 0
    for k in range(1, 12):  # 0.73 s with nobody
        assert tr.update(k * dt, []) is None
    far = box(0.7, 0.5, 0.25, 0.8)  # coach came back far away
    side = box(0.1, 0.5, 0.1, 0.4)
    assert tr.update(12 * dt, [side, far]) == 1
    assert len(tr.gaps) == 1
    a, b = tr.gaps[0]
    assert a == pytest.approx(0.0) and b == pytest.approx(12 * dt)
    assert tr.reacquisitions == 1


def test_tracker_initial_rank_from_pick():
    tr = CoachTracker(initial_rank=1)
    coach, backup = box(0.5, 0.5, 0.22, 0.75), box(0.85, 0.5, 0.15, 0.5)
    assert tr.update(0.0, [coach, backup]) == 1


def test_tracker_finish_logs_trailing_gap():
    tr = CoachTracker()
    tr.update(0.0, [box(0.5, 0.5, 0.2, 0.7)])
    tr.update(0.1, [])
    tr.finish(2.0)
    assert tr.gaps == [(0.0, 2.0)]


# --- single-person rule and scene cuts ----------------------------------------------------

from mapper.config import TrackConfig  # noqa: E402

OLD = TrackConfig(single_person_any_jump=False, repick_on_cut=False)
DT = 1 / 15


def test_single_person_accepted_after_a_big_jump():
    before, after = box(0.3, 0.5, 0.2, 0.7), box(0.65, 0.45, 0.3, 0.95)  # camera cut: moved + zoomed
    tr = CoachTracker()
    assert tr.update(0.0, [before]) == 0
    assert tr.update(DT, [after]) == 0
    assert tr.single_jumps == 1 and tr.last_hip == after.hip
    old = CoachTracker(cfg=OLD)
    old.update(0.0, [before])
    assert old.update(DT, [after]) is None  # the old tracker reports the coach lost


def test_single_person_rule_ignores_implausible_sizes():
    tr = CoachTracker()
    tr.update(0.0, [box(0.3, 0.5, 0.2, 0.7)])
    pictogram = box(0.9, 0.85, 0.04, 0.12)  # on-screen pictogram: far too small
    assert tr.update(DT, [pictogram]) is None
    giant = box(0.5, 0.5, 0.2, 0.7)
    tr2 = CoachTracker()
    tr2.update(0.0, [box(0.3, 0.5, 0.06, 0.22)])  # coach small (wide shot)
    assert tr2.update(DT, [box(0.8, 0.5, 0.3, 0.98)]) is None  # > 2.5x the last height


def test_single_plausible_person_among_tiny_ones_is_accepted():
    tr = CoachTracker()
    tr.update(0.0, [box(0.3, 0.5, 0.2, 0.7)])
    coach, pictogram = box(0.7, 0.45, 0.3, 0.9), box(0.9, 0.85, 0.04, 0.12)
    assert tr.update(DT, [pictogram, coach]) == 1


def test_jump_limits_still_choose_between_several_people():
    tr = CoachTracker()
    tr.update(0.0, [box(0.3, 0.5, 0.2, 0.7)])
    far_a, far_b = box(0.8, 0.5, 0.2, 0.7), box(0.05, 0.5, 0.2, 0.7)
    assert tr.update(DT, [far_a, far_b]) is None  # two plausible people, both too far: no guess
    near = box(0.33, 0.5, 0.2, 0.7)
    assert tr.update(2 * DT, [far_a, near]) == 1


def test_scene_cut_repicks_when_nobody_is_near():
    tr = CoachTracker()
    tr.update(0.0, [box(0.3, 0.5, 0.2, 0.7)])
    backup, coach = box(0.1, 0.55, 0.15, 0.55), box(0.6, 0.45, 0.3, 0.95)
    tr.scene_cut()
    assert tr.update(DT, [backup, coach]) == 1  # largest + most central
    assert tr.cut_repicks == 1 and not tr.cut_pending
    # the cut is used up: next sample is back to normal gating
    assert tr.update(2 * DT, [box(0.95, 0.5, 0.3, 0.95), box(0.05, 0.5, 0.3, 0.95)]) is None


def test_false_scene_cut_keeps_the_nearby_coach():
    """A flash or popup can look like a cut. If the coach is still where they were, keep them,
    even when someone else is bigger and more central."""
    tr = CoachTracker()
    coach = box(0.25, 0.5, 0.18, 0.6)
    tr.update(0.0, [coach])
    bigger_central = box(0.5, 0.5, 0.3, 0.9)
    tr.scene_cut()
    assert tr.update(DT, [bigger_central, box(0.26, 0.5, 0.18, 0.6)]) == 1
    assert tr.cut_repicks == 0 and not tr.cut_pending


def test_scene_cut_waits_for_people_and_old_config_ignores_it():
    tr = CoachTracker()
    tr.update(0.0, [box(0.3, 0.5, 0.2, 0.7)])
    tr.scene_cut()
    assert tr.update(DT, []) is None and tr.cut_pending
    two = [box(0.95, 0.5, 0.2, 0.7), box(0.7, 0.5, 0.25, 0.8)]  # both beyond the jump limits
    assert tr.update(2 * DT, two) == 1
    old = CoachTracker(cfg=OLD)
    old.update(0.0, [box(0.3, 0.5, 0.2, 0.7)])
    old.scene_cut()
    assert not old.cut_pending and old.update(DT, two) is None


def test_single_person_rule_waits_for_a_solo_scene():
    """Coach + backup seen together, then only the (far) backup: not taken, as before.
    After single_solo_s with only one plausible person around, a jump is accepted again."""
    tr = CoachTracker()
    coach, backup = box(0.5, 0.5, 0.22, 0.75), box(0.85, 0.5, 0.18, 0.6)
    tr.update(0.0, [coach, backup])
    assert tr.update(DT, [backup]) is None
    t = 0.0
    for k in range(40):  # 2.7 s of the coach alone
        t = (2 + k) * DT
        assert tr.update(t, [box(0.5, 0.5, 0.22, 0.75)]) == 0
    assert tr.update(t + DT, [box(0.15, 0.45, 0.3, 0.95)]) == 0  # cut: coach jumped
    assert tr.single_jumps == 1

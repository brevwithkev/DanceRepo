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

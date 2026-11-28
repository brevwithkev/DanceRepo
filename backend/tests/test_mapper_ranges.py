"""--from/--to helpers and cut score (extract.py), compare_detect metrics."""

from fractions import Fraction

import numpy as np
import pytest

from mapper import config
from mapper.compare_detect import format_table, jitter_mm, track_metrics
from mapper.extract import SCORING, _sampled_frames, cut_score, in_range, is_sampled, main, range_paths, range_tag
from mapper.landmarks import N


def standing(T=1):
    """(T, 33, 3) a plausible standing pose in metres, hip-centred."""
    w = np.zeros((N, 3))
    w[11], w[12] = [0.2, -0.5, 0], [-0.2, -0.5, 0]  # shoulders
    w[13], w[14] = [0.25, -0.25, 0], [-0.25, -0.25, 0]  # elbows
    w[15], w[16] = [0.3, 0.0, 0], [-0.3, 0.0, 0]  # wrists
    w[23], w[24] = [0.1, 0, 0], [-0.1, 0, 0]  # hips
    w[25], w[26] = [0.1, 0.45, 0], [-0.1, 0.45, 0]  # knees
    w[27], w[28] = [0.1, 0.9, 0], [-0.1, 0.9, 0]  # ankles
    return np.repeat(w[None], T, axis=0)


# --- ranges -------------------------------------------------------------------------------


def test_in_range_half_open():
    assert in_range(5.0, 5.0, 6.0) and not in_range(6.0, 5.0, 6.0)
    assert not in_range(4.99, 5.0, None) and in_range(1e6, 5.0, None) and in_range(0.0, None, None)


def test_range_paths_never_in_maps_dir(tmp_path):
    poses, raw = range_paths("good-feeling", "new", 215.0, 235.0)
    assert poses.parent == config.TEST_DIR and raw.parent == config.TEST_DIR
    assert config.MAPS_DIR not in poses.parents
    assert poses.name == "good-feeling.new.215-235.poses.json"
    assert raw.name == "good-feeling.new.215-235.raw.npz"
    assert range_tag(None, 10.5) == "0-10.5" and range_tag(3, None) == "3-end"


class FakeCap:
    def __init__(self, n):
        self.n, self.i = n, -1

    def grab(self):
        self.i += 1
        return self.i < self.n

    def retrieve(self):
        return True, self.i


@pytest.mark.parametrize("src", [30.0, 30000 / 1001, 60.0])
def test_range_samples_the_same_frames_as_a_full_run(src):
    s, tg = Fraction(src).limit_denominator(10000), Fraction(15)
    full = [i for i, _ in _sampled_frames(FakeCap(int(src * 20)), s, tg)]
    part = [i for i, _ in _sampled_frames(FakeCap(int(src * 20)), s, tg, 5.0, 12.0)]
    expected = [i for i in full if 5.0 - 1e-9 <= float(i / s) < 12.0 - 1e-9]
    assert part == expected and part
    assert all(is_sampled(i, s, tg) for i in part)


def test_extract_cli_rejects_bad_range(capsys):
    assert main(["missing.mp4", "--from", "10", "--to", "5"]) == 1
    assert "--to must be after --from" in capsys.readouterr().err


# --- cut detection --------------------------------------------------------


def test_cut_score():
    a = np.full((36, 64), 100.0)
    assert cut_score(None, a) == 0.0
    assert cut_score(a, a) == 0.0
    b = a.copy()
    b[:, :32] = 140.0  # half the frame changes by 40 gray levels
    assert cut_score(a, b) == pytest.approx(20.0)
    assert cut_score(a, b) > config.CUT_DIFF


# --- compare_detect metrics ---------------------------------------------------------------


def test_jitter_mm():
    T = 40
    t = np.arange(T) / 15
    w = standing(T)
    w[:, :, 0] += 0.5 * t[:, None]  # constant velocity: no second difference
    ok = np.ones((T, N), bool)
    assert jitter_mm(w, ok) == pytest.approx(0.0, abs=1e-9)
    noisy = w.copy()
    noisy[::2, :, 1] += 0.01  # +-1 cm alternating -> |2nd diff| = 20 mm
    assert jitter_mm(noisy, ok) == pytest.approx(20.0)
    ok[:, SCORING] = False
    assert np.isnan(jitter_mm(noisy, ok))


def test_track_metrics_counts_missing_pose():
    T = 60
    times = np.arange(T) / 15
    w = standing(T)
    vis = np.ones((T, N))
    w[20:40] = np.nan  # 20 samples with no pose: too long to fill
    vis[20:40] = 0.0
    m = track_metrics(times, w, vis, 15.0)
    assert m["no_pose"] == pytest.approx(100 * 20 / 60)
    assert m["bad"] == 0.0 and m["filled"] == 0.0 and m["low_vis"] == 0.0
    assert m["jitter_raw_mm"] == pytest.approx(0.0, abs=1e-6)
    m["runtime_s"], m["rejects"] = 1.25, 3
    table = format_table([("new", m)])
    assert "new" in table and "33.3" in table and "1.2" in table

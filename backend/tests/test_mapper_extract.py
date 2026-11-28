from fractions import Fraction

import numpy as np
import pytest

from mapper.extract import as_fraction, build_frames, frame_time, is_sampled, parse_crop
from mapper.landmarks import N, NAMES


@pytest.mark.parametrize("src", [24.0, 25.0, 30000 / 1001, 30.0, 50.0, 60000 / 1001, 60.0])
@pytest.mark.parametrize("target", [15.0, 30.0])
def test_sampled_timestamps_strictly_increase_at_target_rate(src, target):
    s, tg = as_fraction(src), as_fraction(target)
    n = int(src * 120)
    times = [frame_time(i, s) for i in range(n) if is_sampled(i, s, tg)]
    d = np.diff(times)
    assert (d > 0).all()
    assert (np.diff(np.round(times, 3)) > 0).all()  # still strictly increasing after map rounding
    expected = min(float(s), float(tg))
    assert len(times) == pytest.approx(120 * expected, abs=2)
    assert d.max() <= 2 / float(s) + 1 / expected  # no big holes


def test_ntsc_fps_is_exact():
    assert as_fraction(30000 / 1001) == Fraction(30000, 1001)
    assert frame_time(30000, as_fraction(30000 / 1001)) == pytest.approx(1001.0)


def test_parse_crop():
    assert parse_crop("10,20,300,400") == (10, 20, 300, 400)
    assert parse_crop(None) is None and parse_crop("none") is None
    with pytest.raises(ValueError):
        parse_crop("1,2,3")
    with pytest.raises(ValueError):
        parse_crop("0,0,0,10")


def test_build_frames_mirrors_and_formats():
    T = 30
    times = np.arange(T) * (1001 / 15000)
    world = np.zeros((T, N, 3))
    lw, rw = NAMES.index("left_wrist"), NAMES.index("right_wrist")
    world[:, lw] = [0.4, -0.6, 0.0]  # coach raises their LEFT wrist on +x
    world[:, rw] = [-0.3, 0.1, 0.0]
    vis = np.full((T, N), 0.912345)
    frames, stats = build_frames(times, world, vis, 15.0)
    assert len(frames) == T
    ts = [f["t"] for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:]))
    f = frames[5]
    assert len(f["world"]) == 33 and all(len(p) == 3 for p in f["world"])
    assert len(f["vis"]) == 33 and f["vis"][0] == 0.91
    assert f["world"][rw] == [-0.4, -0.6, 0.0]  # map's RIGHT wrist is raised, at -x
    assert f["world"][lw] == [0.3, 0.1, 0.0]
    assert set(stats) >= {"swap_frames", "bad_joints", "filled_frames"}

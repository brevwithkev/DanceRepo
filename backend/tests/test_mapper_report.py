import numpy as np

from mapper import rawtrack, report
from mapper.extract import clean_raw
from mapper.landmarks import N, NAMES


def _track(T=60):
    """Synthetic raw (unmirrored) track: a still, plausible pose."""
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.3, (N, 3))
    times = np.arange(T) / 15.0
    world = np.repeat(base[None], T, axis=0) + rng.normal(0, 0.002, (T, N, 3))
    return times, world, np.full((T, N), 0.9)


def test_raw_round_trip(tmp_path):
    times, world, vis = _track()
    world[3] = np.nan
    p = rawtrack.save_raw(tmp_path / "x.raw.npz", times, world, vis, {"song_id": "x", "crop": None})
    t2, w2, v2, meta = rawtrack.load_raw(p)
    assert np.array_equal(t2, times) and np.allclose(w2, world, equal_nan=True) and np.array_equal(v2, vis)
    assert meta == {"song_id": "x", "crop": None}
    assert rawtrack.raw_path("x", tmp_path) == tmp_path / "x.raw.npz"


def test_filled_ranges_merge_and_threshold():
    times = np.arange(100) / 15.0
    filled = np.zeros((100, N), dtype=bool)
    lw, rw, le = NAMES.index("left_wrist"), NAMES.index("right_wrist"), NAMES.index("left_elbow")
    filled[10:20, lw] = True  # 0.667 s
    filled[15:25, rw] = True  # overlaps -> merged
    filled[50:55, le] = True  # 0.333 s: too short
    filled[70:80, NAMES.index("nose")] = True  # not a scoring joint
    r = report.filled_ranges(times, filled, report.SCORING, 0.5)
    assert len(r) == 1
    a, b, names = r[0]
    assert a == times[10] and abs(b - 25 / 15.0) < 1e-9 and names == {"left_wrist", "right_wrist"}


def test_report_counts_match_stats():
    times, world, vis = _track()
    lw = NAMES.index("left_wrist")
    vis[20:25, lw] = 0.1  # short low-vis gap -> filled
    world[40, :] = np.nan  # one frame with no pose
    res = clean_raw(times, world, vis)
    rows = dict(report.joint_table(res))
    total = {k: rows["== 12 SCORING"][k] + rows["== REST (21)"][k] for k in report.COLUMNS}
    assert total["bad"] == res.stats["bad_joints"]
    assert total["filled"] == res.stats["filled_joints"]
    assert total["no_pose"] == 33
    # mirrored: the raw LEFT wrist is the map's RIGHT wrist
    assert rows["right_wrist"]["filled_low_vis"] == 5 and rows["left_wrist"]["filled_low_vis"] == 0
    text = report.format_report(times, res)
    assert "== 12 SCORING" in text and "right_wrist" in text


def test_report_cli_missing_raw(tmp_path, capsys):
    assert report.main(["nope", "--raw", str(tmp_path / "none.npz")]) == 1
    assert "--save-raw" in capsys.readouterr().err


def test_report_cli(tmp_path, capsys):
    times, world, vis = _track()
    p = rawtrack.save_raw(tmp_path / "s.raw.npz", times, world, vis, {})
    assert report.main(["s", "--raw", str(p)]) == 0
    assert "filled > 0.5 s" in capsys.readouterr().out

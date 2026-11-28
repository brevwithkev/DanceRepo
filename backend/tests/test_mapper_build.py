"""mapper.build end to end (real ffmpeg + librosa, MediaPipe replaced by a synthetic track),
rebuild_all's song discovery and the debug video's pure parts."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from mapper import build as build_mod
from mapper import config, overrides, rawtrack
from mapper.contract import raw_coach_track
from mapper.debug_video import (BAD, FILLED, GOOD, LOW, NONE, click_track, final_display, move_at, pose_at,
                                raw_display, render)
from mapper.extract import build_frames, poses_dict
from mapper.landmarks import N, NAMES, SWAP_PERM
from mapper.rebuild_all import find_songs, unclaimed_raw
from mapper.schema import validate_map

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not on PATH")


def make_raw(path, seconds=6):
    """A tiny clip with a click on every 0.5 s (120 BPM)."""
    subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=30:duration={seconds}",
         "-f", "lavfi", "-i", f"aevalsrc='0.8*sin(2*PI*1000*t)*lt(mod(t,0.5),0.02)':s=44100:d={seconds}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )
    return path


def fake_track(seconds, fps=15.0):
    """The contract coach, repeated to fill `seconds`, with image landmarks."""
    t0, w0, v0 = raw_coach_track()
    reps = int(np.ceil(seconds * fps / len(t0)))
    world = np.concatenate([w0] * reps)[: int(seconds * fps)]
    vis = np.concatenate([v0] * reps)[: len(world)]
    times = np.arange(len(world)) / fps
    img = np.stack([0.5 + 0.3 * world[..., 0], 0.5 + 0.3 * world[..., 1]], axis=-1)
    return times, world, vis, img


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    maps, videos = tmp_path / "maps", tmp_path / "videos"
    monkeypatch.setattr(config, "MAPS_DIR", maps)
    monkeypatch.setattr(config, "VIDEOS_DIR", videos)
    calls = []

    def fake_extract(video, song_id, crop, model, target_fps, coach_rank=0, raw_out=None, raw_meta=None):
        calls.append({"crop": crop, "model": model, "fps": float(target_fps)})
        from mapper.normalize import probe
        dur = round(float(probe(video)["format"]["duration"]), 1)
        times, world, vis, img = fake_track(dur)
        if raw_out is not None:
            rawtrack.save_raw(raw_out, times, world, vis,
                              {"model": model, "crop": list(crop) if crop else None,
                               "fps_sampled": float(target_fps), "duration_s": dur, "coach_gaps": [],
                               **(raw_meta or {})}, img=img)
        frames, stats = build_frames(times, world, vis, float(target_fps))
        return poses_dict(song_id, video.name, model, crop, float(target_fps), dur, frames, stats, [])

    monkeypatch.setattr(build_mod, "extract", fake_extract)
    return maps, videos, calls


@needs_ffmpeg
def test_build_writes_a_valid_map_and_saves_settings(tmp_path, dirs):
    maps, videos, calls = dirs
    raw = make_raw(tmp_path / "My Song.mp4")
    out = build_mod.build(raw, "my-song", bpm="120", crop="10,10,200,200", title="My Song",
                          videos_dir=videos, maps_dir=maps)
    assert out == maps / "my-song.json"
    m = json.loads(out.read_text())
    assert validate_map(m) == []
    assert m["bpm"] == 120 and m["title"] == "My Song" and m["artist"] is None
    assert np.median(np.diff(m["beats"])) == pytest.approx(0.5, abs=0.03)
    assert len(m["moves"]) >= 4 and all(mv["source"] == "beats" for mv in m["moves"])
    assert m["mapper"]["beats_per_move"] == 2 and m["mapper"]["crop"] == [10, 10, 200, 200]
    assert (videos / "my-song.mp4").exists() and (maps / "my-song.raw.npz").exists()
    ov = overrides.load("my-song", maps)
    assert ov["raw_file"] == "My Song.mp4" and ov["bpm"] == 120.0 and ov["crop"] == [10, 10, 200, 200]
    assert calls[-1]["crop"] == (10, 10, 200, 200)


@needs_ffmpeg
def test_rebuild_reproduces_and_applies_overrides(tmp_path, dirs):
    maps, videos, calls = dirs
    raw = make_raw(tmp_path / "s.mp4")
    first = json.loads(build_mod.build(raw, "s", bpm="120", videos_dir=videos, maps_dir=maps).read_text())
    overrides.update("s", {"offset_s": 0.1, "exclude": [[2.0, 3.0]],
                           "moves": [{"at": first["moves"][0]["start"] + 0.1, "end": first["moves"][0]["end"] - 0.2}]},
                     maps)
    second = json.loads(build_mod.build(raw, "s", reuse=True, videos_dir=videos, maps_dir=maps).read_text())
    assert len(calls) == 1  # --reuse: raw track still valid, MediaPipe not re-run
    assert second["frames"] == first["frames"]
    assert second["beats"] == pytest.approx([b + 0.1 for b in first["beats"] if b + 0.1 <= 6.0], abs=1e-3)
    assert second["moves"][0]["source"] == "manual"
    assert any(mv.get("excluded") for mv in second["moves"])
    assert not all(mv.get("excluded") for mv in second["moves"])
    assert second["mapper"]["offset_s"] == 0.1
    # changing the crop makes the saved raw track stale
    build_mod.build(raw, "s", crop="0,0,100,100", reuse=True, videos_dir=videos, maps_dir=maps)
    assert len(calls) == 2


@needs_ffmpeg
def test_build_rejects_overlapping_manual_moves(tmp_path, dirs):
    maps, videos, _ = dirs
    raw = make_raw(tmp_path / "s.mp4")
    overrides.update("s", {"moves": [{"start": 0.0, "end": 5.0}]}, maps)
    with pytest.raises(ValueError, match="overlaps"):
        build_mod.build(raw, "s", bpm="120", videos_dir=videos, maps_dir=maps)
    assert not (maps / "s.json").exists()


@needs_ffmpeg
def test_expected_moves_is_saved_reported_and_cleared(tmp_path, dirs, capsys):
    maps, videos, _ = dirs
    raw = make_raw(tmp_path / "s.mp4")
    m = json.loads(build_mod.build(raw, "s", bpm="120", expected_moves="40", videos_dir=videos,
                                   maps_dir=maps).read_text())
    assert overrides.load("s", maps)["expected_moves"] == 40
    assert m["mapper"]["expected_moves"] == 40
    out = capsys.readouterr().out
    assert f"moves: {len(m['moves'])} found / 40 expected" in out and "WARNING" in out
    build_mod.build(raw, "s", expected_moves="none", reuse=True, videos_dir=videos, maps_dir=maps)
    assert "expected_moves" not in overrides.load("s", maps)


def test_count_check_warns_beyond_3_percent():
    assert build_mod.count_check("popups", 117, 118) == ("popups: 117 found / 118 expected (-1, 0.8%)", False)
    line, off = build_mod.count_check("moves", 76, 118)
    assert off and "(-42, 35.6%)" in line and "WARNING" in line
    assert build_mod.count_check("m", 103, 100)[1] is False  # exactly 3% is fine
    assert build_mod.count_check("m", 104, 100)[1] is True
    assert build_mod.count_check("m", 96, 100)[1] is True
    assert build_mod.count_check("m", 50, None) == ("m: 50 found (no expected_moves set)", False)


def test_pick_times_spread_over_the_song():
    ts = build_mod.pick_times(100.0, 6)
    assert len(ts) == 6 and ts[0] == 15.0 and ts[-1] == 85.0 and ts == sorted(ts)
    assert build_mod.pick_times(10.0, 1) == [5.0]


@needs_ffmpeg
def test_pick_popups_saves_grid_frames_at_normalized_scale(tmp_path, dirs):
    import cv2

    maps, _, _ = dirs
    raw = tmp_path / "tall.mp4"
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i", "color=black:size=1920x1440:rate=10:duration=6", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(raw)], check=True)
    overrides.update("tall", {"trim_start_s": 1.0, "trim_end_s": 5.0, "popups": [300, 150, 200, 100]}, maps)
    paths = build_mod.pick_popups(raw, "tall", n=3, maps_dir=maps, pick_dir=tmp_path / "pick")
    assert [p.name for p in paths] == ["tall.popups.1.jpg", "tall.popups.2.jpg", "tall.popups.3.jpg"]
    img = cv2.imread(str(paths[0]))
    assert img.shape[:2] == (1080, 1440)  # scaled like normalize: max 1080 tall
    assert img[300:700, 100].mean() > 40  # grid line at x=100 on a black frame
    edge = img[160:240, 300].astype(int)  # left edge of the saved region, drawn magenta
    assert edge[:, 0].mean() > 150 and edge[:, 2].mean() > 150 and edge[:, 1].mean() < 100


def test_main_reports_failures():
    assert build_mod.main(["does-not-exist.mp4"]) == 1


def test_rebuild_all_finds_songs_by_raw_file(tmp_path):
    maps, raw = tmp_path / "maps", tmp_path / "raw"
    raw.mkdir()
    (raw / "A Song.mp4").write_bytes(b"x")
    (raw / "Unbuilt.mp4").write_bytes(b"x")
    overrides.update("a-song", {"raw_file": "A Song.mp4"}, maps)
    overrides.update("old", {"trim_start_s": 3.0}, maps)
    overrides.update("gone", {"raw_file": "Deleted.mp4"}, maps)
    songs, problems = find_songs(maps, raw)
    assert songs == [("a-song", raw / "A Song.mp4")]
    assert any("old" in p and "raw_file" in p for p in problems)
    assert any("gone" in p and "missing" in p for p in problems)
    assert unclaimed_raw(songs, raw) == [raw / "Unbuilt.mp4"]


# --- debug video ---------------------------------------------------------------------------


def test_raw_track_round_trips_image_landmarks(tmp_path):
    times, world, vis, img = fake_track(2.0)
    p = rawtrack.save_raw(tmp_path / "x.raw.npz", times, world, vis, {"a": 1}, img=img)
    t2, w2, v2, meta = rawtrack.load_raw(p)
    assert np.allclose(t2, times) and meta == {"a": 1}
    assert np.allclose(rawtrack.load_image(p), img, atol=1e-6)
    old = rawtrack.save_raw(tmp_path / "old.raw.npz", times, world, vis, {})
    assert rawtrack.load_image(old) is None


def test_final_display_status_colors_and_unmirrored_positions():
    times, world, vis, img = fake_track(4.0)
    LW, RW, LE = NAMES.index("left_wrist"), NAMES.index("right_wrist"), NAMES.index("left_elbow")
    LK = NAMES.index("left_knee")
    world, vis, img = world.copy(), vis.copy(), img.copy()
    vis[10:13, LK] = 0.3  # 3 low-visibility samples: filled (0.2 s <= 0.7 s)
    vis[30:50, LK] = 0.3  # 1.3 s of low visibility: too long to fill, stays real + low vis
    world[20:23, LW] += [0.6, 0, 0]  # 3-sample wrist jump: bad -> filled
    img[20:23, LW] += [0.2, 0]
    world[5, LE] = np.nan  # missing elbow sample: filled
    img[5, LE] = np.nan
    pos, st = final_display(times, world, vis, img, 15.0)
    # map order: raw LEFT joints are the map's RIGHT joints
    mLW, mRW, mLE, mLK = SWAP_PERM[LW], SWAP_PERM[RW], SWAP_PERM[LE], SWAP_PERM[LK]
    assert mLW == RW
    assert (st[0] == GOOD).all()
    assert (st[10:13, mLK] == FILLED).all()
    assert (st[30:50, mLK] == LOW).all()
    assert (st[20:23, mLW] == FILLED).all()
    assert st[5, mLE] == FILLED
    # positions are where the coach is on screen: map RIGHT wrist drawn at the raw LEFT wrist
    assert np.allclose(pos[0, mLW], img[0, LW], atol=0.01)
    assert np.allclose(pos[:, NAMES.index("nose")], img[:, NAMES.index("nose")], atol=0.01)
    # the filled wrist is interpolated, not drawn at the jumped position
    assert abs(pos[21, mLW, 0] - img[21, LW, 0]) > 0.1
    assert np.isfinite(pos[st != NONE]).all()


def test_final_display_long_bad_run_is_red():
    times, world, vis, img = fake_track(4.0)
    LW = NAMES.index("left_wrist")
    world, img = world.copy(), img.copy()
    world[0:15, LW] += [0, 0.5, 0]  # stretched forearm for the first second (edge: never filled)
    img[0:15, LW] += [0, 0.15]
    pos, st = final_display(times, world, vis, img, 15.0)
    assert (st[0:15, SWAP_PERM[LW]] == BAD).all()


def test_raw_display_uses_visibility_only_and_keeps_raw_positions():
    times, world, vis, img = fake_track(1.0)
    vis = vis.copy()
    img = img.copy()
    vis[3, 15] = 0.2
    img[4] = np.nan  # no coach
    pos, st = raw_display(vis, img)
    assert st[3, SWAP_PERM[15]] == LOW and st[2, SWAP_PERM[15]] == GOOD
    assert (st[4] == NONE).all()
    assert np.allclose(pos[0, SWAP_PERM[15]], img[0, 15])
    assert set(np.unique(st)) <= {NONE, GOOD, LOW}


def test_pose_at_interpolates_and_holds_status():
    times = np.array([0.0, 0.1])
    pos = np.zeros((2, N, 2))
    pos[1] += 1.0
    st = np.full((2, N), GOOD, np.int8)
    st[1, 0] = NONE
    p, s = pose_at(0.025, times, pos, st)
    assert np.allclose(p[1], 0.25) and np.allclose(p[0], 0.0)  # joint 0 has no data at sample 1
    assert pose_at(5.0, times, pos, st)[1][0] == NONE


def test_move_at():
    moves = [{"id": 0, "start": 1.0, "end": 2.0}, {"id": 1, "start": 2.0, "end": 3.0}]
    assert move_at(0.5, moves) is None
    assert move_at(2.0, moves)["id"] == 1
    assert move_at(3.0, moves) is None


def test_click_track_clicks_exactly_on_beats():
    sr = 48000
    y = click_track([1.0, 1.5, 2.0], accents=[1.0], start=0.5, length_s=2.0, sr=sr)
    assert len(y) == 2 * sr
    onsets = np.flatnonzero((np.abs(y) > 0.05) & (np.r_[0, np.abs(y[:-1])] <= 0.05))
    first = [o for o in onsets if all(o - p > 0.05 * sr for p in onsets if p < o)]
    assert np.allclose(np.array(first) / sr, [0.5, 1.0, 1.5], atol=2e-4)
    assert np.abs(y[: int(0.49 * sr)]).max() == 0


@needs_ffmpeg
def test_render_debug_video_end_to_end(tmp_path, dirs, monkeypatch):
    maps, videos, _ = dirs
    monkeypatch.setattr(config, "DEBUG_DIR", tmp_path / "debug")
    raw = make_raw(tmp_path / "s.mp4", seconds=3)
    build_mod.build(raw, "s", bpm="120", videos_dir=videos, maps_dir=maps)
    for raw_mode in (False, True):
        out = render("s", raw_mode=raw_mode, t_from=1.0, t_to=2.0, height=120)
        from mapper.normalize import probe
        info = probe(out)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        assert v["height"] == 120
        assert any(s["codec_type"] == "audio" for s in info["streams"])
        assert float(info["format"]["duration"]) == pytest.approx(1.0, abs=0.1)
        assert (".raw" in out.name) == raw_mode

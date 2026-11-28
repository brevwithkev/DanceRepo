"""Beats, move segmentation, popups and manual overrides (mapper/moves.py)."""

import shutil
import subprocess

import numpy as np
import pytest

from mapper import config
from mapper.config import PopupConfig
from mapper.moves import (apply_edits, apply_excludes, beat_moves, detect_beats, detect_popups, even_beats,
                          load_audio, make_moves, parse_region, popup_moves, region_signal, shift_beats,
                          song_beats)

FFMPEG = shutil.which("ffmpeg")
SR = config.AUDIO_SR


def clicks(bpm=120.0, seconds=12.0, sr=SR, start=0.25):
    """Click track: a 20 ms 1 kHz burst on every beat."""
    y = np.zeros(int(seconds * sr), np.float32)
    n = int(0.02 * sr)
    burst = 0.8 * np.sin(2 * np.pi * 1000 * np.arange(n) / sr) * np.exp(-np.arange(n) / (0.005 * sr))
    for b in np.arange(start, seconds - 0.05, 60 / bpm):
        i = int(b * sr)
        y[i:i + n] += burst[: len(y) - i]
    return y


# --- beats ---------------------------------------------------------------------------------


def test_detect_beats_on_a_click_track():
    tempo, beats = detect_beats(clicks(120.0), SR)
    assert np.median(np.diff(beats)) == pytest.approx(0.5, abs=0.03)
    assert tempo == pytest.approx(120, rel=0.05)
    # beats land on the clicks (within a couple of analysis frames)
    grid = 0.25 + 0.5 * np.round((beats - 0.25) / 0.5)
    assert np.abs(beats - grid).max() < 0.05


def test_bpm_override_fixes_a_half_tempo_lock():
    tempo, beats, how = song_beats(clicks(120.0), SR, 12.0, bpm=60.0)
    assert tempo == 60.0 and how == "fixed-bpm"
    assert np.median(np.diff(beats)) == pytest.approx(1.0, abs=0.05)


def test_silent_audio_needs_bpm_and_then_uses_an_even_grid():
    silent = np.zeros(SR * 5, np.float32)
    with pytest.raises(ValueError, match="--bpm"):
        song_beats(silent, SR, 5.0)
    with pytest.raises(ValueError, match="--bpm"):
        song_beats(None, SR, 5.0)
    tempo, beats, how = song_beats(None, SR, 5.0, bpm=120)
    assert how == "grid" and tempo == 120
    assert np.allclose(beats, np.arange(0, 5.0001, 0.5))


def test_even_beats_includes_end_and_shift_drops_outside():
    assert np.allclose(even_beats(120, 1.0, 3.0), [1.0, 1.5, 2.0, 2.5, 3.0])
    assert np.allclose(shift_beats(np.array([0.1, 1.0, 2.9]), -0.2, 3.0), [0.8, 2.7])
    assert np.allclose(shift_beats(np.array([0.1, 1.0, 2.9]), 0.05, 3.0), [0.15, 1.05, 2.95])


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not on PATH")
def test_load_audio_from_a_video(tmp_path):
    path = tmp_path / "a.mp4"
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=black:size=64x64:rate=10:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(path)], check=True)
    y = load_audio(path)
    assert y is not None and abs(len(y) / SR - 2.0) < 0.1 and np.abs(y).max() > 0.05
    silent = tmp_path / "v.mp4"
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=black:size=64x64:rate=10:duration=1",
                    "-c:v", "libx264", str(silent)], check=True)
    assert load_audio(silent) is None


# --- segmentation --------------------------------------------------------------------------


def test_one_move_per_two_beats_and_beats_per_move():
    beats = np.arange(0, 5.01, 0.5)  # 11 beats
    moves = beat_moves(beats)
    assert [(m["start"], m["end"]) for m in moves] == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    assert all(m["source"] == "beats" for m in moves)
    four = beat_moves(beats, 4)
    assert [(m["start"], m["end"]) for m in four] == [(0, 2), (2, 4)]  # leftover partial dropped
    with pytest.raises(ValueError):
        beat_moves(beats, 0)


def test_make_moves_numbers_from_zero():
    moves = make_moves(np.arange(0, 4.01, 0.5), 4.0, {}, 2)
    assert [m["id"] for m in moves] == [0, 1, 2, 3]
    assert list(moves[0]) == ["id", "start", "end", "source"]


# --- popups --------------------------------------------------------------------------------


FPS = 60.0


def region(seconds=20.0, fps=FPS, level=30.0, noise=1.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    return t, level + rng.normal(0, noise, len(t))


def add_popup(t, b, at, height=130.0, fade_s=1.0, ramp_frames=1):
    """Like the real ones: a burst that jumps up within a frame or two, then fades out. The
    popup covers what was there before (the brightness becomes max(old, popup))."""
    dt = t - at
    rampup = np.clip((dt + 1 / FPS) * FPS / ramp_frames, 0, 1)
    pop = np.where(dt >= -1 / FPS * ramp_frames, height * rampup * np.exp(-np.clip(dt, 0, None) / (fade_s / 3)), 0)
    base = np.median(b)
    return np.maximum(b, base + pop)


def signals(b):
    return np.r_[0, np.abs(np.diff(b))]


def check(t, b, truth, tol=2 / FPS):
    found = np.array(detect_popups(t, b, signals(b)))
    assert len(found) == len(truth), (found.round(3).tolist(), truth)
    assert np.abs(found - np.array(truth)).max() <= tol, (found.round(3).tolist(), truth)


def test_finds_separate_popups():
    t, b = region()
    truth = [2.0, 3.4, 5.0, 6.2, 9.9, 15.0]
    for p in truth:
        b = add_popup(t, b, p, fade_s=0.6)
    check(t, b, truth)


def test_back_to_back_popups_while_the_previous_is_still_visible():
    # the case the old baseline detector missed: the region never goes dark between popups
    t, b = region()
    truth = list(np.arange(1.0, 18.0, 1.25))
    for p in truth:
        b = add_popup(t, b, p, fade_s=2.0)
    assert b[int(3.2 * FPS)] > 60  # still bright just before the next popup
    check(t, b, truth)


def test_one_beat_moves_popups_half_a_second_apart():
    t, b = region()
    truth = list(np.round(np.arange(2.0, 8.0, 0.47), 3))
    for p in truth:
        b = add_popup(t, b, p, height=150, fade_s=1.2)
    check(t, b, truth)


def test_dim_good_popup_is_found():
    t, b = region(level=13.0)
    b = add_popup(t, b, 4.0, height=28.0)
    check(t, b, [4.0])


def test_ignores_noise_drift_and_fade_in():
    t, b = region()
    b = b + 30 * np.sin(2 * np.pi * t / 15)  # slow lighting drift
    assert detect_popups(t, b, signals(b)) == []
    # the song fading in from black: steady 15-level steps every other frame for 1 s
    fade = np.clip((t - 1.0) / 1.0, 0, 1) * 120
    b2 = region()[1] + np.floor(fade / 15) * 15
    assert detect_popups(t, b2, signals(b2)) == []


def test_star_burst_on_a_popup_already_on_screen_is_ignored():
    t, b = region()
    b = add_popup(t, b, 3.0, height=165, fade_s=1.5)
    # 0.5 s later a smaller burst (0.35x the rise, lower peak) plays on top of the same popup
    burst = (t >= 3.5) & (t < 3.65)
    b[burst] += 55
    check(t, b, [3.0])


def test_burst_that_dips_and_recovers_is_ignored():
    t, b = region(level=200.0)
    b = add_popup(t, b, 3.0, height=25, fade_s=5.0)
    # as on Maps: one frame dips to 162, then it recovers over ~5 frames to where it was
    # (measured: 198, 200, 162, 179, 191, 197, 200, 202)
    i = int(3.6 * FPS)
    b[i:i + 6] = b[i:i + 6] - np.array([40, 23, 11, 5, 2, 0])
    check(t, b, [3.0])


def test_flickering_popup_counts_once():
    t, b = region()
    b = add_popup(t, b, 4.0, fade_s=1.0)
    k = int(4.2 * FPS)
    b[k] -= 100  # one dark frame
    check(t, b, [4.0])


def test_onset_is_the_first_frame_of_a_two_frame_jump():
    # 30 fps content doubled to 60 fps: the jump is spread over two frames
    t, b = region()
    b = add_popup(t, b, 5.0, ramp_frames=2)
    found = detect_popups(t, b, signals(b))
    assert len(found) == 1 and abs(found[0] - 5.0) <= 1.5 / FPS


def test_popup_moves_subtract_delay_and_fill_gaps_with_beats():
    beats = np.arange(0, 20.01, 0.5)
    base = beat_moves(beats)  # 1 s moves
    popups = [5.3, 6.3, 12.3, 13.3]
    moves = popup_moves(popups, 0.3, base, 20.0, PopupConfig(max_move_s=4.0))
    pop = [(m["start"], m["end"]) for m in moves if m["source"] == "popups"]
    # 6.0 -> 12.0 is longer than max_move_s, so the 12.0 move gets the typical 1 s length
    assert pop == [(4.0, 5.0), (5.0, 6.0), (11.0, 12.0), (12.0, 13.0)]
    beatm = [(m["start"], m["end"]) for m in moves if m["source"] == "beats"]
    # beat moves fill the gap between popups (a missed popup) but not the intro or outro
    assert beatm == [(6.0, 7.0), (7.0, 8.0), (8.0, 9.0), (9.0, 10.0), (10.0, 11.0)]
    for x, y in zip(moves, moves[1:]):
        assert x["end"] <= y["start"]


def test_no_popups_at_all_keeps_beat_moves():
    base = beat_moves(np.arange(0, 5.01, 0.5))
    assert popup_moves([], 0.3, base, 5.0) == base


def test_popup_far_from_the_previous_starts_a_typical_length_move():
    base = beat_moves(np.arange(0, 30.01, 0.5))
    moves = popup_moves([3.3, 20.3], 0.3, base, 30.0, PopupConfig(max_move_s=4.0))
    pop = [(m["start"], m["end"]) for m in moves if m["source"] == "popups"]
    assert pop == [(2.0, 3.0), (19.0, 20.0)]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not on PATH")
def test_region_signal_and_popup_detection_on_a_real_video(tmp_path):
    path = tmp_path / "popups.mp4"
    # a white box appears in the top-right corner at 1, 2, 3, 4, 5 s for 0.3 s; noise elsewhere
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=5.5",
                    "-vf", "drawbox=x=240:y=0:w=80:h=60:color=black:t=fill,"
                           "drawbox=x=250:y=10:w=60:h=40:color=white:t=fill:enable='gte(t,1)*lt(mod(t,1),0.3)'",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    t, b, d = region_signal(path, parse_region("240,0,80,60"))
    assert len(t) == 165 and t[1] == pytest.approx(1 / 30)
    found = detect_popups(t, b, d)
    assert np.allclose(found, [1, 2, 3, 4, 5], atol=1 / 30 + 1e-6)


def test_parse_region():
    assert parse_region("1,2,3,4") == (1, 2, 3, 4)
    for bad in ("1,2,3", "0,0,0,5", "-1,0,5,5"):
        with pytest.raises(ValueError):
            parse_region(bad)


# --- manual overrides ----------------------------------------------------------------------


BASE = beat_moves(np.arange(0, 6.01, 0.5))  # (0,1) (1,2) ... (5,6)


def test_edit_move_by_time_marks_manual():
    out = apply_edits(BASE, [{"at": 2.5, "start": 2.2, "end": 2.9}, {"at": 4.1, "end": 4.6}])
    assert out[2] == {"start": 2.2, "end": 2.9, "source": "manual"}
    assert out[4] == {"start": 4.0, "end": 4.6, "source": "manual"}
    assert all(m["source"] == "beats" for i, m in enumerate(out) if i not in (2, 4))


def test_delete_and_add_moves():
    out = apply_edits(BASE, [{"at": 1.0, "delete": True}, {"start": 6.2, "end": 7.0}])
    assert [(m["start"], m["end"], m["source"]) for m in out][:2] == [(0, 1, "beats"), (2, 3, "beats")]
    assert out[-1] == {"start": 6.2, "end": 7.0, "source": "manual"}
    assert len(out) == len(BASE)


def test_edits_refer_to_the_unedited_moves():
    # the second edit's "at" is inside the ORIGINAL move 3 even though the first edit moved move 2
    out = apply_edits(BASE, [{"at": 2.5, "end": 2.8}, {"at": 3.1, "start": 2.9}])
    assert (out[2]["end"], out[3]["start"]) == (2.8, 2.9)


@pytest.mark.parametrize("edits, match", [
    ([{"at": 2.5, "end": 3.5}], "overlaps"),
    ([{"start": 0.5, "end": 0.8}], "overlaps"),
    ([{"at": 99, "end": 100}], "no move contains"),
    ([{"at": 2.5}], "start and/or end"),
    ([{"start": 7}], "needs start and end"),
    ([{"at": 2.5, "start": 2.9, "end": 2.6}], "start before"),
])
def test_bad_edits_are_errors(edits, match):
    with pytest.raises(ValueError, match=match):
        apply_edits(BASE, edits)


def test_excluded_moves_are_marked_and_kept():
    out = apply_excludes(BASE, [[1.5, 2.2], [5.0, 5.01]])
    ex = [i for i, m in enumerate(out) if m.get("excluded")]
    assert ex == [1, 2, 5]  # (1,2) and (2,3) overlap the first range, (5,6) the second
    assert len(out) == len(BASE)
    assert "excluded" not in out[0]
    # touching a range at a boundary is not overlapping
    assert not any(m.get("excluded") for m in apply_excludes(BASE, [[3.0, 3.0001]])[:3])
    with pytest.raises(ValueError):
        apply_excludes(BASE, [[2, 1]])


def test_make_moves_applies_all_overrides():
    ov = {"moves": [{"at": 0.5, "delete": True}], "exclude": [[2.0, 3.0]]}
    moves = make_moves(np.arange(0, 6.01, 0.5), 6.0, ov, 2)
    assert [m["id"] for m in moves] == list(range(5))
    assert moves[0]["start"] == 1.0
    assert [m.get("excluded", False) for m in moves] == [False, True, False, False, False]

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


def popup_signals(popups, seconds=20.0, fps=30.0, length=0.4, seed=0):
    """Region brightness/diff of a dark, noisy background with bright popups appearing."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    b = 40 + rng.normal(0, 1.5, len(t))
    for p in popups:
        on = (t >= p) & (t < p + length)
        b[on] += 120
    d = np.r_[0, np.abs(np.diff(b))]
    return t, b, d


def test_detect_popups_finds_appearances_only():
    truth = [2.0, 3.4, 5.0, 6.2, 9.9, 15.0]
    t, b, d = popup_signals(truth)
    found = detect_popups(t, b, d)
    assert len(found) == len(truth)
    assert np.abs(np.array(found) - truth).max() <= 1 / 30 + 1e-9


def test_detect_popups_ignores_noise_and_slow_lighting_changes():
    t, b, d = popup_signals([])
    b = b + 30 * np.sin(2 * np.pi * t / 15)  # slow drift, no popups
    d = np.r_[0, np.abs(np.diff(b))]
    assert detect_popups(t, b, d) == []


def test_flickering_popup_counts_once():
    t, b, d = popup_signals([4.0])
    b[(t > 4.2) & (t < 4.25)] -= 120  # popup flickers off for one frame
    d = np.r_[0, np.abs(np.diff(b))]
    assert len(detect_popups(t, b, d)) == 1


def test_popup_moves_subtract_delay_and_fall_back_to_beats():
    beats = np.arange(0, 20.01, 0.5)
    base = beat_moves(beats)  # 1 s moves
    popups = [5.3, 6.3, 7.8]  # popups only in 5..8 s
    moves = popup_moves(popups, 0.3, base, 20.0)
    pop = [m for m in moves if m["source"] == "popups"]
    assert [(m["start"], m["end"]) for m in pop] == [(4.0, 5.0), (5.0, 6.0), (6.0, 7.5)]
    beatm = [m for m in moves if m["source"] == "beats"]
    assert beatm[0]["start"] == 0.0 and beatm[-1]["end"] == 20.0
    assert not any(b["start"] < p["end"] and b["end"] > p["start"] for b in beatm for p in pop)
    for a, b in zip(moves, moves[1:]):
        assert a["end"] <= b["start"]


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

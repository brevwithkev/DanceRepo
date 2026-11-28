"""Beats and move boundaries for a map (Phase 2B).

Pure functions (tested) plus three I/O helpers: load_audio (ffmpeg), detect_beats (librosa) and
region_signal (OpenCV). Every time is song time in seconds of the normalized video.

Moves are built in this order:
  1. beats: librosa beat_track (or --bpm), shifted by the overrides' offset_s
  2. base moves: one per --beats-per-move beats, or popup moves where --popups finds a popup
     (beat moves fill the stretches without popups)
  3. manual edits from the overrides' "moves" list (source "manual")
  4. "excluded": true on every move overlapping an overrides "exclude" range
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import config
from .config import PopupConfig

ROUND = 3


# --- audio / beats ------------------------------------------------------------------------


def load_audio(video: Path, sr: int = config.AUDIO_SR) -> np.ndarray | None:
    """Mono float32 samples at sr, or None if the file has no audio stream."""
    from .normalize import _tool, probe

    if not any(s.get("codec_type") == "audio" for s in probe(video)["streams"]):
        return None
    pcm = subprocess.run(
        [_tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:a:0", "-vn",
         "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def detect_beats(y: np.ndarray, sr: int, bpm: float | None = None) -> tuple[float, np.ndarray]:
    """librosa beat tracking. With bpm, the tempo is fixed and beats are still aligned to onsets."""
    import librosa

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, bpm=bpm, units="time")
    tempo = float(np.atleast_1d(tempo)[0]) if bpm is None else float(bpm)
    return tempo, np.asarray(beats, dtype=float)


def even_beats(bpm: float, start: float, end: float) -> np.ndarray:
    """A beat grid at bpm from start up to end (inclusive)."""
    step = 60.0 / bpm
    return start + step * np.arange(int(np.floor((end - start) / step + 1e-9)) + 1)


def song_beats(y: np.ndarray | None, sr: int, duration: float, bpm: float | None = None
               ) -> tuple[float, np.ndarray, str]:
    """(bpm, beats, how). how is "detected", "fixed-bpm" (beat_track with the given tempo) or
    "grid" (an even grid at the given tempo, used when the audio has no usable beats)."""
    if y is None or not np.any(np.abs(y) > 1e-4):
        if bpm is None:
            raise ValueError("the video has no (audible) audio: pass --bpm to use an even beat grid")
        return float(bpm), even_beats(bpm, 0.0, duration), "grid"
    tempo, beats = detect_beats(y, sr, bpm)
    if bpm is None:
        if len(beats) < 2:
            raise ValueError("no beats detected: pass --bpm")
        return tempo, beats, "detected"
    expected = duration * bpm / 60.0
    if len(beats) < config.MIN_BEAT_COVERAGE * expected:
        start = float(beats[0]) if len(beats) else 0.0
        return float(bpm), even_beats(bpm, start, duration), "grid"
    return float(bpm), beats, "fixed-bpm"


def shift_beats(beats: np.ndarray, offset: float, duration: float) -> np.ndarray:
    """Add offset_s and keep beats inside 0..duration."""
    b = np.asarray(beats, dtype=float) + offset
    return b[(b >= 0) & (b <= duration + 1e-9)]


# --- moves --------------------------------------------------------------------------------


def _move(start: float, end: float, source: str) -> dict:
    return {"start": round(float(start), ROUND), "end": round(float(end), ROUND), "source": source}


def beat_moves(beats: np.ndarray, beats_per_move: int = config.BEATS_PER_MOVE) -> list[dict]:
    """One move per beats_per_move beats, from the first beat; a leftover partial move is dropped."""
    if beats_per_move < 1:
        raise ValueError("--beats-per-move must be >= 1")
    b = list(beats)
    return [_move(b[i], b[i + beats_per_move], "beats") for i in range(0, len(b) - beats_per_move, beats_per_move)]


def popup_features(times: np.ndarray, brightness: np.ndarray, diff: np.ndarray,
                   cfg: PopupConfig = PopupConfig()) -> dict:
    """Per-frame features for detect_popups (all in gray levels, windows in seconds via cfg).

    rise: brightness now minus the minimum over the last rise_window_s (a sharp jump).
    peak: highest brightness over the next peak_window_s (what the popup reaches).
    net:  peak minus the median level before the jump (pre_from_s..pre_to_s ago). A burst that
          only recovers from a dip it caused itself has a high rise but ~0 net gain.
    dmax: largest frame difference within diff_window_s.
    """
    t = np.asarray(times, float)
    b = np.asarray(brightness, float)
    d = np.asarray(diff, float)
    n = len(t)
    fps = 1.0 / float(np.median(np.diff(t)))

    def frames(s: float) -> int:
        return max(1, int(round(s * fps)))

    k, dk, a = frames(cfg.rise_window_s), frames(cfg.diff_window_s), frames(cfg.peak_window_s)
    p0, p1 = frames(cfg.pre_from_s), frames(cfg.pre_to_s)
    rise, peak, net, dmax = (np.zeros(n) for _ in range(4))
    for i in range(n):
        if i:
            rise[i] = b[i] - b[max(0, i - k):i].min()
        peak[i] = b[i:i + a + 1].max()
        pre = b[max(0, i - p0):max(1, i - p1 + 1)]
        net[i] = peak[i] - float(np.median(pre))
        dmax[i] = d[max(0, i - dk):i + dk + 1].max()
    return {"fps": fps, "k": k, "rise": rise, "peak": peak, "net": net, "dmax": dmax}


def detect_popups(times: np.ndarray, brightness: np.ndarray, diff: np.ndarray,
                  cfg: PopupConfig = PopupConfig()) -> list[float]:
    """Times at which a popup APPEARS in the region.

    brightness: mean gray level of the region per video frame; diff: mean absolute difference
    from the previous frame.

    1. Candidates: a sharp brightness rise (>= rise_min within rise_window_s) with a frame
       difference spike, that also leaves the region brighter than before (net >= rise_min).
       The region does not need to go dark first, so back-to-back popups (the next arriving
       while the previous still fades) are found.
    2. Within nms_s only the strongest rise counts (one popup animation = one onset).
    3. A candidate within follow_s AFTER a kept popup is dropped when it is both much weaker
       and dimmer than that popup: the star-earned burst decorating a popup already on screen.
       (Real popups 0.45 s apart, in one-beat moves, rise and peak about as high as the last.)
    4. A candidate whose region keeps getting brighter well after the jump (late_ratio of its
       net gain, before the next popup) is a fade-in, not a popup.
    """
    t = np.asarray(times, float)
    b = np.asarray(brightness, float)
    if len(t) < 3:
        return []
    f = popup_features(t, b, diff, cfg)
    rise, peak, net, k, fps = f["rise"], f["peak"], f["net"], f["k"], f["fps"]
    cand = np.flatnonzero((rise >= cfg.rise_min) & (f["dmax"] >= cfg.diff_min) & (net >= cfg.rise_min))
    kept: list[int] = []
    for i in cand[np.argsort(-rise[cand], kind="stable")]:
        if all(abs(t[i] - t[j]) >= cfg.nms_s for j in kept):
            kept.append(int(i))
    kept.sort()
    out: list[int] = []
    for i in kept:
        if out:
            j = out[-1]
            if (t[i] - t[j] < cfg.follow_s and rise[i] < cfg.follow_rise_ratio * rise[j]
                    and peak[i] < cfg.follow_peak_ratio * peak[j]):
                continue
        out.append(i)
    final: list[int] = []
    for n_, i in enumerate(out):
        lo = i + int(round(cfg.late_from_s * fps))
        hi = i + int(round(cfg.late_to_s * fps))
        if n_ + 1 < len(out):  # stop before the next popup
            hi = min(hi, out[n_ + 1] - int(round(cfg.late_margin_s * fps)))
        if hi > lo and b[lo:hi].max() - peak[i] > cfg.late_ratio * net[i]:
            continue
        final.append(i)
    onsets = []
    for i in final:
        # the rise peaks up to k frames after the popup starts: report the first frame of the jump
        lo = max(1, i - k + 1)
        steps = b[lo:i + 1] - b[lo - 1:i]
        big = np.flatnonzero(steps >= cfg.onset_fraction * rise[i])
        onsets.append(float(t[lo + big[0]] if big.size else t[i]))
    return onsets


def popup_moves(popups: list[float], delay: float, base: list[dict], duration: float,
                cfg: PopupConfig = PopupConfig()) -> list[dict]:
    """Moves ending `delay` before each popup; beat moves fill the gaps between popup moves.

    A popup move starts where the previous popup move ended if that is at most max_move_s
    earlier; otherwise it gets the typical beat-move length.
    """
    typical = float(np.median([m["end"] - m["start"] for m in base])) if base else 1.0
    ends = sorted(e for e in (p - delay for p in popups) if 0 < e <= duration + 1e-9)
    out: list[dict] = []
    prev = None
    for e in ends:
        s = prev if prev is not None and e - prev <= cfg.max_move_s else max(0.0, e - typical)
        if prev is not None:
            s = max(s, prev)
        if e - s >= 0.2:
            out.append(_move(s, e, "popups"))
            prev = e
    if not out:
        return list(base)  # no popups at all: plain beat moves
    # Beat moves fill missed popups BETWEEN the first and last popup move only: before the first
    # and after the last popup the coach isn't dancing a scored move (intro/outro).
    lo, hi = out[0]["start"], out[-1]["end"]
    kept = [m for m in base if m["start"] >= lo and m["end"] <= hi
            and not any(m["start"] < p["end"] and m["end"] > p["start"] for p in out)]
    return sorted(out + kept, key=lambda m: m["start"])


def apply_edits(moves: list[dict], edits: list[dict]) -> list[dict]:
    """Manual move edits from the overrides file. Every edited or added move gets source "manual".

      {"at": 41.2, "start": 40.9, "end": 42.0}  change the move containing t=41.2 (either bound optional)
      {"at": 50.0, "delete": true}              remove the move containing t=50.0
      {"start": 60.0, "end": 61.5}              add a move

    "at" refers to the moves BEFORE any edit (beats/popups), so edits don't depend on each other.
    """
    out = [dict(m) for m in moves]
    original = [(m["start"], m["end"]) for m in moves]
    drop: set[int] = set()
    added: list[dict] = []
    for n, e in enumerate(edits):
        if not isinstance(e, dict):
            raise ValueError(f"overrides moves[{n}] must be an object")
        if "at" in e:
            at = float(e["at"])
            hits = [i for i, (s, en) in enumerate(original) if s <= at < en]
            if not hits:
                raise ValueError(f"overrides moves[{n}]: no move contains at={at}")
            i = hits[0]
            if e.get("delete"):
                drop.add(i)
                continue
            if "start" not in e and "end" not in e:
                raise ValueError(f"overrides moves[{n}]: give start and/or end, or delete: true")
            m = out[i]
            out[i] = _move(e.get("start", m["start"]), e.get("end", m["end"]), "manual")
        else:
            if "start" not in e or "end" not in e:
                raise ValueError(f"overrides moves[{n}]: a new move needs start and end (or use 'at')")
            added.append(_move(e["start"], e["end"], "manual"))
    result = sorted([m for i, m in enumerate(out) if i not in drop] + added, key=lambda m: m["start"])
    for a, b in zip(result, result[1:]):
        if b["start"] < a["end"]:
            raise ValueError(f"overrides: move {a['start']}-{a['end']} overlaps {b['start']}-{b['end']}")
    for m in result:
        if not m["start"] < m["end"]:
            raise ValueError(f"overrides: move {m['start']}-{m['end']} must start before it ends")
    return result


def apply_excludes(moves: list[dict], ranges) -> list[dict]:
    """Mark moves overlapping any [start, end] range as excluded (shown, not scored)."""
    rs = []
    for r in ranges or []:
        a, b = float(r[0]), float(r[1])
        if not a < b:
            raise ValueError(f"overrides exclude range {r} must be [start, end] with start < end")
        rs.append((a, b))
    out = []
    for m in moves:
        m = {k: v for k, v in m.items() if k != "excluded"}
        if any(m["start"] < b and m["end"] > a for a, b in rs):
            m["excluded"] = True
        out.append(m)
    return out


def finalize(moves: list[dict]) -> list[dict]:
    """Sort and number moves 0..n-1, with id first."""
    return [{"id": i, **m} for i, m in enumerate(sorted(moves, key=lambda m: m["start"]))]


def make_moves(beats: np.ndarray, duration: float, ov: dict, beats_per_move: int,
               popups: list[float] | None = None, popup_delay: float = config.POPUP_DELAY_S) -> list[dict]:
    """Beats (already offset) -> final numbered moves with the overrides' edits and excludes."""
    moves = beat_moves(beats, beats_per_move)
    if popups is not None:
        moves = popup_moves(popups, popup_delay, moves, duration)
    moves = apply_edits(moves, ov.get("moves") or [])
    moves = apply_excludes(moves, ov.get("exclude"))
    return finalize(moves)


# --- popup region signal (video I/O) ------------------------------------------------------


def parse_region(s: str) -> tuple[int, int, int, int]:
    parts = [int(round(float(p))) for p in s.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0 or parts[0] < 0 or parts[1] < 0:
        raise ValueError("--popups must be x,y,w,h with w,h > 0 (pixels of the normalized video)")
    return tuple(parts)  # type: ignore[return-value]


def region_signal(video: Path, region: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, mean brightness, mean abs frame difference) of the region for every video frame."""
    import cv2

    from .extract import as_fraction, frame_time

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    fps = as_fraction(cap.get(cv2.CAP_PROP_FPS))
    x, y, w, h = region
    times, bright, diff = [], [], []
    prev = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        roi = frame[min(y, H - 1):min(y + h, H), min(x, W - 1):min(x + w, W)]
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        times.append(frame_time(i, fps))
        bright.append(float(g.mean()))
        diff.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
        i += 1
    cap.release()
    return np.array(times), np.array(bright), np.array(diff)

"""Normalization end to end with real ffmpeg on tiny synthetic clips generated into tmp_path."""

import json
import shutil
import subprocess
from fractions import Fraction

import pytest

from mapper import overrides
from mapper.normalize import choose_fps, first_frame_time, normalize, probe

FFMPEG = shutil.which("ffmpeg")


def make_raw(path, seconds=4, offset=1.5):
    """A VFR VP9/Opus WebM that starts at t=offset, like a messy download."""
    subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=30:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         # drop every 3rd frame and keep original timestamps -> variable frame rate
         "-vf", "select='not(eq(mod(n\\,3)\\,2))'", "-fps_mode", "vfr",
         "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-b:v", "200k",
         "-c:a", "libopus", "-output_ts_offset", str(offset), str(path)],
        check=True,
    )
    return path


@pytest.fixture
def raw(tmp_path):
    return make_raw(tmp_path / "Some Song, Artist.webm")


def _video_stream(path):
    return next(s for s in probe(path)["streams"] if s["codec_type"] == "video")


def test_raw_fixture_really_starts_late(raw):
    assert first_frame_time(raw) >= 1.0


def test_normalized_first_frame_is_zero_and_cfr_h264(raw, tmp_path):
    out = normalize(raw, videos_dir=tmp_path / "videos", maps_dir=tmp_path / "maps")
    assert out.name == "some-song-artist.mp4"
    assert first_frame_time(out) == 0.0
    info = probe(out)
    v = _video_stream(out)
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"
    assert a["codec_name"] == "aac"
    assert Fraction(v["avg_frame_rate"]) == Fraction(v["r_frame_rate"])  # constant frame rate
    assert abs(float(a.get("start_time", 0))) < 0.05
    # no trim given and none saved: the overrides file is not created
    assert not overrides.overrides_path("some-song-artist", tmp_path / "maps").exists()


def test_trim_is_saved_and_reused(raw, tmp_path):
    vids, maps = tmp_path / "videos", tmp_path / "maps"
    overrides.update("some-song-artist", {"bpm": 120.0}, maps)
    out = normalize(raw, start=0.5, end=2.5, videos_dir=vids, maps_dir=maps)
    saved = json.loads(overrides.overrides_path("some-song-artist", maps).read_text())
    assert saved == {"bpm": 120.0, "trim_start_s": 0.5, "trim_end_s": 2.5}
    assert first_frame_time(out) == 0.0
    dur = float(probe(out)["format"]["duration"])
    assert dur == pytest.approx(2.0, abs=0.1)
    out.unlink()
    out2 = normalize(raw, videos_dir=vids, maps_dir=maps)  # reuses the saved trim
    assert float(probe(out2)["format"]["duration"]) == pytest.approx(2.0, abs=0.1)


def test_downscales_to_1080(tmp_path):
    raw = tmp_path / "big.mp4"
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=2560x1440:rate=25:duration=0.4", "-c:v", "libx264",
                    "-preset", "ultrafast", str(raw)], check=True)
    out = normalize(raw, song_id="big", videos_dir=tmp_path / "v", maps_dir=tmp_path / "m")
    v = _video_stream(out)
    assert (v["width"], v["height"]) == (1920, 1080)
    assert Fraction(v["avg_frame_rate"]) == 25
    assert first_frame_time(out) == 0.0


def test_bad_trim_rejected(raw, tmp_path):
    with pytest.raises(ValueError):
        normalize(raw, start=3.0, end=2.0, videos_dir=tmp_path / "v", maps_dir=tmp_path / "m")


def test_choose_fps():
    assert choose_fps("30000/1001", "30000/1001") == Fraction(30000, 1001)
    assert choose_fps("2997/100", "30/1") == Fraction(30000, 1001)
    assert choose_fps("20/1", "20/1") == 20
    assert choose_fps("120/1", "120/1") == 60
    assert choose_fps("0/0", "0/0") == 30


def test_song_id_from_name():
    assert overrides.song_id_from_name("Good Feeling, Flo Rida MEGASTAR.mp4") == "good-feeling-flo-rida-megastar"

"""Map schema validation, the size limit and the contract fixture."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from mapper import config
from mapper.build import assemble_map
from mapper.contract import FIXTURE, build_contract_map, contract_text
from mapper.extract import poses_dict
from mapper.landmarks import N, NAMES
from mapper.moves import beat_moves, even_beats, finalize
from mapper.schema import SCHEMA_VERSION, check_map, dumps_map, validate_map

FIXTURES = Path(__file__).parent / "fixtures"


def make_map(seconds=10.0, fps=15.0, bpm=120.0, seed=0, moves=None):
    rng = np.random.default_rng(seed)
    times = np.arange(int(seconds * fps)) / fps
    frames = [{"t": round(float(t), 3),
               "world": np.round(rng.uniform(-0.999, 0.999, (N, 3)), 3).tolist(),
               "vis": np.round(rng.uniform(0, 1, N), 2).tolist()} for t in times]
    poses = poses_dict("song", "song.mp4", "heavy", None, fps, seconds, frames, {}, [])
    beats = even_beats(bpm, 0.0, seconds)
    mv = moves if moves is not None else finalize(beat_moves(beats))
    return assemble_map("song", poses, bpm, beats, mv, {"title": "Song", "artist": "Artist"})


def test_valid_map_passes():
    m = make_map()
    assert validate_map(m) == []
    assert m["schema_version"] == SCHEMA_VERSION
    assert list(m) == ["schema_version", "song_id", "title", "artist", "video_file", "mapper", "duration_s",
                       "mirrored", "landmark_order", "frames", "beats", "bpm", "moves"]
    assert json.loads(check_map(m)) == m


def _broken(fn):
    m = make_map()
    fn(m)
    return validate_map(m)


@pytest.mark.parametrize("name, fn, match", [
    ("no version", lambda m: m.pop("schema_version"), "schema_version"),
    ("old version", lambda m: m.update(schema_version=0), "schema_version"),
    ("no moves", lambda m: m.update(moves=[]), "moves must be a non-empty"),
    ("no frames", lambda m: m.update(frames=[]), "frames must be a non-empty"),
    ("32 landmarks", lambda m: m["frames"][3]["world"].pop(), r"frames\[3\].world"),
    ("2d landmark", lambda m: m["frames"][3]["world"][5].pop(), r"frames\[3\].world"),
    ("32 vis", lambda m: m["frames"][4]["vis"].pop(), r"frames\[4\].vis"),
    ("vis > 1", lambda m: m["frames"][4]["vis"].__setitem__(0, 1.5), r"frames\[4\].vis"),
    ("nan", lambda m: m["frames"][4]["world"][0].__setitem__(0, float("nan")), r"frames\[4\].world"),
    ("unsorted frames", lambda m: m["frames"].__setitem__(slice(5, 7), m["frames"][6:4:-1]), "not after"),
    ("duplicate t", lambda m: m["frames"][6].update(t=m["frames"][5]["t"]), "not after"),
    ("frame past end", lambda m: m["frames"][-1].update(t=11.0), "outside"),
    ("start == end", lambda m: m["moves"][2].update(end=m["moves"][2]["start"]), "not before"),
    ("start > end", lambda m: m["moves"][2].update(start=9.9), "not before"),
    ("overlap", lambda m: m["moves"][3].update(start=m["moves"][2]["end"] - 0.1), "before the previous move ends"),
    ("move past end", lambda m: m["moves"][-1].update(end=10.5), "outside"),
    ("negative start", lambda m: m["moves"][0].update(start=-0.5), "outside"),
    ("bad source", lambda m: m["moves"][0].update(source="guess"), "source"),
    ("bad ids", lambda m: m["moves"][1].update(id=7), r"moves\[1\].id"),
    ("excluded not bool", lambda m: m["moves"][1].update(excluded="yes"), "excluded"),
    ("all excluded", lambda m: [mv.update(excluded=True) for mv in m["moves"]], "nothing to score"),
    ("not mirrored", lambda m: m.update(mirrored=False), "mirrored"),
    ("beats unsorted", lambda m: m.update(beats=[1.0, 0.5]), "beats"),
    ("no bpm", lambda m: m.update(bpm=0), "bpm"),
    ("artist number", lambda m: m.update(artist=3), "artist"),
])
def test_broken_maps_are_rejected(name, fn, match):
    errs = _broken(fn)
    assert errs, name
    assert any(__import__("re").search(match, e) for e in errs), errs


def test_check_map_raises_with_all_problems():
    m = make_map()
    m["moves"] = []
    m.pop("schema_version")
    with pytest.raises(ValueError) as e:
        check_map(m)
    assert "schema_version" in str(e.value) and "moves" in str(e.value)


def test_excluded_moves_and_null_artist_are_valid():
    m = make_map()
    m["moves"][1]["excluded"] = True
    m["artist"] = None
    assert validate_map(m) == []


def test_a_long_song_map_is_under_5_mb():
    # 5 minutes at the default 15 fps with worst-case-width numbers ("-0.123")
    m = make_map(seconds=300.0, fps=config.SAMPLE_FPS)
    size = len(dumps_map(m).encode())
    assert size < config.MAX_MAP_BYTES
    assert size == len(check_map(m).encode())


def test_oversized_map_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "MAX_MAP_BYTES", 10_000)
    with pytest.raises(ValueError, match="MB limit"):
        check_map(make_map())


# --- contract fixture ----------------------------------------------------------------------


def test_contract_fixture_is_up_to_date():
    assert FIXTURE == FIXTURES / "contract_map.json"
    assert FIXTURE.read_text(encoding="utf-8") == contract_text(), \
        "regenerate with: python -m mapper.contract"


def test_contract_map_is_valid_and_small():
    m = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert validate_map(m) == []
    assert m["mirrored"] is True
    assert FIXTURE.stat().st_size < 100_000
    assert [(mv["start"], mv["end"]) for mv in m["moves"]] == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]


def test_contract_coach_left_arm_is_the_maps_right_arm():
    """Coach raised their LEFT arm (+x, unmirrored) -> the map's RIGHT wrist is up, at -x."""
    m = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rw, lw, rs, ls = (NAMES.index(n) for n in ("right_wrist", "left_wrist", "right_shoulder", "left_shoulder"))
    first, last = m["frames"][0]["world"], m["frames"][-1]["world"]
    # arms down at the start
    assert first[rw][1] > first[rs][1] and first[lw][1] > first[ls][1]
    # at the end the map's RIGHT wrist is well above its shoulder, the left still hangs down
    assert last[rw][1] < last[rs][1] - 0.4
    assert last[lw][1] > last[ls][1] + 0.4
    # the raised arm is on the map's right side (-x), passing out to the side mid-move
    mid = m["frames"][22]["world"]  # t = 1.47 s
    assert mid[rw][0] < -0.5 and last[rs][0] < 0 < last[ls][0]
    assert all(v >= 0.5 for f in m["frames"] for v in f["vis"])
    assert m["mapper"]["clean"]["bad_joints"] == 0 and m["mapper"]["clean"]["filled_joints"] == 0


def test_contract_map_goes_through_the_real_mirror(monkeypatch):
    """Generated through extract.build_frames -> mirror.mirror, not a hand-written copy."""
    import mapper.extract as extract

    calls = []
    real = extract.mirror
    monkeypatch.setattr(extract, "mirror", lambda w, v: calls.append(1) or real(w, v))
    build_contract_map()
    assert calls

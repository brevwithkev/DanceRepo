import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def plays_dir(tmp_path, monkeypatch):
    d = tmp_path / "plays"
    monkeypatch.setenv("JD_PLAYS_DIR", str(d))
    return d


def test_post_stores_the_json_under_song_and_timestamp(plays_dir):
    body = {"song_id": "the-greatest", "results": {"total": 4718, "moves": [{"id": 0, "score": 71.5}]}}
    res = client.post("/api/plays", json=body)
    assert res.status_code == 201
    name = res.json()["file"]
    assert name.startswith("the-greatest-") and name.endswith(".json")
    assert json.loads((plays_dir / name).read_text(encoding="utf-8")) == body


def test_same_second_does_not_overwrite(plays_dir):
    names = {client.post("/api/plays", json={"song_id": "s", "n": i}).json()["file"] for i in range(3)}
    assert len(names) == 3
    assert sorted(json.loads((plays_dir / n).read_text())["n"] for n in names) == [0, 1, 2]


@pytest.mark.parametrize(
    "body",
    [
        [1, 2],
        {"results": {}},
        {"song_id": "../escape"},
        {"song_id": "Bad Id"},
        {"song_id": 5},
    ],
)
def test_rejects_bad_bodies(body, plays_dir):
    assert client.post("/api/plays", json=body).status_code == 422
    assert not plays_dir.exists() or not any(plays_dir.iterdir())


def test_rejects_non_json():
    res = client.post("/api/plays", content=b"not json", headers={"Content-Type": "application/json"})
    assert res.status_code == 422


def test_player_frames_are_stored_one_per_line_and_read_back_unchanged(plays_dir):
    with open(Path(__file__).parent / "fixtures" / "play_save_sample.json", encoding="utf-8") as f:
        body = json.load(f)
    assert len(body["playerFrames"]) == 72
    name = client.post("/api/plays", json=body).json()["file"]
    text = (plays_dir / name).read_text(encoding="utf-8")
    assert json.loads(text) == body
    lines = text.splitlines()
    start = lines.index(' "playerFrames": [')
    assert lines[start + 1].startswith('  {"t":') and lines[start + 73] == " ]" and lines[-1] == "}"
    # The rest stays indented (readable).
    assert ' "song_id": "sample-song",' in lines


def test_a_save_without_frames_is_stored_as_before(plays_dir):
    body = {"song_id": "s", "playerFrames": [], "a": {"b": 1}}
    name = client.post("/api/plays", json=body).json()["file"]
    assert json.loads((plays_dir / name).read_text(encoding="utf-8")) == body

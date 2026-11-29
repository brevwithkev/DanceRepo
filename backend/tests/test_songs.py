import json

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VIDEO = bytes(range(256)) * 40  # 10,240 bytes, every offset distinguishable
MAP = {"schema_version": 1, "song_id": "test-song", "frames": [], "moves": [{"id": 0, "start": 1.0, "end": 2.0}]}


@pytest.fixture(autouse=True)
def song_dirs(tmp_path, monkeypatch):
    maps = tmp_path / "maps"
    videos = tmp_path / "videos"
    maps.mkdir()
    videos.mkdir()
    (maps / "test-song.json").write_text(json.dumps(MAP))
    (videos / "test-song.mp4").write_bytes(VIDEO)
    monkeypatch.setenv("JD_MAPS_DIR", str(maps))
    monkeypatch.setenv("JD_VIDEOS_DIR", str(videos))
    return tmp_path


def test_map_is_served_as_json():
    res = client.get("/api/songs/test-song/map")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/json")
    assert res.json() == MAP


def test_video_full_request_is_200_with_accept_ranges():
    res = client.get("/api/songs/test-song/video")
    assert res.status_code == 200
    assert res.headers["content-type"] == "video/mp4"
    assert res.headers["accept-ranges"] == "bytes"
    assert res.content == VIDEO


def test_video_range_request_is_206_with_the_right_bytes():
    res = client.get("/api/songs/test-song/video", headers={"Range": "bytes=1000-1999"})
    assert res.status_code == 206
    assert res.content == VIDEO[1000:2000]
    assert res.headers["content-range"] == f"bytes 1000-1999/{len(VIDEO)}"
    assert res.headers["content-length"] == "1000"


def test_video_open_ended_and_suffix_ranges():
    tail = client.get("/api/songs/test-song/video", headers={"Range": "bytes=10000-"})
    assert tail.status_code == 206
    assert tail.content == VIDEO[10000:]
    last = client.get("/api/songs/test-song/video", headers={"Range": "bytes=-100"})
    assert last.status_code == 206
    assert last.content == VIDEO[-100:]


def test_unsatisfiable_range_is_416():
    res = client.get("/api/songs/test-song/video", headers={"Range": f"bytes={len(VIDEO) + 10}-"})
    assert res.status_code == 416


def test_unknown_song_is_404():
    assert client.get("/api/songs/nope/map").status_code == 404
    assert client.get("/api/songs/nope/video").status_code == 404


@pytest.mark.parametrize("song_id", ["..%2Fsecret", "Test-Song", "a.b", "-x"])
def test_bad_song_ids_are_rejected(song_id):
    assert client.get(f"/api/songs/{song_id}/map").status_code in (404, 422)
    assert client.get(f"/api/songs/{song_id}/video").status_code in (404, 422)


def test_songs_only_under_api():
    assert client.get("/songs/test-song/map").status_code == 404

import json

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

import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_unset_setting_is_404():
    assert client.get("/api/settings/latency_ms").status_code == 404


def test_put_then_get_latency():
    res = client.put("/api/settings/latency_ms", json={"value": 212.6})
    assert res.status_code == 200
    assert res.json() == {"key": "latency_ms", "value": 213}  # stored as whole ms
    assert client.get("/api/settings/latency_ms").json() == {"key": "latency_ms", "value": 213}
    assert client.get("/api/settings").json() == {"latency_ms": 213}


def test_put_overwrites():
    client.put("/api/settings/latency_ms", json={"value": 100})
    client.put("/api/settings/latency_ms", json={"value": -40})
    assert client.get("/api/settings/latency_ms").json()["value"] == -40


def test_persisted_in_sqlite_settings_table(temp_db):
    client.put("/api/settings/latency_ms", json={"value": 180})
    with sqlite3.connect(temp_db) as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    assert rows == [("latency_ms", "180")]


@pytest.mark.parametrize("value", ["200", None, True, 5000, -900, [200]])
def test_latency_rejects_bad_values(value):
    res = client.put("/api/settings/latency_ms", json={"value": value})
    assert res.status_code == 422
    assert client.get("/api/settings/latency_ms").status_code == 404


def test_put_then_get_audio_output_latency():
    res = client.put("/api/settings/audio_output_latency_ms", json={"value": 41.4})
    assert res.json() == {"key": "audio_output_latency_ms", "value": 41}
    client.put("/api/settings/latency_ms", json={"value": 120})
    assert client.get("/api/settings").json() == {"audio_output_latency_ms": 41, "latency_ms": 120}


@pytest.mark.parametrize("value", ["40", None, False, -1, 2500, float("inf")])
def test_audio_output_latency_rejects_bad_values(value):
    body = '{"value": Infinity}' if value == float("inf") else None
    if body:
        res = client.put("/api/settings/audio_output_latency_ms", content=body, headers={"Content-Type": "application/json"})
    else:
        res = client.put("/api/settings/audio_output_latency_ms", json={"value": value})
    assert res.status_code == 422
    assert client.get("/api/settings/audio_output_latency_ms").status_code == 404


def test_rejects_missing_body_and_bad_key():
    assert client.put("/api/settings/latency_ms", json={}).status_code == 422
    assert client.put("/api/settings/Bad-Key", json={"value": 1}).status_code == 422


def test_other_keys_store_json_values():
    client.put("/api/settings/model", json={"value": "lite"})
    assert client.get("/api/settings/model").json() == {"key": "model", "value": "lite"}


def test_settings_only_under_api():
    assert client.get("/settings/latency_ms").status_code == 404

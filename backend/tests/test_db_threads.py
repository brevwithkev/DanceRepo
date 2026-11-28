"""Regression: PUT /api/settings/* returned HTTP 500 under uvicorn with
"SQLite objects created in a thread can only be used in that same thread".

FastAPI runs a sync generator dependency (db.get_db) and a sync endpoint in separate
threadpool calls, so the connection is often created on one worker thread and used on
another. TestClient happened to reuse one thread, so the API tests never saw it. This test
does what uvicorn does: open the connection on one thread, use it on a different one.
"""

import threading

from app import db


def run_in_thread(fn):
    out: dict = {}

    def target():
        try:
            out["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised on the main thread
            out["error"] = e

    t = threading.Thread(target=target)
    t.start()
    t.join()
    if "error" in out:
        raise out["error"]
    return out.get("value")


def test_connection_from_dependency_is_usable_on_another_thread():
    gen = db.get_db()
    conn = run_in_thread(lambda: next(gen))  # dependency setup on worker thread A
    run_in_thread(lambda: db.put_setting(conn, "latency_ms", 180))  # endpoint on thread B
    assert run_in_thread(lambda: db.get_setting(conn, "latency_ms")) == 180
    run_in_thread(lambda: next(gen, None))  # teardown (close) on yet another thread

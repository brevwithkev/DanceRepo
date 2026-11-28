import pytest


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Every test gets its own SQLite file; tests never touch data/app.db."""
    path = tmp_path / "test.db"
    monkeypatch.setenv("JD_DB_PATH", str(path))
    return path

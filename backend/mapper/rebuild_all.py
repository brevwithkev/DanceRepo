"""Rebuild every map with its saved settings (e.g. after bumping schema_version).

    cd backend
    .\\.venv\\Scripts\\python -m mapper.rebuild_all            # full rebuild: normalize + extract + moves
    .\\.venv\\Scripts\\python -m mapper.rebuild_all --reuse    # keep MP4s and valid raw tracks (fast)
    # --only <song_id> [<song_id> ...]

A song is every data/maps/<song_id>.overrides.json that names its "raw_file" (mapper.build
saves it). Each song runs in its own subprocess so one crash doesn't stop the rest. Raw videos
that no overrides file names are listed: build them once with `python -m mapper.build`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import config


def find_songs(maps_dir: Path, raw_dir: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    """([(song_id, raw video)], problems). Songs whose raw file is missing are problems."""
    songs, problems = [], []
    for p in sorted(maps_dir.glob("*.overrides.json")):
        song_id = p.name[: -len(".overrides.json")]
        try:
            raw_file = json.loads(p.read_text(encoding="utf-8")).get("raw_file")
        except json.JSONDecodeError as e:
            problems.append(f"{song_id}: overrides file is not valid JSON ({e})")
            continue
        if not raw_file:
            problems.append(f"{song_id}: no raw_file in overrides (build it once with mapper.build --song-id {song_id})")
        elif not (raw_dir / raw_file).exists():
            problems.append(f"{song_id}: raw video missing: {raw_dir / raw_file}")
        else:
            songs.append((song_id, raw_dir / raw_file))
    return songs, problems


def unclaimed_raw(songs: list[tuple[str, Path]], raw_dir: Path) -> list[Path]:
    claimed = {raw.name for _, raw in songs}
    return sorted(p for p in raw_dir.glob("*") if p.is_file() and p.name not in claimed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rebuild all maps with their saved settings")
    ap.add_argument("--reuse", action="store_true", help="pass --reuse to every build")
    ap.add_argument("--only", nargs="+", metavar="SONG_ID")
    a = ap.parse_args(argv)

    songs, problems = find_songs(config.MAPS_DIR, config.RAW_DIR)
    if a.only:
        songs = [s for s in songs if s[0] in a.only]
    for p in unclaimed_raw(songs if not a.only else find_songs(config.MAPS_DIR, config.RAW_DIR)[0],
                           config.RAW_DIR):
        problems.append(f"not built yet (no overrides names it): {p.name}")
    failed = []
    for n, (song_id, raw) in enumerate(songs, 1):
        print(f"\n=== [{n}/{len(songs)}] {song_id} ===", flush=True)
        cmd = [sys.executable, "-m", "mapper.build", str(raw), "--song-id", song_id]
        if a.reuse:
            cmd.append("--reuse")
        if subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1]).returncode != 0:
            failed.append(song_id)
    print(f"\nrebuilt {len(songs) - len(failed)}/{len(songs)} maps")
    for s in failed:
        print(f"  FAILED: {s}")
    for p in problems:
        print(f"  skipped: {p}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

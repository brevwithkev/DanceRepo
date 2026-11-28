"""Download MediaPipe Pose Landmarker models and stage browser assets locally.

    python scripts/fetch_models.py           # skip files that already exist
    python scripts/fetch_models.py --force   # re-download everything

What it does:
  1. Downloads pose_landmarker_{lite,full,heavy}.task into models/ (used by the Python mapper).
  2. Copies the @mediapipe/tasks-vision wasm files from frontend/node_modules into
     frontend/public/mediapipe/wasm/ (run `npm install` in frontend/ first).
  3. Copies the lite and full models into frontend/public/mediapipe/ so the browser
     loads everything from /mediapipe/ and never from a CDN.

Stdlib only, so it runs with any Python 3.9+ (the backend venv is fine).
models/ and frontend/public/mediapipe/ are gitignored.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
PUBLIC_DIR = ROOT / "frontend" / "public" / "mediapipe"
WASM_SRC = ROOT / "frontend" / "node_modules" / "@mediapipe" / "tasks-vision" / "wasm"

# Pinned to model version 1 (not "latest") so maps stay reproducible.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/1/pose_landmarker_{v}.task"
)
ALL_VARIANTS = ("lite", "full", "heavy")
BROWSER_VARIANTS = ("lite", "full")
MIN_MODEL_BYTES = 1_000_000  # sanity check against HTML error pages


def download(url: str, dest: Path, force: bool) -> None:
    if dest.exists() and dest.stat().st_size >= MIN_MODEL_BYTES and not force:
        print(f"  exists  {dest.relative_to(ROOT)}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  fetch   {url}")
    with urllib.request.urlopen(url, timeout=60) as res, open(tmp, "wb") as f:
        shutil.copyfileobj(res, f)
    size = tmp.stat().st_size
    if size < MIN_MODEL_BYTES:
        tmp.unlink()
        raise RuntimeError(f"{url} returned only {size} bytes")
    tmp.replace(dest)
    print(f"  saved   {dest.relative_to(ROOT)} ({size / 1e6:.1f} MB)")


def copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    print(f"  copied  {dest.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download models even if present")
    args = parser.parse_args()

    print("[1/3] Python models -> models/")
    MODELS_DIR.mkdir(exist_ok=True)
    for v in ALL_VARIANTS:
        download(MODEL_URL.format(v=v), MODELS_DIR / f"pose_landmarker_{v}.task", args.force)

    print("[2/3] tasks-vision wasm -> frontend/public/mediapipe/wasm/")
    wasm_files = sorted(WASM_SRC.glob("*")) if WASM_SRC.is_dir() else []
    if not wasm_files:
        print(f"ERROR: no wasm files in {WASM_SRC}. Run `npm install` in frontend/ first.", file=sys.stderr)
        return 1
    for f in wasm_files:
        copy(f, PUBLIC_DIR / "wasm" / f.name)

    print("[3/3] browser models -> frontend/public/mediapipe/")
    for v in BROWSER_VARIANTS:
        name = f"pose_landmarker_{v}.task"
        copy(MODELS_DIR / name, PUBLIC_DIR / name)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

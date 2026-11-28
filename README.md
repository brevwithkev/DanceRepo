# Just Dance Clone

A personal dance game: a webcam with MediaPipe pose tracking, scored against coach maps built offline from videos. See [PLAN.md](PLAN.md) for the roadmap and [CLAUDE.md](CLAUDE.md) for the project rules.

## Prerequisites (Windows)
- Python 3.11 (MediaPipe does not support every newer Python)
- Node 20+
- ffmpeg on PATH (`winget install ffmpeg`)
- Chrome

All commands below run in PowerShell from the repo root unless noted.

## First-time setup
```powershell
# Backend venv + dependencies
py -3.11 -m venv backend\.venv
backend\.venv\Scripts\python -m pip install -r backend\requirements.txt

# Frontend dependencies (needed before fetch_models, which copies the wasm files)
cd frontend; npm ci; cd ..
```

## Fetch models
Downloads `pose_landmarker_{lite,full,heavy}.task` into `models/`, then copies the tasks-vision wasm files and the lite and full models into `frontend/public/mediapipe/`.
```powershell
backend\.venv\Scripts\python scripts\fetch_models.py
# re-download everything:
backend\.venv\Scripts\python scripts\fetch_models.py --force
```

## Run the backend (port 8000)
```powershell
cd backend
.\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
```
Check: http://localhost:8000/api/health returns `{"ok":true}`.

## Run the frontend (port 5173)
```powershell
cd frontend
npm run dev
```
Open http://localhost:5173. `/api/*` is proxied to the backend, so http://localhost:5173/api/health also returns `{"ok":true}`.

## Run both test suites
```powershell
cd backend;  .\.venv\Scripts\python -m pytest; cd ..
cd frontend; npm test; cd ..
```

## Map a video (Phase 2A)
```powershell
cd backend
# 1. Normalize (trim menus/results with --start/--end, seconds in the raw file; saved to data/maps/<id>.overrides.json)
.\.venv\Scripts\python -m mapper.normalize "..\data\videos\raw\<file>.mp4" --song-id good-feeling --start 12.5 --end 230
# 2. Optional: see who is detected, pick a crop or coach number (writes data/pick/<id>.jpg)
.\.venv\Scripts\python -m mapper.extract ..\data\videos\good-feeling.mp4 --pick
# 3. Extract the mirrored, cleaned coach track -> data/maps/<id>.poses.json
.\.venv\Scripts\python -m mapper.extract ..\data\videos\good-feeling.mp4 [--crop x,y,w,h] [--coach N] [--fps 15] [--model full] [--save-raw]
# 4. Per-joint cleaning report (needs --save-raw once: data/maps/<id>.raw.npz). Re-runs the cleaning, no MediaPipe.
.\.venv\Scripts\python -m mapper.report good-feeling [--min-fill 0.5]
```

## Build a map (Phase 2B)
```powershell
cd backend
# normalize + extract + beats/moves -> data/maps/<id>.json (also saves data/maps/<id>.raw.npz)
.\.venv\Scripts\python -m mapper.build "..\data\videos\raw\<file>.mp4" --song-id good-feeling `
    [--bpm 107] [--beats-per-move 2] [--popups x,y,w,h] [--popup-delay 0.3] [--expected-moves 118] `
    [--title ..] [--artist ..] [--reuse]
# Find the popup region: saves data/pick/<id>.popups.N.jpg (raw frames with a pixel grid), then exit
.\.venv\Scripts\python -m mapper.build "..\dataideosaw\<file>.mp4" --song-id good-feeling --pick-popups
# Every option is saved in data/maps/<id>.overrides.json, so a plain re-run reproduces the map.
# --reuse keeps the normalized MP4 and a still-valid raw track (re-clean + re-segment only, seconds).
# Hand edits in the overrides file: "offset_s", "bpm", "moves" (edits), "exclude": [[start, end]],
#   "expected_moves" (the results screen's count; build warns when found differs by more than 3%)
#   (see the docstring at the top of backend/mapper/build.py)

# Rebuild every song with its saved settings (e.g. after bumping schema_version)
.\.venv\Scripts\python -m mapper.rebuild_all [--reuse] [--only good-feeling]

# Debug video -> data/debug/<id>.mp4: skeleton colored by joint status, move number, time,
# a flash + click on every beat (high click = move start). --raw draws the uncleaned track.
.\.venv\Scripts\python -m mapper.debug_video good-feeling [--raw] [--from 60 --to 80]

# Regenerate backend/tests/fixtures/contract_map.json after a format change
.\.venv\Scripts\python -m mapper.contract
```

## Data layout (gitignored)
```
data/videos/raw/   downloaded videos
data/videos/       normalized MP4s
data/maps/         generated maps, overrides, raw tracks
data/debug/        debug videos
data/recordings/   pose recordings
```

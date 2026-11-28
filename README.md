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

## Data layout (gitignored)
```
data/videos/raw/   downloaded videos
data/videos/       normalized MP4s
data/maps/         generated maps
data/recordings/   pose recordings
```

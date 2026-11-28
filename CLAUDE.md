# CLAUDE.md

Personal Just Dance clone. Read PLAN.md for the phase you are working on, and build only that phase.

## Layout
- `frontend/`: React + Vite + TypeScript, tests with vitest (`npm test`)
- `frontend/src/scoring/`: the one scoring implementation (pure TS)
- `frontend/src/pose/`: MediaPipe wrapper and recording format
- `backend/app/`: FastAPI + SQLite, every route under `/api`
- `backend/mapper/`: video to map JSON pipeline
- `backend/tests/`: pytest (`python -m pytest` from `backend/` with the venv)
- `scripts/fetch_models.py`: downloads models into `models/` and copies browser assets into `frontend/public/mediapipe/`
- `data/`, `models/`, `frontend/public/mediapipe/`: gitignored

## Rules
- Scoring logic lives only in `frontend/src/scoring` as pure TypeScript with no DOM/camera code. It is the only scoring implementation; offline tools import it. Python never computes scoring features.
- Mirroring happens only in `backend/mapper/extract.py`, on coach data. Never mirror player landmarks.
- All timestamps are song time in seconds (video media time), never frame counts.
- Every phase adds pytest or vitest tests. Run BOTH full suites before saying you're done.
- Never loosen a test threshold, skip a test or delete a test without stating it explicitly in your summary.
- Tests may only read fixtures from `frontend/src/scoring/__fixtures__/` or `backend/tests/fixtures/`, never from `data/`.
- Never change the map format without bumping `schema_version` and updating the validators.
- Never commit anything in `data/` or `models/`.
- Explain any new dependency before adding it.

## Running both test suites
```powershell
cd backend;  .\.venv\Scripts\python -m pytest
cd frontend; npm test
```

## Notes
- The browser loads MediaPipe wasm and models from `/mediapipe/` (served from `frontend/public/mediapipe/`), never from a CDN.
- The Vite dev server proxies `/api` to `http://localhost:8000`.
- `@mediapipe/tasks-vision` is pinned to an exact version in `package.json` because its wasm files are copied into `public/` by `fetch_models.py`. After upgrading it, re-run the script.

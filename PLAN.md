Just Dance Clone: Build Plan (v2)

Nov 27, 2026 · Kevin

How to use this plan

Build one phase at a time, and only move on when every test in that phase's gate passes. Each phase has a prompt to paste into Claude Code or Codex, then a checklist you tick off yourself.

Workflow for every phase
Start a fresh Claude Code/Codex session in the repo root so it reads PLAN.md and CLAUDE.md.
Paste the phase prompt. Let it write code and its own automated tests.
Run both full test suites (pytest in backend/, npm test in frontend/), not just the new tests. Then do the manual checks yourself. Don't trust "it works" from the agent.
Run git diff -- '*test*' '*fixtures*'. If the agent loosened a threshold, skipped a test or deleted one, reject the change and re-prompt.
If a test fails, paste the exact error or describe what you saw, and ask for a fix. Don't move on.
Commit with a message like phase-1: webcam skeleton so you can roll back.
Stack (decided)
Part	Tool	Why
Camera	Laptop webcam (iPhone later)	Nothing to install
Live tracking	MediaPipe Pose Landmarker (@mediapipe/tasks-vision, lite model, GPU) in Chrome. Wasm and model files served locally, not from a CDN	Fast, runs on GPU in the browser, works offline
Coach mapping	MediaPipe Pose Landmarker (Python tasks API, heavy or full model) + OpenCV + ffmpeg + librosa	Offline, so accuracy matters more than speed. Note: Python MediaPipe runs on CPU on Windows
Scoring	TypeScript only, a single implementation	Runs live in the browser and offline in Node, so there's no Python port that can drift
Backend	FastAPI on localhost:8000, Vite proxies /api to it	No hosting, no CORS problems
Database	SQLite	One file, zero setup
Frontend	React + Vite + TypeScript	You already know it from Purdue GeoGuessr
Ground rules (decide once, never relitigate)
One feature implementation. The map stores the coach's landmarks. TypeScript computes every scoring feature for both coach and player. Python never computes scoring features.
Mirror exactly once. Only mapper/extract.py mirrors, and only coach data. Player landmarks are never mirrored. Mirroring the webcam is display-only (CSS/canvas).
Song time everywhere. Every coach and player sample is stamped in seconds of video media time, never by frame count.
Versioned maps. Every map has schema_version. Changing the format means bumping it and rebuilding all maps with one command.
Personal use. Videos, maps, thumbnails and recordings stay out of git. If you make the repo public as a portfolio piece, only the code is public.
Repo layout
just-dance-clone/
  PLAN.md            <- this doc
  CLAUDE.md          <- rules for the agent (Phase 0)
  backend/
    app/             <- FastAPI app + worker
    mapper/          <- video -> map JSON
    tests/
  frontend/
    public/mediapipe/          <- wasm + .task models (gitignored, fetched by script)
    src/pose/                  <- MediaPipe wrapper, recording format
    src/scoring/               <- pure scoring functions (unit tested)
    src/scoring/__fixtures__/  <- SMALL committed test recordings + a contract map
    scripts/rescore.ts         <- Node CLI that imports src/scoring
  models/            <- Python .task models (gitignored, fetched by script)
  data/              <- all gitignored
    videos/raw/      <- what you download
    videos/          <- normalized H.264 constant-frame-rate MP4s (what both browser and mapper use)
    maps/            <- generated map JSON + optional <song>.overrides.json
    recordings/      <- your test dance recordings

Keep scoring as pure functions with no camera or DOM code inside. That way you can unit test it with saved pose data instead of dancing every time. Tests must only depend on __fixtures__/. Everything in data/ is gitignored, so a test that reads from it fails on a fresh clone.

Phase 0: Setup, framing and a feasibility spike (about 1.5 hours)

Goal: a repo the agent understands, all tools installed, the webcam seeing you head to feet, and proof that MediaPipe can track a Just Dance coach.

Do by hand first
Install Python 3.11, Node 20+, Git, Chrome and ffmpeg (winget install ffmpeg, then open a new terminal and check ffmpeg -version). librosa and the mapper both need it.
Put the laptop on a chair or table at waist-to-chest height, open the Windows Camera app and step back until your whole body fits with space above your head and below your feet. Mark that spot on the floor with tape. Expect 7–9 ft.
Turn on a lamp in front of you, not behind you.
Download 2–3 test videos into data/videos/raw/. Pick songs with one coach, the full body visible the whole song, and no camera zooms. If they're gameplay recordings with rating popups, note roughly where on screen the popups appear.
Prompt 0A: repo skeleton
I'm building a personal Just Dance clone on Windows. Read PLAN.md. Set up the repo skeleton only, no features yet.

Stack: React + Vite + TypeScript frontend (frontend/), FastAPI + SQLite backend (backend/app/), Python mapping pipeline (backend/mapper/), data/ folder with videos/raw/, videos/, maps/, recordings/. Gitignore all of data/, models/ and frontend/public/mediapipe/.

Do this:
1. Create the folder layout, a Python venv with requirements.txt (fastapi, uvicorn, mediapipe, opencv-python, numpy, librosa, pytest, httpx), and a Vite React TS app with vitest. Once installs work, pin exact versions in requirements.txt and commit package-lock.json.
2. Write scripts/fetch_models (PowerShell or Python) that downloads the MediaPipe pose_landmarker lite/full/heavy .task files into models/, and copies the tasks-vision wasm files plus the lite and full models into frontend/public/mediapipe/ so the browser never loads from a CDN.
3. Configure the Vite dev server to proxy /api to http://localhost:8000. All backend routes live under /api.
4. Write CLAUDE.md with these rules:
   - Scoring logic lives only in frontend/src/scoring as pure TypeScript with no DOM/camera code. It is the only scoring implementation; offline tools import it. Python never computes scoring features.
   - Mirroring happens only in backend/mapper/extract.py, on coach data. Never mirror player landmarks.
   - All timestamps are song time in seconds (video media time), never frame counts.
   - Every phase adds pytest or vitest tests. Run BOTH full suites before saying you're done.
   - Never loosen a test threshold, skip a test or delete a test without stating it explicitly in your summary.
   - Tests may only read fixtures from frontend/src/scoring/__fixtures__/ or backend/tests/fixtures/, never from data/.
   - Never change the map format without bumping schema_version and updating the validators.
   - Never commit anything in data/ or models/.
   - Explain any new dependency before adding it.
5. Add a README with exact commands: fetch models, run the backend (uvicorn on port 8000), run the frontend (npm run dev), run both test suites.
6. Add GET /api/health returning {"ok": true} and a pytest for it.

Don't build any pose tracking yet. When done, list the commands I should run to verify.
Prompt 0B: feasibility spike (do this before Phase 1)

The biggest unknown in the whole plan is whether MediaPipe can track Just Dance coaches, who often have glowing outlines, costumes and props. Find out now, not in Phase 2.

Write a throwaway script backend/mapper/spike.py: run Python MediaPipe Pose Landmarker (full model from models/, VIDEO mode, numPoses 1) on the first 60 s of a video and write an MP4 with the skeleton drawn on it. No tests needed. Print how many seconds per second of video it took.
Test gate
[ ] pytest passes, including the /api/health test
[ ] npm run dev opens the Vite page in Chrome, and http://localhost:5173/api/health (through the proxy) returns {"ok": true}
[ ] git status shows nothing from data/, models/ or public/mediapipe/
[ ] You've marked a floor spot where the webcam sees you head to feet
[ ] Spike video: the skeleton stays on the coach for most of at least one test song. If it fails on every video, stop and pick different songs (or plan on --crop) before going further
Phase 1: Webcam, live skeleton, latency calibration

Goal: your webcam feed in Chrome with a smooth skeleton drawn on you, warnings when you're out of frame, and a measured latency.

Latency calibration moved here from Phase 4. Phase 3 scoring needs it, and it only depends on pose tracking.

Prompt 1A: camera and skeleton
Phase 1A of PLAN.md. Build a /camera page in the React frontend.

1. Get the laptop webcam with getUserMedia (1280x720 if available). Show it mirrored like a selfie (CSS only; landmarks stay unmirrored).
2. Run MediaPipe Pose Landmarker (@mediapipe/tasks-vision, wasm and model loaded from /mediapipe/, lite model, runningMode VIDEO, GPU delegate, numPoses 1, detection/tracking confidence 0.5).
   - Drive it with requestVideoFrameCallback on the webcam <video> so each camera frame is processed once (fall back to requestAnimationFrame).
   - Pass detectForVideo a strictly increasing timestamp from performance.now(). MediaPipe errors on non-increasing timestamps.
   - Stamp each result with the time the camera frame arrived (from the frame callback), not the time inference finished.
3. Draw the 33-point skeleton on a canvas over the video, mirrored the same way as the video. Color each joint by visibility (green > 0.7, yellow 0.4-0.7, red < 0.4).
4. Overlay: pose results per second (not rAF rate), inference time in ms, a "Step back" warning when either ankle's visibility is below 0.5 for more than 1 s, and "Move into frame" when no person is detected.
5. Put the MediaPipe code in src/pose/poseTracker.ts as a reusable class (start, stop, onResult callback) that works on any <video> element.
6. Define the recording format in src/pose/recording.ts with a validator: model name, and per frame { t (seconds since start), landmarks, worldLandmarks }. Add a "Record pose" button that saves 10 s to a JSON download.

Add a dropdown to switch lite/full model. Keep everything else out of scope.
Prompt 1B: latency calibration
Phase 1B of PLAN.md. Add a /calibrate page.

1. Play a metronome at 100 BPM for 16 beats using Web Audio. On every beat play a click AND flash a big circle on screen, because when dancing I follow both sound and picture.
2. I raise both hands sharply on each beat. Smooth the wrist world landmarks, detect upward wrist velocity peaks, match each peak to the nearest beat, drop outliers (more than 150 ms from the median), and take the median offset as latencyMs. Do this as a pure function in src/scoring/latency.ts.
3. Save latencyMs via PUT /api/settings/latency_ms (the backend settings table is the source of truth) and cache it in localStorage. Show it on screen with a "Recalibrate" button.
4. Unit tests: a synthetic stream delayed by 200 ms is measured as 200 +/- 30 ms, also when 2 beats are missed and there's 1 spurious peak.

Latency depends on your audio output. Bluetooth speakers and headphones add a lot of delay. Recalibrate whenever you switch speakers.

Test gate
[ ] Skeleton follows you with no visible lag when you wave
[ ] Pose FPS stays at 20 or above with the lite model (write down full-model FPS too)
[ ] Stepping too close shows "Step back"; walking out shows "Move into frame"
[ ] Raising your right hand moves the skeleton's hand on the same side of the screen (mirroring is correct)
[ ] Turning sideways and back doesn't crash or freeze tracking
[ ] "Record pose" downloads a JSON file with about 10 s of frames that passes the validator
[ ] Save 3 recordings into data/recordings/: arms up, squat and a spin
[ ] Copy 2–3 s trimmed versions of arms-up, squat and spin into src/scoring/__fixtures__/ and commit them (they're you, so no copyright issue)
[ ] Calibration saves a value and gives roughly the same latency across runs (within ~40 ms). It measures the system delay; exact precision isn't needed because scoring has a timing tolerance

If FPS is low, check that chrome://gpu shows hardware acceleration, and make sure the laptop is plugged in.

Phase 2: Coach mapping pipeline (Python)

Goal: one command turns a downloaded video into a normalized video plus a map file with the coach's mirrored landmarks, beats and move boundaries.

Map file format (agree on this first)
json
{
  "schema_version": 1,
  "song_id": "24k-magic",
  "title": "24K Magic",
  "artist": "Bruno Mars",
  "video_file": "24k-magic.mp4",
  "mapper": {"model": "heavy", "crop": null, "fps_sampled": 15},
  "duration_s": 226.4,
  "mirrored": true,
  "landmark_order": "mediapipe_pose_33",
  "frames": [{"t": 0.067, "world": [[0.012, -0.401, 0.103]], "vis": [0.98]}],
  "beats": [0.52, 1.04],
  "bpm": 107.0,
  "moves": [{"id": 0, "start": 4.10, "end": 5.15, "source": "beats"}]
}

world has 33 points rounded to 3 decimals, and vis has 33 values rounded to 2 decimals. The map has no angles: TypeScript computes features from the landmarks. source is one of beats, popups or manual.

Prompt 2A: normalize and extract poses
Phase 2A of PLAN.md.

1. backend/mapper/normalize.py: `python -m mapper.normalize data/videos/raw/<file>` uses ffmpeg to convert to H.264 + AAC MP4, constant frame rate, max 1080p, -movflags +faststart, -avoid_negative_ts make_zero, written to data/videos/<song_id>.mp4. Both the browser and the mapper use this file, so their timestamps agree. Downloaded videos are often VP9/AV1 or variable frame rate, which makes OpenCV timestamps drift from what Chrome plays, and audio priming or edit lists can make a file start at a time other than 0. Add a pytest (ffprobe) that the first video frame's timestamp in a normalized file is 0.
   Gameplay recordings have menus before the song and a results screen after it, and the amounts differ per video. Add --start and --end (seconds in the raw file) so the trim happens here, and save them in data/maps/<song_id>.overrides.json so build and rebuild_all reproduce the same trim.
2. backend/mapper/extract.py: `python -m mapper.extract data/videos/<song_id>.mp4`.
   - Read with OpenCV. Timestamps = frame_index / fps (valid because the file is constant frame rate). Sample at 15 fps (--fps to change); use grab() for skipped frames and retrieve() only for sampled ones. Downscale sampled frames to ~720 px tall before pose.
   - Optional --crop x,y,w,h to crop to the coach and cut out UI and backup dancers. Add --pick, which saves the first frame with detected people boxed and numbered so I can choose.
   - Run MediaPipe Pose Landmarker (Python tasks API, heavy model, --model full as fallback, VIDEO mode, numPoses 3). Choose the coach as the largest, most central person, and follow the same person by nearest hip center. If the coach is lost for more than 0.5 s, re-acquire by largest + most central and log the gap.
   - MIRROR the coach in mapper/mirror.py: swap every left/right landmark pair and negate x. This is the only place mirroring happens.
   - Clean the coach track in mapper/clean.py (pure functions, pytest), in this order, before smoothing:
     a. L/R swap repair: per frame, if swapping each left/right pair matches the previous frames much better (smaller total jump), swap it back.
     b. Sanity check: compute the coach's median length for each bone across the song. Mark a joint bad when a bone touching it is more than 30% off its median length, or when the joint moves further in one sample than a body can (threshold in config). MediaPipe's visibility can be high on a wrong pose, so don't trust visibility alone.
     c. Gap filling: bad joints and joints with visibility < 0.5 for up to 0.7 s are interpolated between the last and next good positions and marked "filled" with visibility 0.4, so scoring trusts them less. Longer gaps stay low-visibility; don't invent poses.
     d. Record counts of swaps, bad joints and filled frames in the map's mapper info.
     Tests: a synthetic track with a 5-frame swap, one with a wrist that jumps away for 3 frames, and one with a stretched forearm.
   - Smooth the coach's landmarks over time with a zero-phase filter (e.g. Savitzky-Golay). It's offline, so this adds no latency.
   - Store per frame: t, 33 world landmarks (3 decimals) and visibility (2 decimals). No angles.
   - Print processing speed as "x times real time".
3. pytest: the mirror function (a synthetic pose with a raised LEFT wrist at +x becomes a raised RIGHT wrist at -x, and every pair in the swap table is correct), coach selection on synthetic boxes, and that timestamps strictly increase.
Prompt 2B: beats, moves and the build command
Phase 2B of PLAN.md. Build mapper/moves.py and `python -m mapper.build <raw video>` that runs normalize + extract + moves and writes data/maps/<song_id>.json in the agreed format. Also add `python -m mapper.rebuild_all`.

1. Extract audio from the normalized MP4 with ffmpeg and detect beats with librosa.beat.beat_track. Print the BPM. Beat trackers often lock onto half or double the real tempo, so add a --bpm override.
2. Default move segmentation: one move per 2 beats (--beats-per-move to change).
3. Optional --popups x,y,w,h mode: detect when a rating popup appears in that screen region (frame differencing + brightness). Popups appear a little after the move ends, so subtract a fixed --popup-delay (default 0.3 s, I'll measure it). Fall back to beats where no popup is found.
4. Manual overrides: if data/maps/<song_id>.overrides.json exists, apply it ({"trim_start_s", "trim_end_s", "offset_s", "bpm", "moves": [edits], "exclude": [[start, end], ...]}), marking edited moves source "manual". Moves overlapping an exclude range get "excluded": true. They're shown but not scored, and they don't count toward the 13,333 total. Use this for sections where tracking stays bad (sideways turns, heavy effects).
5. Debug script: renders the video with the coach skeleton (un-mirrored back for display), the move number, a flash on every beat AND a click mixed into the audio on every beat, so sync errors are audible.
6. Write backend/tests/fixtures/contract_map.json: a tiny map built through the real mirror function from a synthetic coach raising their LEFT arm. Phase 3 TypeScript tests load the same file.
7. Tests: map schema validation (schema_version present, at least one move, 33 landmarks per frame, frames sorted by t, moves start < end, non-overlapping, inside duration) and the map is under 5 MB.
Test gate
[ ] Maps build for all 3 test songs without errors
[ ] Write down the processing speed. Anything at or above 1x real time is fine since it's offline. Below that, try --model full or a smaller downscale
[ ] Debug video: the skeleton stays on the main coach the whole song and never jumps to a backup dancer
[ ] Debug video: obviously wrong poses from the spike (collapsed or crossed skeletons) are now filled or marked low-visibility, not drawn green
[ ] Mirroring check: when the coach's arm on the right side of the screen goes up, the map's RIGHT wrist rises. That's the arm you'll raise with your own right hand
[ ] Beat clicks in the debug video line up with the music. Check 20 s at the start, middle AND end, because drift shows up late
[ ] The normalized MP4 plays and seeks in Chrome
[ ] Map JSON is under 5 MB per song
[ ] pytest passes
Phase 3: Scoring and play screen

Goal: play a song with the video next to your webcam, get live ratings per move, and see a final score out of 13,333.

Prompt 3A: scoring engine (pure functions)
Phase 3A of PLAN.md. Build frontend/src/scoring/ as pure TypeScript with vitest tests. No DOM, no camera. All tunable numbers go in src/scoring/config.ts.

1. features.ts: from 33 world landmarks, compute unit direction vectors for 8 limb segments (L/R upper arm, forearm, thigh, shin) plus the torso (hip-mid -> shoulder-mid). Multiply z by 0.5 before normalizing, because single-camera depth is the noisiest axis. Unit vectors make the score independent of body size and position. Use segments, not joint angles: a shoulder angle can't tell arm-forward from arm-out-to-the-side.
2. Also compute facesCamera(frame): false when shoulder width in x is small relative to torso length, or nose visibility is low.
3. compareFrame(player, coach): per segment, the angle between player and coach vectors. Weight = config weight (arms higher than legs) x min visibility of the segment's endpoints across player and coach. Segments under 0.3 visibility get ~0 weight. Map the weighted mean angle error to 0-100 with a piecewise-linear curve from config (start: 100 at <= 15 deg, 0 at >= 60 deg). Return {score, totalWeight}. If totalWeight is below a config minimum, the frame is unscorable (null), not 0.
4. L/R swap: ONLY when the coach frame OR the player frame has facesCamera false, also compare against the coach with left/right swapped and keep the better score. MediaPipe often mixes up left and right when a dancer faces away (including me, e.g. when I'm late on a turn). Never do this when both face the camera, or doing the move with the wrong arm would score as correct.
5. scoreMove(playerFrames, coachFrames, move, latencyMs):
   - Shift player timestamps by -latencyMs.
   - Search ONE lag for the whole move over -300..+300 ms in ~33 ms steps. For each lag, interpolate player features at each coach timestamp and average compareFrame. Keep the best lag. (Matching each frame independently would let loose timing and held poses score too well.)
   - Timing penalty: latencyMs is the system delay only (camera, processing, screen), so whatever lag is left is MY timing and must be judged. Multiply the pose score by a timing factor from the best lag: 1.0 within +/- timingToleranceMs (config, start 100 ms), falling linearly to timingFloor (config, start 0.3) at +/- 300 ms. Return bestLagMs with the score.
   - Motion term: motion energy = mean change in segment directions per second. factor = min(player, coach) / max(player, coach), applied only when coach energy is above a config threshold (holding still while the coach holds still is fine). final = poseScore x (a + b x factor), with a and b in config.
   - If fewer than half the frames are scorable, return {score: 0, unscorable: true}.
6. rate(score): cutoffs in config, starting at X < 40, OK 40-55, Good 55-70, Super 70-85, Perfect >= 85.
7. totalScore(ratings): skip moves marked excluded. Each remaining move is worth 13,333 / numScoredMoves x a rating value from config (Perfect 1.0, Super 0.8, Good 0.6, OK 0.3, X 0). Round and clamp to 13,333.
8. Tests, using only __fixtures__/:
   - A recording compared to itself scores ~100.
   - Arms-up vs squat scores low.
   - A copy shifted by 300 ms scores high with latencyMs = 300 and noticeably lower with latencyMs = 0 (proves the lag search doesn't hide bad timing).
   - Timing penalty: copies shifted by 50 ms and 250 ms (latencyMs = 0) both report the right bestLagMs; the 50 ms one keeps full score, the 250 ms one loses most of it.
   - A frozen pose rates X on moving sections.
   - Wrong arm: a front-facing asymmetric clip with the player's left and right swapped scores low.
   - Contract test: load backend/tests/fixtures/contract_map.json (coach raised their LEFT arm, mirrored by Python). A synthetic player raising their RIGHT arm matches it; raising their LEFT arm does not.
Prompt 3B: play screen
Phase 3B of PLAN.md. Build a /play/:songId page.

1. Backend: GET /api/songs/:id/map serves the map JSON. GET /api/songs/:id/video serves the normalized MP4 with HTTP Range support (FileResponse; add a pytest that a Range request returns 206 with the right bytes).
2. Frontend: the coach video large on the left (or full screen), webcam with skeleton small in a corner, pose FPS shown in a corner.
3. Clock: song time comes from the coach video. Use requestVideoFrameCallback on the coach video to keep an anchor (mediaTime, performance.now()). Convert each player frame's camera-arrival time to song time through that anchor. Never use frame counts.
4. When a move ends, wait latencyMs + 150 ms + one frame so the matching player frames have arrived, then call scoreMove and show the rating popup (Perfect/Super/Good/OK/X) for 600 ms. Show a running score bar.
5. Start only from a click or key press (Chrome blocks autoplay with sound otherwise), then a 3-2-1 countdown. Space pauses/resumes; moves that overlap a pause aren't scored. Disable seeking during play.
6. On song end, show a results screen: total, count of each rating, and the 5 worst moves with timestamps.
7. Log every move's raw score, best lag and unscorable flag to the console, and keep them in the results object along with each move's cutoff time (the latest player-frame timestamp the live scorer included).
8. Latency suggestion (never automatic, because my own early/late habits must stay judged): after each song, take the median best lag of moves that scored Good or better (need at least 20). If it's outside the timing tolerance, the results screen shows "Your timing averaged +X ms. If you changed speakers or camera, recalibrate." with a "Use this as my latency" button that adds the median to latency_ms. Put the suggestion rule in src/scoring/latencySuggestion.ts as a pure function with tests.
Test gate
[ ] vitest passes, including the self-comparison, time-shift, wrong-arm and contract tests
[ ] pytest passes, including the Range/206 test
[ ] Pose FPS stays at 20+ while the song video plays (they share the GPU)
[ ] Standing still for a whole song scores mostly X
[ ] Dancing properly gets mostly Good or better on an easy song
[ ] Copying a move deliberately wrong (wrong arm) drops that move's rating
[ ] Ratings appear within about 0.5 s of (move end + your latency)
[ ] Results screen shows and the total never goes over 13,333
[ ] Dancing deliberately a quarter beat late on purpose drops ratings; dancing normally (slightly behind the coach) doesn't
[ ] The latency suggestion only appears when the average timing is outside the tolerance, and nothing changes unless you press the button
[ ] Play the same song 3 times and write down all 3 totals. Their spread is your noise floor, and Phase 4 uses it. Aim for under 10%
Phase 4: Fairness

Goal: scores that don't depend on where you stand in the frame, how far away you are, or your body size.

Prompt 4A: record sessions and offline rescoring
Phase 4A of PLAN.md.

1. A "record session" toggle on /play. When on, the results screen POSTs to /api/recordings, which saves data/recordings/<song>_<label>_<n>.json: the full song-time-stamped pose stream, latencyMs, map schema_version, app git hash and the live per-move scores with each move's cutoff time. label is one of center, left-edge, right-edge, near, far, or free text.
2. frontend/scripts/rescore.ts, run with `npm run rescore -- data/recordings/<song>_*.json`. It IMPORTS src/scoring (no copy, no port), rescores each recording against its map, and prints a table: label, run, total, mean move score, per-segment mean error, % unscorable frames.
3. Group by label. Flag any label whose mean total differs from center's mean by more than max(8%, 2 x center's run-to-run spread).
4. When rescoring a move, use only player frames up to that move's saved cutoff time, exactly as the live scorer saw them (late frames can be in the recording but missed live). Add a --full flag that ignores cutoffs for analysis.
5. Test: rescoring with cutoffs reproduces the live move scores exactly. It's the same code and the same frames, so any mismatch is a real timing or state bug.
Prompt 4B: fixes (only if 4A shows a problem)

Don't prompt this blindly. Paste the rescore table and use whichever fix matches:

Edges score low: usually tracking quality at the lens edges. Check % unscorable first. Then try yaw alignment (rotate player and coach so the hip line faces the camera before comparing).
Far scores low: landmark jitter. Add a One-Euro filter on player landmarks, then recalibrate latency, since filtering adds a little delay.
A different body size scores low: unit vectors should already cancel this out. Look at which segment errors are high.
Test gate
[ ] Offline rescoring matches live scores (should be exact; 1% at most)
[ ] Dance center 3 times to get the spread, then left edge, right edge, near and far twice each. None get flagged
[ ] Ask one person of a different height to dance a song you both know: scores are in a believable range
[ ] A spin move doesn't drop to X if you do it correctly
[ ] Calibration still gives the same latency (+/- 40 ms)
Phase 5: Catalog, database and dashboard

Goal: drop videos in a folder, import them in a batch, pick songs from a grid, and track your scores over time.

Prompt 5A: database and import
Phase 5A of PLAN.md. Add SQLite persistence and batch import to the backend.

Tables: songs (id, title, artist, video_file, map_file, schema_version, duration_s, difficulty, thumbnail, status: queued/processing/ready/failed, error, updated_at), plays (id, song_id, played_at, total, perfect, super, good, ok, x, latency_ms, camera_mode, schema_version), settings (key, value).

1. POST /api/import scans data/videos/raw/, adds new files as queued and returns immediately.
2. Worker: a SEPARATE process, `python -m app.worker`, that polls the DB and runs `python -m mapper.build` as a subprocess, one video at a time, with a timeout. A separate process means uvicorn --reload can't kill or duplicate it, and a subprocess means a MediaPipe crash fails only that job. A failed job stores its error and the queue moves on.
3. On worker startup, reset any rows stuck in 'processing' back to 'queued'.
4. Guess title/artist from the filename; PATCH /api/songs/:id lets me edit them. POST /api/songs/:id/retry re-queues a failed song. POST /api/rebuild re-queues all songs whose schema_version is out of date.
5. GET /api/songs (with status), GET /api/songs/:id/thumbnail (ffmpeg frame at min(30 s, half the duration)).
6. POST /api/plays saves a result from the play screen; GET /api/stats returns best score per song, plays per week and total dance time.
7. pytest with a temp database, using fixtures in backend/tests/fixtures/: a 5 s webcam clip of me (I'll provide it; it has no music, so the test passes --bpm 120 instead of relying on beat detection) that should map successfully, and a corrupt file that should fail without blocking the other. A map with zero moves counts as a failure, and the validator must reject it. Also check that a play saves.

Update the README with the worker command.
Prompt 5B: dashboard UI
Phase 5B of PLAN.md. Build the frontend home page.

1. Song grid with thumbnail, title, artist, best score and a status badge. Failed songs show the error and a Retry button. Search box and sort by name / best score / last played.
2. An "Import new videos" button with a live progress list (poll GET /api/songs every 2 s while anything is queued or processing).
3. Clicking a ready song goes to /play/:id; the results screen saves via POST /api/plays.
4. A /stats page: total dance time, songs played, a line chart of score over time for a selected song, and a "needs work" list of the 5 songs with the lowest best score.
5. Keyboard and big-button friendly, since I'll be standing away from the laptop: arrow keys move through the grid, Enter starts a song.
Test gate
[ ] Import 10 videos in one batch; all end up ready or show a clear error
[ ] A deliberately broken video file fails alone without blocking the rest
[ ] Killing the worker mid-import and restarting it resumes the queue
[ ] Restarting the backend keeps songs and play history
[ ] Playing a song adds a row that shows up in stats
[ ] The score-over-time chart updates after a new play
[ ] You can start a song from the grid using only the keyboard
[ ] Bumping schema_version and hitting rebuild re-maps every song
Phase 6: Polish and matching the real game

Goal: ratings that feel like Just Dance, plus a game that's fun to come back to.

Cutoff tuning (by hand, then a prompt)

Comparing one run of the real game against a separate run of your clone means comparing two different performances, which is mostly noise. Score the same performance in both instead. Also, if you play the real game with a Joy-Con or the phone controller app, it only sees one hand, so expect lower agreement with full-body camera scoring. That's a difference in what's being measured, not a bug.

Pick 3 songs you can play in the real game on Just Dance+ and that are in your catalog.
Add a "shadow record" mode (prompt below) that records your pose with the laptop webcam while you play the real game on the TV.
Film the TV with your phone during the same run, then write down the rating for every move.
rescore.ts lines the shadow recording up with the map automatically, then gives per-move raw scores for the same performance.
Fit the cutoffs on 2 songs and check agreement on the 3rd (held out), so you don't overfit.
Phase 6A of PLAN.md.
1. Add a "shadow record" mode: records my pose stream with performance.now() timestamps and no video, saved like a record session with label "shadow".
2. Extend rescore.ts: for shadow recordings, find the time offset (search +/-15 s) that maximizes the cross-correlation between my motion energy and the coach's motion energy from the map, then score with that offset.
3. Here are per-move ratings from the real game for songs A, B, C: <paste>. Fit the 4 cutoffs to maximize exact agreement on A and B, then report agreement on C. Show confusion matrices before and after for all three, then update the cutoff config. Don't change the scoring algorithm itself.
Prompt 6B: game feel
Phase 6B of PLAN.md. Add polish to the play experience:
1. A "next move" preview strip: small thumbnails of the coach at the start of each upcoming move, sliding in from the right. Generate the thumbnails on the backend with ffmpeg at each move start (cached per song), not by drawing the playing video to a canvas.
2. Star levels on the results screen (1-5 stars at 2,000 / 4,000 / 6,000 / 8,000 / 10,000 points), "Superstar" at 11,000 and "Megastar" at 12,000.
3. A simple player level / XP from total points, shown on the home page.
4. Rating popups with a short animation and sound.
5. Settings page: model lite/full, cutoffs, latency (with a link to /calibrate) and "mirror webcam display" on/off. The mirror setting only changes display, never landmarks.
Test gate
[ ] On the held-out song, your ratings agree with the real game on at least 60% of moves and are within one level on 90% (lower is expected if the real game used a controller)
[ ] Preview thumbnails line up with the coach's next move
[ ] Stars and levels save and show on the home page
[ ] Turning "mirror webcam display" off doesn't change scores
[ ] Someone else can play a song without you explaining anything
Phase 7: Later upgrades

Start these only after Phases 0–6 pass. Each one is its own mini-project with its own gate.

7A: iPhone 13 camera
Phase 7A of PLAN.md. Support an external camera (iPhone via Camo or Iriun). Add a camera picker using enumerateDevices, remember the choice, and add camera_mode (laptop / phone-1x / phone-0.5x) to plays. After picking a camera, run a "raise your right hand" check that confirms the right wrist is the one going up. A mirrored stream from the phone app would flip every left/right label.
For 0.5x: a Python OpenCV checkerboard calibration script saves lens distortion parameters as JSON. Undistortion has to run in the browser on every frame before pose tracking (a WebGL shader using those parameters; OpenCV.js only if the shader isn't fast enough). Show the FPS with undistortion on.
Rerun the Phase 4 fairness harness for each mode.

Turn off any mirror option in the phone app before testing.

Gate: the right-hand check passes on every camera; pose FPS is 20+ with undistortion on; phone 1x and laptop scores are within the Phase 4 threshold of each other; 0.5x edge vs center is within the threshold with correction on.

7B: Phone controller mode
Phase 7B of PLAN.md. Add a controller mode. Serve a /controller page the phone opens over local Wi-Fi. iOS needs HTTPS for DeviceMotion: use mkcert, and tell me the steps to install and trust the mkcert root CA on the iPhone. The page needs a "Start" button that calls DeviceMotionEvent.requestPermission() (iOS only allows it from a tap).
Stream accelerometer + gyro at 60 Hz to the laptop over WebSocket. Estimate the phone-laptop clock offset with ping/pong messages and correct timestamps.
Rebuild maps with --fps 30 for this mode. From the mirrored map, smooth the coach's right wrist, then derive its speed and acceleration. Phone readings come in the phone's own orientation and include gravity, so compare orientation-free quantities: acceleration magnitude (minus gravity) and gyro magnitude, against the coach's wrist acceleration and speed. Score each move by correlation after latency correction.

Gate: phone motion arrives with under 100 ms delay; waving the wrong way scores low; a full song scores in a sensible range. (This mode scores like the real game on a phone, so rerun the Phase 6 agreement check with it.)

7C: Multiplayer lobby
Phase 7C of PLAN.md. Multiplayer up to 4 players. Set numPoses to 4. A lobby screen draws every detected skeleton; each person raises a hand above their head for 1 s to join and gets a color. Track players frame to frame by nearest hip center; ignore people much smaller than the smallest player (background). If a player is lost for 2 s, show "raise hand to rejoin". Separate scores and a shared results screen.

Gate: pose FPS stays at 20+ with 2 players; 2 players get separate, correct scores; someone walking behind doesn't steal a score; a blocked player can rejoin.

Troubleshooting and tips
Problem	Likely cause	Fix
Low FPS in Chrome	GPU not used, or full model	Check chrome://gpu, plug in the laptop, use the lite model
Skeleton jitters	Dim room or backlight	Lamp in front of you; switch to the full model
Every score low	Mirroring wrong or latency not set	Rerun the Phase 3 contract test and the Phase 2 mirroring check; recalibrate
Wrong arm still scores well	L/R swap allowed on front-facing frames	Check facesCamera; the swap must only happen when the coach faces away
Scores suddenly worse, nothing changed	Different speakers / Bluetooth	Recalibrate latency
Map drifts out of sync late in the song	Video not normalized (variable frame rate)	Rebuild from data/videos/raw/ through normalize
Coach tracking jumps	Backup dancers or UI in frame	Use --pick and --crop; prefer one-coach videos
Feet keep disappearing	Too close to the laptop	Step back to your tape mark; raise the laptop slightly
"timestamp must be monotonically increasing"	Passing video time to detectForVideo	Pass performance.now(); keep song time separately
Video always restarts when seeking	Range requests not supported	Check that the 206 test passes
Scores drift over a song	Timing based on frames, not the video clock	Make sure scoring uses the video media-time anchor
Agent "fixed" a failing test by editing the test	Agent shortcut	Revert, re-prompt and point to the CLAUDE.md rule
Agent breaks earlier phases	Too much changed at once	Run all tests after each prompt; revert with git
Prompting tips
One phase (or half-phase) per session. Long sessions drift.
When something fails, paste the exact error and what you expected. "It doesn't work" gets guesses.
The thresholds in the gates are yours. Don't let the agent pick its own pass bar. If it proposes changing one, make it explain why first.
Ask "explain how scoreMove works before changing it" when you want to understand the code, not just ship it.
If Claude Code and Codex disagree, keep the one whose tests pass.
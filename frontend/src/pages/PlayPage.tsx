// /play/:songId: the coach video large, the webcam with skeleton small in a corner, live ratings.
//
// Clock: song time comes from the coach video only. Every coach frame callback anchors
// (mediaTime, when that frame is shown); each player frame's camera-arrival time is converted to
// song time through the latest anchor (SongClock). Never frame counts. Moves are scored by
// LiveScorer (src/scoring) once song time passes end + latency + 150 ms + one frame.
import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchSongMap, savePlay, songVideoUrl, type SongMap } from '../api'
import { buildPlaySave, playSaveFileName, savedPlayerFrame, type PlaySave } from '../play/playSave'
import type { SavedPlayerFrame } from '../scoring/rescore'
import { SongClock, formatSongTime } from '../play/songClock'
import { drawSkeleton } from '../pose/drawSkeleton'
import { RateMeter } from '../pose/frameStats'
import { PoseTracker, modelName, type PoseModel, type PoseResult } from '../pose/poseTracker'
import { SCORING_CONFIG, type Rating } from '../scoring/config'
import {
  COUNTDOWN_MEASURE_S,
  POSTURE_SEGMENTS,
  coachPosture,
  mapFrameLandmarks,
  postureStat,
  segmentTilts,
  tiltReport,
  type Breakdown,
  type Posture,
  type PostureOffset,
  type Tilt,
  type TiltReport,
} from '../scoring/diagnostics'
import { coachFeatureFrames, poseFeatures, type FeatureFrame } from '../scoring/features'
import { LiveScorer, RATINGS, type MoveResult, type PlayResults } from '../scoring/liveScorer'
import { loadCalibration, saveLatency } from '../settings/latencySetting'
import './PlayPage.css'

type Phase = 'loading' | 'ready' | 'countdown' | 'playing' | 'paused' | 'finishing' | 'results' | 'error'

const POPUP_MS = 600
const HUD_INTERVAL_MS = 250
/** After the video ends, give up waiting for the last moves' frames after this long. */
const FINISH_TIMEOUT_MS = 3000

const RATING_LABEL: Record<Rating, string> = { PERFECT: 'Perfect', SUPER: 'Super', GOOD: 'Good', OK: 'OK', X: 'X' }

function safeStorage(): Storage | undefined {
  try {
    return window.localStorage
  } catch {
    return undefined
  }
}

function logMove(m: MoveResult): void {
  const range = `${m.start.toFixed(2)}-${m.end.toFixed(2)}s`
  if (m.status === 'paused') console.log(`[play] move ${m.id} ${range} not scored (overlapped a pause)`)
  else
    console.log(
      `[play] move ${m.id} ${range} score=${m.score!.toFixed(1)} ${m.rating} bestLagMs=${m.bestLagMs} judgedLagMs=${m.judgedLagMs} unscorable=${m.unscorable} cutoffT=${m.cutoffT?.toFixed(3) ?? 'none'}`,
      m,
    )
}

export default function PlayPage({ songId, model = 'full' }: { songId: string; model?: PoseModel }) {
  const coachRef = useRef<HTMLVideoElement>(null)
  const camRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const [clock] = useState(() => new SongClock())
  const phaseRef = useRef<Phase>('loading')
  const scorerRef = useRef<LiveScorer | null>(null)
  const coachFramesRef = useRef<FeatureFrame[]>([])
  const lastMediaTimeRef = useRef(0)
  const endedAtRef = useRef<number | null>(null)
  // Posture diagnostics: the coach's (from the map), the player's during the countdown and song.
  const coachPostureRef = useRef<{ standing: Posture; song: Posture } | null>(null)
  const countdownTiltsRef = useRef<{ perfMs: number; tilts: Partial<Record<string, Tilt>> }[]>([])
  const countdownPostureRef = useRef<Posture>(postureStat([]))
  const countdownFramesRef = useRef(0)
  const songTiltsRef = useRef<Partial<Record<string, Tilt>>[]>([])
  // Every player frame the scorer took, saved with the results for offline re-scoring.
  const playerFramesRef = useRef<SavedPlayerFrame[]>([])

  const [phase, setPhaseState] = useState<Phase>('loading')
  const [map, setMap] = useState<SongMap | null>(null)
  const [latencyMs, setLatencyMs] = useState<number | null | undefined>(undefined)
  const [cameraReady, setCameraReady] = useState(false)
  const [trackerReady, setTrackerReady] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [countdown, setCountdown] = useState(3)
  const [hud, setHud] = useState({ fps: 0, songT: 0 })
  const [running, setRunning] = useState(0)
  const [popup, setPopup] = useState<{ rating: Rating; key: number } | null>(null)
  const [results, setResults] = useState<PlayResults | null>(null)
  const [savedLatency, setSavedLatency] = useState<number | null>(null)
  const [save, setSave] = useState<PlaySave | null>(null)
  const [savedFile, setSavedFile] = useState<string | null>(null)

  const setPhase = useCallback((p: Phase) => {
    phaseRef.current = p
    setPhaseState(p)
  }, [])

  const fail = useCallback(
    (msg: string) => {
      setError(msg)
      setPhase('error')
    },
    [setPhase],
  )

  // Map + latency.
  useEffect(() => {
    let cancelled = false
    fetchSongMap(songId)
      .then((m) => {
        if (cancelled) return
        coachFramesRef.current = coachFeatureFrames(m.frames)
        coachPostureRef.current = coachPosture(mapFrameLandmarks(m.frames))
        setMap(m)
      })
      .catch((e: unknown) => !cancelled && fail(e instanceof Error ? e.message : String(e)))
    loadCalibration(safeStorage()).then((c) => !cancelled && setLatencyMs(c.latencyMs))
    return () => {
      cancelled = true
    }
  }, [songId, fail])

  // Webcam.
  useEffect(() => {
    let cancelled = false
    let stream: MediaStream | null = null
    navigator.mediaDevices
      .getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false })
      .then(async (s) => {
        if (cancelled) return s.getTracks().forEach((t) => t.stop())
        stream = s
        const video = camRef.current!
        video.srcObject = s
        await video.play()
        if (!cancelled) setCameraReady(true)
      })
      .catch((e: unknown) => !cancelled && fail(`Camera error: ${e instanceof Error ? e.message : String(e)}`))
    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [fail])

  // Pose tracker: draws the skeleton always, feeds the scorer only while the song plays.
  const [rate] = useState(() => new RateMeter())
  useEffect(() => {
    if (!cameraReady) return
    const video = camRef.current!
    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!
    const onResult = (r: PoseResult) => {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
      }
      drawSkeleton(ctx, r.landmarks)
      rate.add(r.frameTimeMs)
      const scorer = scorerRef.current
      const p = phaseRef.current
      if (!r.worldLandmarks) return
      if (p === 'countdown') {
        countdownTiltsRef.current.push({ perfMs: r.frameTimeMs, tilts: segmentTilts(r.worldLandmarks) })
        return
      }
      if (!scorer || (p !== 'playing' && p !== 'finishing')) return
      const t = clock.songTime(r.frameTimeMs)
      if (t === null) return
      if (scorer.addPlayerFrame(t, poseFeatures(r.worldLandmarks))) {
        songTiltsRef.current.push(segmentTilts(r.worldLandmarks))
        playerFramesRef.current.push(savedPlayerFrame(t, r.worldLandmarks))
      }
    }
    const tracker = new PoseTracker(video, { model, onResult, onError: (e) => console.error('Pose detection failed', e) })
    let cancelled = false
    tracker
      .start()
      .then(() => !cancelled && setTrackerReady(true))
      .catch((e: unknown) => !cancelled && fail(`Could not load ${modelName(model)}: ${e instanceof Error ? e.message : String(e)}`))
    return () => {
      cancelled = true
      tracker.stop()
      setTrackerReady(false)
    }
  }, [cameraReady, model, clock, rate, fail])

  // Coach video: anchor the song clock on every displayed frame.
  useEffect(() => {
    const video = coachRef.current
    if (!video || !map) return
    let handle: number | null = null
    let raf: number | null = null
    const anchor = (mediaTime: number, perfMs: number) => {
      lastMediaTimeRef.current = mediaTime
      if (phaseRef.current === 'playing' && !video.paused) clock.set(mediaTime, perfMs, video.playbackRate)
    }
    if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
      const onFrame = (_now: number, meta: VideoFrameCallbackMetadata) => {
        anchor(meta.mediaTime, meta.expectedDisplayTime)
        handle = video.requestVideoFrameCallback(onFrame)
      }
      handle = video.requestVideoFrameCallback(onFrame)
    } else {
      // Fallback: current time at each animation frame (less precise).
      let last = -1
      const loop = (now: number) => {
        if (video.currentTime !== last) anchor((last = video.currentTime), now)
        raf = requestAnimationFrame(loop)
      }
      raf = requestAnimationFrame(loop)
    }
    return () => {
      if (handle !== null) video.cancelVideoFrameCallback(handle)
      if (raf !== null) cancelAnimationFrame(raf)
    }
  }, [map, clock])

  const finish = useCallback(() => {
    const scorer = scorerRef.current!
    scorer.flush(clock.songTime(performance.now()) ?? coachRef.current?.duration ?? 0).forEach(logMove)
    const r = scorer.results()
    const tilt = tiltReport(countdownPostureRef.current, postureStat(songTiltsRef.current), coachPostureRef.current!)
    const s = buildPlaySave({
      songId,
      title: map?.title ?? songId,
      model: modelName(model),
      mapSchemaVersion: map?.schema_version ?? 0,
      results: r,
      tilt,
      countdownFrames: countdownFramesRef.current,
      playerFrames: playerFramesRef.current,
    })
    console.log('[play] results', s)
    setRunning(r.total)
    setResults(r)
    setSave(s)
    setPhase('results')
    savePlay(s)
      .then(setSavedFile)
      .catch((e: unknown) => setError(`Could not save the results to data/plays: ${e instanceof Error ? e.message : String(e)}`))
  }, [clock, setPhase, songId, map, model])

  // Scoring loop: settle due moves, show popups, finish after the song.
  useEffect(() => {
    let raf = 0
    let popupKey = 0
    let popupTimer: ReturnType<typeof setTimeout> | undefined
    let lastHud = 0
    const loop = () => {
      raf = requestAnimationFrame(loop)
      const now = performance.now()
      const scorer = scorerRef.current
      const p = phaseRef.current
      if (scorer && (p === 'playing' || p === 'finishing')) {
        const songT = clock.songTime(now)
        if (songT !== null) {
          const settled = scorer.tick(songT)
          settled.forEach(logMove)
          const last = settled.filter((m) => m.status === 'scored').at(-1)
          if (last) {
            setRunning(scorer.runningTotal())
            setPopup({ rating: last.rating!, key: ++popupKey })
            clearTimeout(popupTimer)
            popupTimer = setTimeout(() => setPopup(null), POPUP_MS)
          }
        }
        if (p === 'finishing' && (scorer.done || now - endedAtRef.current! > FINISH_TIMEOUT_MS)) finish()
      }
      if (now - lastHud > HUD_INTERVAL_MS) {
        lastHud = now
        setHud({ fps: rate.rate(now), songT: coachRef.current?.currentTime ?? 0 })
      }
    }
    raf = requestAnimationFrame(loop)
    return () => {
      cancelAnimationFrame(raf)
      clearTimeout(popupTimer)
    }
  }, [clock, rate, finish])

  // Ready once map, latency, camera and model are all in.
  useEffect(() => {
    if (phaseRef.current === 'loading' && map && latencyMs !== undefined && trackerReady) setPhase('ready')
  }, [map, latencyMs, trackerReady, setPhase])

  const start = useCallback(() => {
    if (phaseRef.current !== 'ready' || !map) return
    countdownTiltsRef.current = []
    songTiltsRef.current = []
    playerFramesRef.current = []
    setPhase('countdown')
    let n = 3
    setCountdown(n)
    const step = () => {
      n -= 1
      if (n > 0) {
        setCountdown(n)
        setTimeout(step, 1000)
        return
      }
      // Standing posture: the end of the countdown only (the start is walking into place).
      const since = performance.now() - COUNTDOWN_MEASURE_S * 1000
      const inWindow = countdownTiltsRef.current.filter((c) => c.perfMs >= since)
      countdownFramesRef.current = inWindow.length
      countdownPostureRef.current = postureStat(inWindow.map((c) => c.tilts))
      const video = coachRef.current!
      scorerRef.current = new LiveScorer(coachFramesRef.current, map.moves, latencyMs ?? 0)
      clock.clear()
      endedAtRef.current = null
      setRunning(0)
      setPhase('playing')
      video.play().catch((e: unknown) => {
        setPhase('ready')
        setError(`Could not start the video: ${e instanceof Error ? e.message : String(e)}`)
      })
    }
    setTimeout(step, 1000)
  }, [map, latencyMs, clock, setPhase])

  const togglePause = useCallback(() => {
    const video = coachRef.current!
    const scorer = scorerRef.current
    if (phaseRef.current === 'playing' && scorer) {
      video.pause()
      scorer.markPause(clock.songTime(performance.now()) ?? video.currentTime)
      clock.clear()
      setPhase('paused')
    } else if (phaseRef.current === 'paused') {
      setPhase('playing') // the clock re-anchors on the next coach frame
      void video.play()
    }
  }, [clock, setPhase])

  // Start from a click or key press (autoplay with sound needs a user gesture); Space pauses.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.repeat) return
      const p = phaseRef.current
      if (p === 'ready') {
        e.preventDefault()
        start()
      } else if (e.code === 'Space' && (p === 'playing' || p === 'paused')) {
        e.preventDefault()
        togglePause()
      } else if (e.code === 'Space') e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [start, togglePause])

  // Coach video events: end of song, stalls (treated like a pause), and no seeking during play.
  const onEnded = () => {
    if (phaseRef.current !== 'playing') return
    endedAtRef.current = performance.now()
    setPhase('finishing') // the clock keeps running from the last anchor for the latency wait
  }
  const onWaiting = () => {
    const scorer = scorerRef.current
    if (phaseRef.current !== 'playing' || !scorer || !clock.ready) return
    console.log(`[play] video stalled at ${coachRef.current!.currentTime.toFixed(2)} s: treated as a pause`)
    scorer.markPause(clock.songTime(performance.now()) ?? coachRef.current!.currentTime)
    clock.clear()
  }
  const onSeeking = () => {
    const video = coachRef.current!
    const p = phaseRef.current
    if (p !== 'playing' && p !== 'paused' && p !== 'countdown') return
    if (Math.abs(video.currentTime - lastMediaTimeRef.current) > 0.25) video.currentTime = lastMediaTimeRef.current
  }

  const useSuggestedLatency = async (ms: number) => {
    try {
      const stored = await saveLatency(safeStorage(), ms)
      setLatencyMs(stored)
      setSavedLatency(stored)
    } catch (e) {
      setError(`Could not save latency: ${e instanceof Error ? e.message : String(e)}`)
    }
  }
  const loadingWhat = !map ? 'Loading map…' : latencyMs === undefined ? 'Loading settings…' : !cameraReady ? 'Starting camera…' : `Loading ${modelName(model)}…`

  return (
    <main className="play-page" onClick={() => phaseRef.current === 'ready' && start()}>
      <video
        ref={coachRef}
        className="coach-video"
        src={songVideoUrl(songId)}
        preload="auto"
        playsInline
        disablePictureInPicture
        onContextMenu={(e) => e.preventDefault()}
        onEnded={onEnded}
        onWaiting={onWaiting}
        onSeeking={onSeeking}
      />

      <div className="cam-pip">
        <video ref={camRef} className="mirrored" playsInline muted />
        <canvas ref={canvasRef} className="mirrored" />
      </div>

      <div className="play-hud" data-testid="play-hud">
        <div>Pose: {hud.fps.toFixed(0)} fps</div>
        <div>{formatSongTime(hud.songT)}</div>
      </div>

      {phase !== 'loading' && phase !== 'error' && (
        <div className="score-bar" data-testid="score-bar">
          <div className="score-fill" style={{ width: `${(100 * running) / SCORING_CONFIG.maxTotalScore}%` }} />
          <span className="score-value">{running.toLocaleString()}</span>
        </div>
      )}

      {popup && (
        <div key={popup.key} className={`rating-popup rating-${popup.rating}`} data-testid="rating-popup">
          {RATING_LABEL[popup.rating]}
        </div>
      )}

      {phase === 'loading' && <div className="play-overlay">{loadingWhat}</div>}
      {phase === 'error' && (
        <div className="play-overlay error">
          <p>{error}</p>
          <a href="/">← Home</a>
        </div>
      )}
      {phase === 'ready' && (
        <div className="play-overlay">
          <h1>{map!.title}</h1>
          <p className="big">Click or press any key to start</p>
          <p>
            Latency {latencyMs === null ? 'not calibrated: using 0 ms. ' : `${latencyMs} ms. `}
            <a href="/calibrate" onClick={(e) => e.stopPropagation()}>
              {latencyMs === null ? 'Calibrate first' : 'Recalibrate'}
            </a>
          </p>
          <p className="muted">Space pauses. Moves that overlap a pause aren't scored.</p>
          {error && <p className="error-text">{error}</p>}
        </div>
      )}
      {phase === 'countdown' && <div className="play-overlay countdown">{countdown}</div>}
      {phase === 'paused' && (
        <div className="play-overlay">
          <p className="big">Paused</p>
          <p>Press Space to resume</p>
        </div>
      )}
      {phase === 'results' && results && map && (
        <Results
          results={results}
          title={map.title}
          savedLatency={savedLatency}
          onUseLatency={useSuggestedLatency}
          error={error}
          save={save}
          savedFile={savedFile}
        />
      )}
    </main>
  )
}

function Results(props: {
  results: PlayResults
  title: string
  savedLatency: number | null
  onUseLatency: (ms: number) => void
  error: string | null
  save: PlaySave | null
  savedFile: string | null
}) {
  const { results: r, savedLatency, save } = props
  const s = r.latencySuggestion
  return (
    <div className="play-overlay results" data-testid="results">
      <h1>{props.title}</h1>
      <p className="total">
        {r.total.toLocaleString()} <span className="muted">/ {SCORING_CONFIG.maxTotalScore.toLocaleString()}</span>
      </p>
      <ul className="rating-counts">
        {RATINGS.map((k) => (
          <li key={k} className={`rating-${k}`}>
            {RATING_LABEL[k]}: <strong>{r.counts[k]}</strong>
          </li>
        ))}
      </ul>
      <p className="muted">
        {r.scoredMoves} moves scored
        {r.pausedMoves > 0 && `, ${r.pausedMoves} skipped (pause)`}
        {r.excludedMoves > 0 && `, ${r.excludedMoves} excluded by the map`}
      </p>

      {r.worst.length > 0 && (
        <>
          <h2>Worst moves</h2>
          <table className="worst">
            <tbody>
              {r.worst.map((m) => (
                <tr key={m.id}>
                  <td>
                    {formatSongTime(m.start)}–{formatSongTime(m.end)}
                  </td>
                  <td className={`rating-${m.rating}`}>{RATING_LABEL[m.rating!]}</td>
                  <td>{m.score!.toFixed(0)}</td>
                  <td>{m.unscorable ? 'not visible' : `${m.bestLagMs! > 0 ? '+' : ''}${m.bestLagMs} ms`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {s?.suggest && (
        <div className="latency-suggestion" data-testid="latency-suggestion">
          <p>
            Your timing averaged {s.medianLagMs > 0 ? '+' : ''}
            {Math.round(s.medianLagMs)} ms. If you changed speakers or camera, recalibrate.
          </p>
          {savedLatency === null ? (
            <button onClick={() => props.onUseLatency(s.suggestedLatencyMs)}>
              Use this as my latency ({r.latencyMs} → {s.suggestedLatencyMs} ms)
            </button>
          ) : (
            <p>Latency saved: {savedLatency} ms</p>
          )}
        </div>
      )}
      <BreakdownPanel b={r.breakdown} />
      {save && <TiltPanel t={save.tilt} />}

      {props.error && <p className="error-text">{props.error}</p>}

      <p className="actions">
        <button onClick={() => window.location.reload()}>Play again</button>{' '}
        {save && <button onClick={() => downloadJson(save, playSaveFileName(save))}>Download results</button>}{' '}
        <a href="/">Home</a>
      </p>
      {props.savedFile && <p className="muted">Saved to data/plays/{props.savedFile}</p>}
    </div>
  )
}

function downloadJson(data: unknown, name: string): void {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

const deg = (x: number | null | undefined) => (x == null ? '–' : `${x.toFixed(1)}°`)
const signedDeg = (x: number | null | undefined) => (x == null ? '–' : `${x > 0 ? '+' : ''}${x.toFixed(1)}°`)

function BreakdownPanel({ b }: { b: Breakdown }) {
  if (b.moves === 0) return null
  const pts = (x: number | null) => (x == null ? '–' : x.toFixed(1))
  return (
    <div className="diag" data-testid="breakdown">
      <h2>Why points were lost ({b.moves} moves)</h2>
      <table>
        <tbody>
          <tr>
            <th>Mean angle error</th>
            <td>arms {deg(b.groupErrorDeg.arms)}</td>
            <td>legs {deg(b.groupErrorDeg.legs)}</td>
            <td>torso {deg(b.groupErrorDeg.torso)}</td>
          </tr>
          <tr>
            <th>Timing</th>
            <td>factor {b.meanTimingFactor?.toFixed(2) ?? '–'}</td>
            <td>
              lag {b.meanLagMs == null ? '–' : `${b.meanLagMs > 0 ? '+' : ''}${Math.round(b.meanLagMs)} ms`}
            </td>
            <td>|lag| {b.meanAbsLagMs == null ? '–' : `${Math.round(b.meanAbsLagMs)} ms`}</td>
          </tr>
          <tr>
            <th />
            <td colSpan={3} className="muted">
              timing judged at the found lag on {b.lagJudgedMoves} moves, else at 0 (|judged lag|{' '}
              {b.meanAbsJudgedLagMs == null ? '–' : `${Math.round(b.meanAbsJudgedLagMs)} ms`})
            </td>
          </tr>
          <tr>
            <th>Motion</th>
            <td>factor {b.meanMotionFactor?.toFixed(2) ?? '–'}</td>
            <td>pose score {b.meanPoseScore?.toFixed(1) ?? '–'}</td>
            <td />
          </tr>
          <tr>
            <th>Lost most to</th>
            <td>pose {b.biggestLoss.pose}</td>
            <td>timing {b.biggestLoss.timing}</td>
            <td>
              motion {b.biggestLoss.motion}
              {b.biggestLoss.none > 0 && ` (nothing lost: ${b.biggestLoss.none})`}
            </td>
          </tr>
          <tr>
            <th>Points lost / move</th>
            <td>pose {pts(b.meanPointsLost.pose)}</td>
            <td>timing {pts(b.meanPointsLost.timing)}</td>
            <td>motion {pts(b.meanPointsLost.motion)}</td>
          </tr>
        </tbody>
      </table>
      {b.unscorableMoves > 0 && <p className="muted">{b.unscorableMoves} moves unscorable (not visible) are not in these averages.</p>}
    </div>
  )
}

const SEG_LABEL: Record<(typeof POSTURE_SEGMENTS)[number], string> = {
  torso: 'Torso',
  leftThigh: 'L thigh',
  rightThigh: 'R thigh',
  leftShin: 'L shin',
  rightShin: 'R shin',
}

function TiltPanel({ t }: { t: TiltReport }) {
  const row = (name: string, p: Posture | PostureOffset, signed = false) => (
    <tr>
      <th>{name}</th>
      {POSTURE_SEGMENTS.map((s) => {
        const v = p[s]
        const f = signed ? signedDeg : deg
        return (
          <td key={s}>
            {v ? `${f(v.pitchDeg)} / ${f(v.rollDeg)}` : '–'}
            {v && 'frames' in v ? <span className="muted"> ({v.frames})</span> : null}
          </td>
        )
      })}
    </tr>
  )
  const torso = (t.verdictFrom === 'countdown' ? t.countdownOffset : t.songOffset).torso
  return (
    <div className="diag" data-testid="tilt">
      <h2>Lean from vertical: forward(+)/back pitch / sideways roll</h2>
      <table>
        <thead>
          <tr>
            <th />
            {POSTURE_SEGMENTS.map((s) => (
              <th key={s}>{SEG_LABEL[s]}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {row('You, countdown', t.countdown)}
          {row('Coach, standing', t.coachStanding)}
          {row('Offset', t.countdownOffset, true)}
          {row('You, whole song', t.song)}
          {row('Coach, whole song', t.coachSong)}
          {row('Offset', t.songOffset, true)}
        </tbody>
      </table>
      <p>
        {t.verdictFrom === null
          ? 'Not enough visible frames to measure your lean.'
          : t.systematic
            ? `Your torso leans ${signedDeg(torso!.pitchDeg)} forward / ${signedDeg(torso!.rollDeg)} sideways compared with the coach (${t.verdictFrom}). ` +
              (t.looksLikeCameraTilt
                ? 'Your thighs lean the same way: this looks like a tilted camera.'
                : t.looksLikeCameraTilt === false
                  ? 'Your thighs do not lean the same way, so this is not just a tilted camera.'
                  : '')
            : `No systematic lean: torso within ${signedDeg(torso!.pitchDeg)} / ${signedDeg(torso!.rollDeg)} of the coach (${t.verdictFrom}).`}
      </p>
    </div>
  )
}

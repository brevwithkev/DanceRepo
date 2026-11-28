import { useCallback, useEffect, useRef, useState } from 'react'
import { drawSkeleton } from '../pose/drawSkeleton'
import {
  buildCalibrationRun,
  calibrationRunFilename,
  toRunFrame,
  type CalibrationRun,
  type CalibrationRunFrame,
} from '../pose/calibrationRun'
import { PoseTracker, modelName, type PoseModel, type PoseResult } from '../pose/poseTracker'
import {
  DEFAULT_LATENCY_OPTIONS,
  audioOutputLatencyMs,
  estimateLatency,
  lowWristVisibility,
  metronomeBeats,
  toHeardBeatClock,
  type LatencyFrame,
  type LatencyResult,
} from '../scoring/latency'
import { loadCalibration, readCachedCalibration, saveCalibration, type Calibration } from '../settings/latencySetting'
import './CalibratePage.css'

const BPM = 100
/** Count-in beats: click + flash so you're in rhythm, but not measured. */
const COUNT_IN = 4
/** Measured beats. */
const BEAT_COUNT = 16
const INTERVAL_S = 60 / BPM
/** Silence before the first count-in click. */
const LEAD_IN_S = 1.5
/** Keep recording this long after the last beat so a late clap is still captured. */
const TAIL_S = 0.8
const FLASH_MS = 150
const CLICK_HZ = 1500
const MODEL: PoseModel = 'lite'

type Phase = 'idle' | 'running' | 'saving' | 'saved' | 'failed'

type Saved = Calibration & { source: 'backend' | 'cache' | 'loading' }

type Stage = 'ready' | 'count-in' | 'measure' | 'tail'

/** label: count-in counts down 4 3 2 1, measured beats count up 1..16. */
type Beat = { stage: Stage; label: string; flash: boolean }

const IDLE_BEAT: Beat = { stage: 'ready', label: '', flash: false }

/** What the beat circle shows at `rel` seconds after measured beat 0 was heard. */
function beatAt(rel: number): Beat {
  const i = Math.floor(rel / INTERVAL_S)
  const flash = rel - i * INTERVAL_S < FLASH_MS / 1000
  if (i < -COUNT_IN) return { stage: 'ready', label: '', flash: false }
  if (i < 0) return { stage: 'count-in', label: String(-i), flash }
  if (i < BEAT_COUNT) return { stage: 'measure', label: String(i + 1), flash }
  return { stage: 'tail', label: String(BEAT_COUNT), flash: false }
}

function safeStorage(): Storage | undefined {
  try {
    return window.localStorage
  } catch {
    return undefined
  }
}

function downloadJson(data: unknown, filename: string): void {
  const blob = new Blob([JSON.stringify(data)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function scheduleClick(ctx: AudioContext, at: number): void {
  const osc = ctx.createOscillator()
  const gain = ctx.createGain()
  osc.frequency.value = CLICK_HZ
  gain.gain.setValueAtTime(0, at)
  gain.gain.linearRampToValueAtTime(0.8, at + 0.002)
  gain.gain.exponentialRampToValueAtTime(0.001, at + 0.05)
  osc.connect(gain).connect(ctx.destination)
  osc.start(at)
  osc.stop(at + 0.06)
}

export default function CalibratePage() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  /** Collected frames while a run is in progress; null when not collecting. */
  const framesRef = useRef<LatencyFrame[] | null>(null)
  /** The same frames in "Download run" form (timestamps + wrists only); null when not collecting. */
  const runFramesRef = useRef<CalibrationRunFrame[] | null>(null)
  /** Raw AudioContext outputLatency / baseLatency (s) for the current run. */
  const reportedRef = useRef<{ outputLatencyS?: number; baseLatencyS?: number }>({})
  /** performance.now() ms at which beat 0 was scheduled to play, and the audio output latency
   * (ms) the browser reported. Beat 0 is heard at their sum, which is the calibration clock's 0. */
  const scheduledBeat0Ref = useRef(0)
  const outputLatencyRef = useRef(0)
  const runCleanupRef = useRef<(() => void) | null>(null)

  const [cameraReady, setCameraReady] = useState(false)
  const [trackerReady, setTrackerReady] = useState(false)
  const [person, setPerson] = useState(false)
  const [wristsLow, setWristsLow] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [saved, setSaved] = useState<Saved>(() => ({ ...readCachedCalibration(safeStorage()), source: 'loading' }))
  const [phase, setPhase] = useState<Phase>('idle')
  const [beat, setBeat] = useState<Beat>(IDLE_BEAT)
  const [result, setResult] = useState<LatencyResult | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  /** Output latency reported during the last run (saved together with its latency). */
  const [runOutputMs, setRunOutputMs] = useState<number | null>(null)
  /** The last finished run, for "Download run". */
  const [lastRun, setLastRun] = useState<CalibrationRun | null>(null)

  // Saved values: show the cache instantly, then the backend value (source of truth).
  useEffect(() => {
    let cancelled = false
    loadCalibration(safeStorage()).then((r) => {
      if (!cancelled) setSaved(r)
    })
    return () => {
      cancelled = true
    }
  }, [])

  // Camera.
  useEffect(() => {
    let cancelled = false
    let stream: MediaStream | null = null
    navigator.mediaDevices
      .getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false })
      .then(async (s) => {
        if (cancelled) {
          s.getTracks().forEach((t) => t.stop())
          return
        }
        stream = s
        const video = videoRef.current!
        video.srcObject = s
        await video.play()
        if (!cancelled) setCameraReady(true)
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(`Camera error: ${e instanceof Error ? e.message : String(e)}`)
      })
    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
      setCameraReady(false)
    }
  }, [])

  // Pose tracker (lite model, same as live play).
  useEffect(() => {
    if (!cameraReady) return
    const video = videoRef.current!
    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!
    let lastPerson = false
    let lastLow = false

    const onResult = (r: PoseResult) => {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
      }
      drawSkeleton(ctx, r.landmarks)
      if (framesRef.current) {
        // Frame time = the tracker's frameTimeMs (rVFC presentationTime), not captureTime.
        const t = toHeardBeatClock(r.frameTimeMs, scheduledBeat0Ref.current, outputLatencyRef.current)
        framesRef.current.push({ t, worldLandmarks: r.worldLandmarks })
        runFramesRef.current?.push(toRunFrame(r, t))
      }
      const p = r.landmarks !== null
      if (p !== lastPerson) setPerson((lastPerson = p))
      const low = lowWristVisibility(r.landmarks)
      if (low !== lastLow) setWristsLow((lastLow = low))
    }

    const tracker = new PoseTracker(video, { model: MODEL, onResult, onError: (e) => console.error('Pose detection failed', e) })
    let cancelled = false
    tracker
      .start()
      .then(() => {
        if (!cancelled) setTrackerReady(true)
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(`Could not load pose model: ${e instanceof Error ? e.message : String(e)}`)
      })
    return () => {
      cancelled = true
      tracker.stop()
      setTrackerReady(false)
      ctx.clearRect(0, 0, canvas.width, canvas.height)
    }
  }, [cameraReady])

  // Abort a run in progress when leaving the page.
  useEffect(() => () => runCleanupRef.current?.(), [])

  const save = useCallback(async (latencyMs: number, outputMs: number) => {
    setPhase('saving')
    setSaveError(null)
    try {
      const stored = await saveCalibration(safeStorage(), latencyMs, outputMs)
      setSaved({ ...stored, source: 'backend' })
      setPhase('saved')
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : String(e))
      setPhase('failed')
    }
  }, [])

  const finish = useCallback(() => {
    const frames = framesRef.current ?? []
    const runFrames = runFramesRef.current ?? []
    framesRef.current = runFramesRef.current = null
    const beats = metronomeBeats(BPM, BEAT_COUNT)
    const r = estimateLatency(frames, beats, DEFAULT_LATENCY_OPTIONS)
    setResult(r)
    setLastRun(
      buildCalibrationRun({
        model: modelName(MODEL),
        bpm: BPM,
        countInBeats: metronomeBeats(BPM, COUNT_IN, -COUNT_IN * INTERVAL_S),
        beats,
        scheduledBeat0PerfMs: scheduledBeat0Ref.current,
        audioOutputLatencyMs: outputLatencyRef.current,
        ...reportedRef.current,
        options: DEFAULT_LATENCY_OPTIONS,
        result: r,
        frames: runFrames,
      }),
    )
    setBeat(IDLE_BEAT)
    if (r.ok) void save(r.latencyMs, outputLatencyRef.current)
    else setPhase('failed')
  }, [save])

  const start = useCallback(async () => {
    runCleanupRef.current?.()
    setResult(null)
    setSaveError(null)

    const audio = new AudioContext({ latencyHint: 'interactive' })
    await audio.resume()

    // Beat times are on the audio clock; map them to performance.now() so camera frames
    // (stamped with performance.now()) and beats share one clock. Measured beat 0 comes after
    // the lead-in silence and the count-in, so count-in beats sit at negative times and the
    // estimator (which only gets the 16 measured beats) ignores claps on them.
    const ctxNow = audio.currentTime
    const perfNow = performance.now()
    const toBeat0S = LEAD_IN_S + COUNT_IN * INTERVAL_S
    const beat0Ctx = ctxNow + toBeat0S
    scheduledBeat0Ref.current = perfNow + toBeat0S * 1000
    for (const t of metronomeBeats(BPM, COUNT_IN + BEAT_COUNT, beat0Ctx - COUNT_IN * INTERVAL_S)) scheduleClick(audio, t)

    // Each click is heard (and flashed) at its scheduled time + the output latency, and
    // latency is measured from that moment. In play the video's song time already follows
    // what you hear, so the speaker delay must not be counted in latencyMs as well.
    const outputMs = audioOutputLatencyMs(audio.outputLatency, audio.baseLatency)
    outputLatencyRef.current = outputMs
    reportedRef.current = { outputLatencyS: audio.outputLatency, baseLatencyS: audio.baseLatency }
    setRunOutputMs(outputMs)

    framesRef.current = []
    runFramesRef.current = []
    setPhase('running')

    let raf = 0
    let last: Beat = IDLE_BEAT
    const endS = (BEAT_COUNT - 1) * INTERVAL_S + TAIL_S
    const tick = () => {
      const rel = toHeardBeatClock(performance.now(), scheduledBeat0Ref.current, outputMs)
      if (rel > endS) {
        cleanup()
        finish()
        return
      }
      const next = beatAt(rel)
      if (next.stage !== last.stage || next.label !== last.label || next.flash !== last.flash) {
        last = next
        setBeat(next)
      }
      raf = requestAnimationFrame(tick)
    }
    const cleanup = () => {
      cancelAnimationFrame(raf)
      void audio.close()
      runCleanupRef.current = null
    }
    runCleanupRef.current = () => {
      cleanup()
      framesRef.current = runFramesRef.current = null
    }
    raf = requestAnimationFrame(tick)
  }, [finish])

  const running = phase === 'running'
  const canStart = trackerReady && !error && !running && phase !== 'saving'

  return (
    <main className="calibrate-page">
      <div className="calibrate-controls">
        <a href="/">← Home</a>
        <h1>Latency calibration</h1>
      </div>

      <div className="calibrate-layout">
        <section className="calibrate-beat">
          <div
            className={`beat-circle${beat.flash ? ' flash' : ''}${beat.stage === 'count-in' ? ' count-in' : ''}`}
            data-testid="beat-circle"
          >
            {running ? beat.label : ''}
          </div>
          <p className="calibrate-hint">
            {!running
              ? `${COUNT_IN} count-in beats, then ${BEAT_COUNT} measured beats at ${BPM} BPM. Clap on every click and flash, hands in front of your chest.`
              : beat.stage === 'ready'
                ? 'Get ready…'
                : beat.stage === 'count-in'
                  ? 'Count-in: clap along, this part is not measured'
                  : 'Clap on every beat'}
          </p>
          {running && person && wristsLow && (
            <div className="calibrate-warning beat-warning" data-testid="wrist-warning">
              Keep both hands in view
            </div>
          )}
        </section>

        <section className="calibrate-side">
          <div className="calibrate-camera">
            <video ref={videoRef} className="mirrored" playsInline muted />
            <canvas ref={canvasRef} className="mirrored" />
            {!error && trackerReady && !person && <div className="calibrate-warning">Move into frame</div>}
            {(error || !trackerReady) && (
              <div className={error ? 'calibrate-status error' : 'calibrate-status'}>
                {error ?? (cameraReady ? 'Loading pose model…' : 'Starting camera…')}
              </div>
            )}
          </div>

          <div className="calibrate-panel">
            <div className="latency-value" data-testid="latency-value">
              Latency:{' '}
              <strong>{saved.latencyMs === null ? 'not calibrated' : `${Math.round(saved.latencyMs)} ms`}</strong>
              {saved.source === 'cache' && saved.latencyMs !== null && <span className="muted"> (cached, backend offline)</span>}
            </div>
            <div className="output-latency-value" data-testid="output-latency-value">
              Audio output latency:{' '}
              <strong>{saved.audioOutputLatencyMs === null ? '–' : `${Math.round(saved.audioOutputLatencyMs)} ms`}</strong>
              <span className="muted"> (reported by the browser, not included above)</span>
            </div>

            <button className="calibrate-button" onClick={() => void start()} disabled={!canStart}>
              {running ? 'Calibrating…' : saved.latencyMs === null ? 'Calibrate' : 'Recalibrate'}
            </button>

            {phase === 'saving' && <p>Saving…</p>}
            {result?.ok && (
              <p className={phase === 'saved' ? 'ok' : undefined}>
                Measured <strong>{Math.round(result.latencyMs)} ms</strong> from {result.inliers}/{BEAT_COUNT} beats
                (spread ±{Math.round(result.spreadMs)} ms){phase === 'saved' ? ' · saved' : ''}
              </p>
            )}
            {result && !result.ok && (
              <p className="error-text">
                Not saved: {result.reason}
                {result.latencyMs !== undefined && ` (measured ${Math.round(result.latencyMs)} ms)`}. Try again.
              </p>
            )}
            {saveError && result?.ok && (
              <p className="error-text">
                Could not save: {saveError}{' '}
                <button onClick={() => void save(result.latencyMs, runOutputMs ?? 0)}>Retry save</button>
              </p>
            )}
            {runOutputMs !== null && result && (
              <p className="muted">This run: audio output latency {Math.round(runOutputMs)} ms</p>
            )}
            <button
              onClick={() => lastRun && downloadJson(lastRun, calibrationRunFilename(lastRun))}
              disabled={!lastRun || running}
              data-testid="download-run"
            >
              Download run
            </button>
            <p className="muted">
              Recalibrate whenever you switch speakers or headphones. Bluetooth adds a lot of delay.
            </p>
          </div>
        </section>
      </div>
    </main>
  )
}

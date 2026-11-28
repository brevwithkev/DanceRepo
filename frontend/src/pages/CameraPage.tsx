import { useEffect, useRef, useState } from 'react'
import { drawSkeleton } from '../pose/drawSkeleton'
import { Ema, RateMeter, StepBackDetector } from '../pose/frameStats'
import { POSE_MODELS, PoseTracker, modelName, type PoseModel, type PoseResult } from '../pose/poseTracker'
import { PoseRecorder, type PoseRecording } from '../pose/recording'
import './CameraPage.css'

const RECORD_SECONDS = 10
const HUD_INTERVAL_MS = 250

type Hud = {
  fps: number
  inferenceMs: number | null
  person: boolean
  stepBack: boolean
  recordingS: number | null
}

const INITIAL_HUD: Hud = { fps: 0, inferenceMs: null, person: false, stepBack: false, recordingS: null }

function downloadJson(recording: PoseRecording): void {
  const blob = new Blob([JSON.stringify(recording)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const stamp = recording.createdAt.replace(/[-:]/g, '').replace(/\..*$/, '').replace('T', '-')
  const a = document.createElement('a')
  a.href = url
  a.download = `pose-${stamp}-${recording.model.replace('pose_landmarker_', '')}.json`
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export default function CameraPage() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const recorderRef = useRef<PoseRecorder | null>(null)

  const [model, setModel] = useState<PoseModel>('lite')
  const [cameraReady, setCameraReady] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Which model finished loading, and on which delegate. Stale while a new model loads.
  const [loaded, setLoaded] = useState<{ model: PoseModel; delegate: string | null } | null>(null)
  const [hud, setHud] = useState<Hud>(INITIAL_HUD)

  // Camera: request once, keep the stream across model switches.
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

  // Pose tracker: recreated whenever the model changes.
  useEffect(() => {
    if (!cameraReady) return
    const video = videoRef.current!
    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!

    const rate = new RateMeter()
    const inference = new Ema()
    const stepBack = new StepBackDetector()
    let latest: Hud = INITIAL_HUD

    const onResult = (r: PoseResult) => {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
      }
      drawSkeleton(ctx, r.landmarks)
      rate.add(r.frameTimeMs)
      inference.add(r.inferenceMs)
      const warnStepBack = stepBack.update(r.frameTimeMs, r.landmarks)

      const rec = recorderRef.current
      if (rec?.add(r.frameTimeMs, r.landmarks, r.worldLandmarks)) {
        recorderRef.current = null
        downloadJson(rec.toRecording())
      }
      latest = { ...latest, inferenceMs: inference.value, person: r.landmarks !== null, stepBack: warnStepBack }
    }

    // Update React state at a few Hz, not per frame.
    const hudTimer = setInterval(() => {
      setHud({ ...latest, fps: rate.rate(performance.now()), recordingS: recorderRef.current?.elapsedS ?? null })
    }, HUD_INTERVAL_MS)

    const tracker = new PoseTracker(video, {
      model,
      onResult,
      onError: (e) => console.error('Pose detection failed', e),
    })
    let cancelled = false
    tracker
      .start()
      .then(() => {
        if (!cancelled) setLoaded({ model, delegate: tracker.delegate })
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(`Could not load ${modelName(model)}: ${e instanceof Error ? e.message : String(e)}`)
      })

    return () => {
      cancelled = true
      clearInterval(hudTimer)
      tracker.stop()
      recorderRef.current = null
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      setLoaded(null)
      setHud(INITIAL_HUD)
    }
  }, [cameraReady, model])

  const status = !cameraReady
    ? 'Starting camera…'
    : loaded?.model !== model
      ? `Loading ${modelName(model)}…`
      : ''
  const delegate = loaded?.model === model ? loaded.delegate : null
  const recording = hud.recordingS !== null
  const startRecording = () => {
    if (recorderRef.current) return
    recorderRef.current = new PoseRecorder(modelName(model), RECORD_SECONDS)
    setHud((h) => ({ ...h, recordingS: 0 }))
  }

  const warning = !status && !error ? (!hud.person ? 'Move into frame' : hud.stepBack ? 'Step back' : null) : null

  return (
    <main className="camera-page">
      <div className="camera-controls">
        <a href="/">← Home</a>
        <label>
          Model{' '}
          <select value={model} onChange={(e) => setModel(e.target.value as PoseModel)} disabled={recording}>
            {POSE_MODELS.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </label>
        <button onClick={startRecording} disabled={!!status || !!error || recording}>
          {recording ? `Recording… ${hud.recordingS!.toFixed(1)} / ${RECORD_SECONDS} s` : 'Record pose'}
        </button>
      </div>

      <div className="camera-stage">
        <video ref={videoRef} className="mirrored" playsInline muted />
        <canvas ref={canvasRef} className="mirrored" />

        <div className="camera-hud" data-testid="camera-hud">
          <div>Pose: {hud.fps.toFixed(0)} results/s</div>
          <div>Inference: {hud.inferenceMs === null ? '–' : `${hud.inferenceMs.toFixed(1)} ms`}</div>
          <div>
            {modelName(model)}
            {delegate ? ` · ${delegate}` : ''}
          </div>
        </div>

        {warning && <div className="camera-warning">{warning}</div>}
        {(status || error) && <div className={error ? 'camera-status error' : 'camera-status'}>{error ?? status}</div>}
      </div>
    </main>
  )
}

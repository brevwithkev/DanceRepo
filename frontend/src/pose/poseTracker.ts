// Reusable MediaPipe Pose Landmarker wrapper for any <video> element (webcam now, maybe
// other sources later). Wasm and models load from /mediapipe/ (frontend/public/mediapipe/),
// never from a CDN. Landmarks are passed through unmirrored; mirroring is display-only.
import {
  FilesetResolver,
  PoseLandmarker,
  type Landmark,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision'
import { MonotonicTimestamp } from './frameStats'

export type PoseModel = 'lite' | 'full'
export const POSE_MODELS: readonly PoseModel[] = ['lite', 'full']

export const MEDIAPIPE_BASE = '/mediapipe'
export const modelName = (model: PoseModel): string => `pose_landmarker_${model}`
export const modelUrl = (model: PoseModel): string => `${MEDIAPIPE_BASE}/${modelName(model)}.task`

/** Where frameTimeMs came from. */
export type FrameTimeSource = 'rvfc-presentationTime' | 'rvfc-now' | 'raf'

export interface PoseResult {
  /** performance.now() ms when the camera frame arrived (rVFC presentationTime, or rAF time). */
  frameTimeMs: number
  /** Which clock reading frameTimeMs is. */
  frameTimeSource: FrameTimeSource
  /** performance.now() ms when the frame was captured, if the browser reports it. */
  captureTimeMs?: number
  /** video.currentTime of the frame, in seconds. */
  mediaTime: number
  /** How long detectForVideo took, in ms. */
  inferenceMs: number
  /** 33 normalized landmarks, or null when no person was detected. */
  landmarks: NormalizedLandmark[] | null
  /** 33 world landmarks (metres), or null when no person was detected. */
  worldLandmarks: Landmark[] | null
}

export interface PoseTrackerOptions {
  model?: PoseModel
  onResult: (result: PoseResult) => void
  onError?: (error: unknown) => void
}

export class PoseTracker {
  readonly model: PoseModel
  /** Which delegate MediaPipe ended up on ('GPU' unless GPU init failed). */
  delegate: 'GPU' | 'CPU' | null = null

  private landmarker: PoseLandmarker | null = null
  private running = false
  private rvfcHandle: number | null = null
  private rafHandle: number | null = null
  private lastRafMediaTime = -1
  private readonly clock = new MonotonicTimestamp()
  private readonly video: HTMLVideoElement
  private readonly options: PoseTrackerOptions

  constructor(video: HTMLVideoElement, options: PoseTrackerOptions) {
    this.video = video
    this.options = options
    this.model = options.model ?? 'lite'
  }

  /** Loads the model (if needed) and starts processing frames. Safe to call stop() while pending. */
  async start(): Promise<void> {
    if (this.running) return
    this.running = true
    if (!this.landmarker) {
      const landmarker = await createLandmarker(this.model).catch((e: unknown) => {
        this.running = false
        throw e
      })
      if (!this.running) {
        // stop() was called while the model was loading.
        landmarker.instance.close()
        return
      }
      this.landmarker = landmarker.instance
      this.delegate = landmarker.delegate
    }
    this.schedule()
  }

  /** Stops processing and releases the model. */
  stop(): void {
    this.running = false
    if (this.rvfcHandle !== null) this.video.cancelVideoFrameCallback(this.rvfcHandle)
    if (this.rafHandle !== null) cancelAnimationFrame(this.rafHandle)
    this.rvfcHandle = this.rafHandle = null
    this.landmarker?.close()
    this.landmarker = null
  }

  private schedule(): void {
    if (!this.running) return
    if ('requestVideoFrameCallback' in this.video) {
      // Fires once per new video frame, so each camera frame is processed exactly once.
      this.rvfcHandle = this.video.requestVideoFrameCallback((now, meta) => {
        this.rvfcHandle = null
        this.process(
          meta.presentationTime ?? now,
          meta.presentationTime !== undefined ? 'rvfc-presentationTime' : 'rvfc-now',
          meta.captureTime,
          meta.mediaTime,
        )
        this.schedule()
      })
    } else {
      this.rafHandle = requestAnimationFrame((now) => {
        this.rafHandle = null
        // rAF runs at display rate; skip ticks where the video has no new frame.
        const mediaTime = this.video.currentTime
        if (mediaTime !== this.lastRafMediaTime) {
          this.lastRafMediaTime = mediaTime
          this.process(now, 'raf', undefined, mediaTime)
        }
        this.schedule()
      })
    }
  }

  private process(
    frameTimeMs: number,
    frameTimeSource: FrameTimeSource,
    captureTimeMs: number | undefined,
    mediaTime: number,
  ): void {
    const landmarker = this.landmarker
    if (!landmarker || this.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return
    try {
      const timestamp = this.clock.next(performance.now())
      const t0 = performance.now()
      const result = landmarker.detectForVideo(this.video, timestamp)
      const inferenceMs = performance.now() - t0
      const landmarks = result.landmarks[0] ?? null
      const worldLandmarks = result.worldLandmarks[0] ?? null
      this.options.onResult({
        frameTimeMs,
        frameTimeSource,
        captureTimeMs,
        mediaTime,
        inferenceMs,
        landmarks: landmarks && worldLandmarks ? landmarks : null,
        worldLandmarks: landmarks && worldLandmarks ? worldLandmarks : null,
      })
    } catch (e) {
      this.options.onError?.(e)
    }
  }
}

async function createLandmarker(model: PoseModel): Promise<{ instance: PoseLandmarker; delegate: 'GPU' | 'CPU' }> {
  const fileset = await FilesetResolver.forVisionTasks(`${MEDIAPIPE_BASE}/wasm`)
  const make = (delegate: 'GPU' | 'CPU') =>
    PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: modelUrl(model), delegate },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    })
  try {
    return { instance: await make('GPU'), delegate: 'GPU' }
  } catch (e) {
    console.warn('PoseLandmarker GPU delegate failed, falling back to CPU', e)
    return { instance: await make('CPU'), delegate: 'CPU' }
  }
}

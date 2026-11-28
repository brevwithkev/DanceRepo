// Pose recording format: what the "Record pose" button saves, and what test fixtures in
// src/scoring/__fixtures__/ use. Pure TypeScript, no DOM or MediaPipe imports.
//
// Landmarks are stored exactly as MediaPipe reports them for the player (never mirrored).
// `landmarks` are normalized image coordinates; `worldLandmarks` are metres, hip-centred.

export const RECORDING_FORMAT = 'jd-pose-recording'
export const RECORDING_VERSION = 1
export const RECORDING_LANDMARKS = 33

export interface RecordedLandmark {
  x: number
  y: number
  z: number
  visibility: number
}

export interface RecordingFrame {
  /** Seconds since the recording started (from camera frame arrival times). */
  t: number
  landmarks: RecordedLandmark[]
  worldLandmarks: RecordedLandmark[]
}

export interface PoseRecording {
  format: typeof RECORDING_FORMAT
  version: typeof RECORDING_VERSION
  /** Model that produced the landmarks, e.g. "pose_landmarker_lite". */
  model: string
  /** ISO 8601 wall-clock time the recording started. */
  createdAt: string
  /** Frames where a person was detected, in increasing t. Frames with no person are omitted. */
  frames: RecordingFrame[]
}

export type ValidationResult = { ok: true; recording: PoseRecording } | { ok: false; errors: string[] }

const MAX_ERRORS = 20

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

function checkLandmarks(v: unknown, where: string, errors: string[]): void {
  if (!Array.isArray(v)) {
    errors.push(`${where}: must be an array`)
    return
  }
  if (v.length !== RECORDING_LANDMARKS) {
    errors.push(`${where}: expected ${RECORDING_LANDMARKS} landmarks, got ${v.length}`)
    return
  }
  v.forEach((lm, i) => {
    if (!isObject(lm)) {
      errors.push(`${where}[${i}]: must be an object`)
      return
    }
    for (const key of ['x', 'y', 'z', 'visibility'] as const) {
      if (!isFiniteNumber(lm[key])) errors.push(`${where}[${i}].${key}: must be a finite number`)
    }
  })
}

/** Validates an unknown value (e.g. parsed JSON) as a PoseRecording. */
export function validateRecording(data: unknown): ValidationResult {
  const errors: string[] = []
  if (!isObject(data)) return { ok: false, errors: ['recording: must be an object'] }

  if (data.format !== RECORDING_FORMAT) errors.push(`format: must be "${RECORDING_FORMAT}"`)
  if (data.version !== RECORDING_VERSION) errors.push(`version: must be ${RECORDING_VERSION}`)
  if (typeof data.model !== 'string' || data.model.length === 0) errors.push('model: must be a non-empty string')
  if (typeof data.createdAt !== 'string' || Number.isNaN(Date.parse(data.createdAt)))
    errors.push('createdAt: must be an ISO date string')

  if (!Array.isArray(data.frames)) {
    errors.push('frames: must be an array')
  } else {
    let prevT = -Infinity
    data.frames.forEach((frame, i) => {
      if (errors.length >= MAX_ERRORS) return
      const where = `frames[${i}]`
      if (!isObject(frame)) {
        errors.push(`${where}: must be an object`)
        return
      }
      if (!isFiniteNumber(frame.t) || frame.t < 0) {
        errors.push(`${where}.t: must be a finite number >= 0`)
      } else {
        if (frame.t <= prevT) errors.push(`${where}.t: must be strictly increasing (${frame.t} after ${prevT})`)
        prevT = frame.t
      }
      checkLandmarks(frame.landmarks, `${where}.landmarks`, errors)
      checkLandmarks(frame.worldLandmarks, `${where}.worldLandmarks`, errors)
    })
  }

  return errors.length ? { ok: false, errors: errors.slice(0, MAX_ERRORS) } : { ok: true, recording: data as unknown as PoseRecording }
}

// 1e-5 is ~0.01 px in normalized coordinates and 0.01 mm in world coordinates.
function round5(x: number): number {
  return Math.round(x * 1e5) / 1e5
}

function copyLandmarks(lms: readonly RecordedLandmark[]): RecordedLandmark[] {
  return lms.map((p) => ({ x: round5(p.x), y: round5(p.y), z: round5(p.z), visibility: round5(p.visibility) }))
}

/**
 * Builds a recording from a stream of pose results. Feed it every result; it starts the
 * clock at the first result it sees and reports done once durationS has elapsed.
 */
export class PoseRecorder {
  private startMs: number | null = null
  private frames: RecordingFrame[] = []
  private finished = false
  private readonly createdAt: string
  private readonly model: string
  private readonly durationS: number

  constructor(model: string, durationS = 10, now: Date = new Date()) {
    this.model = model
    this.durationS = durationS
    this.createdAt = now.toISOString()
  }

  get done(): boolean {
    return this.finished
  }

  /** Seconds recorded so far. */
  get elapsedS(): number {
    return this.frames.length ? this.frames[this.frames.length - 1].t : 0
  }

  /**
   * Adds one result. frameTimeMs is when the camera frame arrived (performance.now ms).
   * landmarks/worldLandmarks are null when no person was detected. Returns done.
   */
  add(
    frameTimeMs: number,
    landmarks: readonly RecordedLandmark[] | null,
    worldLandmarks: readonly RecordedLandmark[] | null,
  ): boolean {
    if (this.finished) return true
    if (this.startMs === null) this.startMs = frameTimeMs
    const t = Math.round(frameTimeMs - this.startMs) / 1000
    if (t >= this.durationS) {
      this.finished = true
      return true
    }
    const prev = this.frames.length ? this.frames[this.frames.length - 1].t : -Infinity
    if (landmarks && worldLandmarks && t > prev) {
      this.frames.push({ t, landmarks: copyLandmarks(landmarks), worldLandmarks: copyLandmarks(worldLandmarks) })
    }
    return false
  }

  toRecording(): PoseRecording {
    return {
      format: RECORDING_FORMAT,
      version: RECORDING_VERSION,
      model: this.model,
      createdAt: this.createdAt,
      frames: this.frames,
    }
  }
}

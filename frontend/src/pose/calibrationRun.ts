// "Download run" file for /calibrate: everything needed to re-analyse one calibration run
// offline (e.g. re-run estimateLatency with other options, or compare frame timestamps).
// Pure TypeScript, no DOM or MediaPipe code. (The type-only import below is erased at build.)
//
// Clock: every `t` here is the heard-beat clock, seconds since measured beat 0 was heard
// (its scheduled time + audioOutputLatencyMs). Frame `t` is computed from frameTimeMs, the
// rVFC presentationTime (see frameTimeSource), not from captureTimeMs; captureTimeMs is kept
// raw so the two can be compared.
import type { Clap, LatencyOptions, LatencyResult } from '../scoring/latency'
import { LEFT_WRIST, RIGHT_WRIST } from '../scoring/latency'
import type { FrameTimeSource } from './poseTracker'

export const CALIBRATION_RUN_FORMAT = 'jd-calibration-run'
export const CALIBRATION_RUN_VERSION = 1

export interface RunLandmark {
  x: number
  y: number
  z: number
  visibility: number
}

export interface Wrists {
  left: RunLandmark
  right: RunLandmark
}

export interface CalibrationRunFrame {
  /** Heard-beat clock (s), computed from frameTimeMs. */
  t: number
  /** Which timestamp `t` was computed from. Always frameTimeMs in this version. */
  tFrom: 'frameTimeMs'
  /** performance.now() ms of the frame as stamped by the pose tracker. */
  frameTimeMs: number
  /** What frameTimeMs is: rVFC presentationTime, rVFC callback time, or rAF time (fallback). */
  frameTimeSource: FrameTimeSource
  /** rVFC captureTime (performance.now() ms) if the browser reported it, else null. Not used for t. */
  captureTimeMs: number | null
  /** World-landmark wrists (metres), or null when no person was detected. */
  wrists: Wrists | null
  /** Normalized image-landmark wrists, or null when no person was detected. */
  imageWrists: Wrists | null
}

export interface CalibrationRun {
  format: typeof CALIBRATION_RUN_FORMAT
  version: typeof CALIBRATION_RUN_VERSION
  createdAt: string
  model: string
  bpm: number
  /** Count-in beat times (heard clock, s). Clicked and flashed, not measured. */
  countInBeats: number[]
  /** Measured beat times (heard clock, s). */
  beats: number[]
  /** performance.now() ms at which measured beat 0 was scheduled on the audio clock. */
  scheduledBeat0PerfMs: number
  /** Audio output latency used for the heard clock (ms) = (outputLatency + baseLatency) * 1000. */
  audioOutputLatencyMs: number
  /** Raw AudioContext values (s) as the browser reported them, or null if unavailable. */
  reported: { outputLatencyS: number | null; baseLatencyS: number | null }
  /** Estimator options in effect. */
  options: LatencyOptions
  result: {
    ok: boolean
    reason: string | null
    latencyMs: number | null
    inliers: number | null
    spreadMs: number | null
  }
  /** Detected claps (heard clock), with their matched beat, offset and inlier flag. */
  claps: Clap[]
  frames: CalibrationRunFrame[]
}

// 1e-5 is ~0.01 px in normalized coordinates and 0.01 mm in world coordinates.
const round5 = (x: number) => Math.round(x * 1e5) / 1e5
// Times: microsecond precision is plenty.
const roundT = (x: number) => Math.round(x * 1e6) / 1e6
const roundMs = (x: number) => Math.round(x * 1e3) / 1e3

type Lm = { x: number; y: number; z: number; visibility?: number }

function wristsOf(lms: readonly Lm[] | null): Wrists | null {
  if (!lms || lms.length <= RIGHT_WRIST) return null
  const copy = (p: Lm): RunLandmark => ({
    x: round5(p.x),
    y: round5(p.y),
    z: round5(p.z),
    visibility: round5(p.visibility ?? 0),
  })
  return { left: copy(lms[LEFT_WRIST]), right: copy(lms[RIGHT_WRIST]) }
}

/** The subset of a pose result the run file needs. */
export interface RunFrameInput {
  frameTimeMs: number
  frameTimeSource: FrameTimeSource
  captureTimeMs?: number
  landmarks: readonly Lm[] | null
  worldLandmarks: readonly Lm[] | null
}

/** One frame of the run file. `t` is the heard-beat clock value computed from frameTimeMs. */
export function toRunFrame(r: RunFrameInput, t: number): CalibrationRunFrame {
  return {
    t: roundT(t),
    tFrom: 'frameTimeMs',
    frameTimeMs: roundMs(r.frameTimeMs),
    frameTimeSource: r.frameTimeSource,
    captureTimeMs: typeof r.captureTimeMs === 'number' && Number.isFinite(r.captureTimeMs) ? roundMs(r.captureTimeMs) : null,
    wrists: wristsOf(r.worldLandmarks),
    imageWrists: wristsOf(r.landmarks),
  }
}

export interface BuildRunInput {
  model: string
  bpm: number
  countInBeats: readonly number[]
  beats: readonly number[]
  scheduledBeat0PerfMs: number
  audioOutputLatencyMs: number
  outputLatencyS?: number
  baseLatencyS?: number
  options: LatencyOptions
  result: LatencyResult
  frames: readonly CalibrationRunFrame[]
  now?: Date
}

const finiteOrNull = (v: number | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v : null)

export function buildCalibrationRun(i: BuildRunInput): CalibrationRun {
  const r = i.result
  return {
    format: CALIBRATION_RUN_FORMAT,
    version: CALIBRATION_RUN_VERSION,
    createdAt: (i.now ?? new Date()).toISOString(),
    model: i.model,
    bpm: i.bpm,
    countInBeats: i.countInBeats.map(roundT),
    beats: i.beats.map(roundT),
    scheduledBeat0PerfMs: roundMs(i.scheduledBeat0PerfMs),
    audioOutputLatencyMs: roundMs(i.audioOutputLatencyMs),
    reported: { outputLatencyS: finiteOrNull(i.outputLatencyS), baseLatencyS: finiteOrNull(i.baseLatencyS) },
    options: { ...i.options },
    result: {
      ok: r.ok,
      reason: r.ok ? null : r.reason,
      latencyMs: finiteOrNull(r.latencyMs),
      inliers: finiteOrNull(r.inliers),
      spreadMs: finiteOrNull(r.spreadMs),
    },
    claps: r.claps.map((c) => ({
      ...c,
      t: roundT(c.t),
      prominence: round5(c.prominence),
      offsetMs: c.offsetMs === null ? null : roundMs(c.offsetMs),
    })),
    frames: [...i.frames],
  }
}

/** File name like calibration-20261127-221503.json. */
export function calibrationRunFilename(run: CalibrationRun): string {
  const stamp = run.createdAt.replace(/[-:]/g, '').replace(/\..*$/, '').replace('T', '-')
  return `calibration-${stamp}.json`
}

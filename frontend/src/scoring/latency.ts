// Latency calibration: estimate how late the player's movement shows up relative to the
// beat. Pure TypeScript, no DOM/camera code, so it runs in vitest and offline tools.
//
// Input times are seconds on one clock: seconds since beat 0 was HEARD (scheduled audio time +
// the browser's reported audio output latency, which is also when the flash appears). Frame
// times are when each camera frame arrived, converted with toHeardBeatClock. The result is the
// player's timing + camera and inference delay, but NOT the speaker delay: in play, song time
// comes from the video, which Chrome keeps in sync with what the player hears, so the speaker
// delay is already absorbed there and must not be counted twice. The reported output latency
// is saved separately (audio_output_latency_ms) for diagnostics.
//
// Method: the player claps on each beat. A clap is the moment the wrists are closest together.
// (Peak hand velocity happens before the pose is reached, which biased an earlier
// hand-raise version early.)
//   1. Wrist-to-wrist distance from the world landmarks (metres, 3D).
//   2. Zero-phase Gaussian smoothing in time (no delay added); handles irregular frame times.
//   3. Local minima that are deep enough (prominence) are claps; each is refined between
//      frames with parabolic interpolation.
//   4. Each clap is matched to the nearest beat; offset = clap - beat.
//   5. Offsets more than 150 ms from the median are dropped; latency = median of the rest.
//   6. Rejected if fewer than 10 beats are matched or the spread (std dev) is above 60 ms.

export const LEFT_WRIST = 15
export const RIGHT_WRIST = 16

type Point = { x: number; y: number; z: number; visibility?: number }

export interface LatencyFrame {
  /** Seconds, same clock as the beat times. */
  t: number
  /** 33 world landmarks (metres), or null when no person was detected. */
  worldLandmarks: readonly Point[] | null
}

export interface LatencyOptions {
  /** Gaussian smoothing sigma in seconds. */
  smoothSigmaS: number
  /** A clap's distance minimum must be at least this far (m) below the distance on both sides. */
  minProminenceM: number
  /** ...and at least this fraction of the 90th-percentile prominence of all candidates. */
  relativeThreshold: number
  /** Two claps closer than this (s) keep only the deeper one; also the prominence search span. Default: half a beat. */
  minClapSeparationS?: number
  /** Gaps between frames longer than this (s) break smoothing and minimum detection. */
  maxFrameGapS: number
  /** Offsets further than this (ms) from the median offset are dropped. */
  outlierMs: number
  /** Fewer matched beats than this and the calibration is rejected. */
  minInliers: number
  /** A spread (std dev of the matched offsets) above this (ms) and the calibration is rejected. */
  maxSpreadMs: number
}

export const DEFAULT_LATENCY_OPTIONS: LatencyOptions = {
  smoothSigmaS: 0.03,
  minProminenceM: 0.12,
  relativeThreshold: 0.35,
  maxFrameGapS: 0.25,
  outlierMs: 150,
  minInliers: 10,
  maxSpreadMs: 60,
}

export interface Clap {
  /** Clap time (s), refined to sub-frame precision. */
  t: number
  /** How far (m) the wrist distance dips below its surroundings. */
  prominence: number
  /** Index of the nearest beat, or null if the clap is outside the beat range. */
  beat: number | null
  /** Clap time minus nearest beat time (ms), or null if unmatched. */
  offsetMs: number | null
  /** True if this clap's offset was used for the final median. */
  inlier: boolean
}

export type LatencyResult =
  | {
      ok: true
      latencyMs: number
      /** Number of beats matched after outlier removal. */
      inliers: number
      /** Standard deviation of the matched offsets (ms): how steady the player was. */
      spreadMs: number
      claps: Clap[]
    }
  | {
      ok: false
      reason: string
      /** Present when enough claps were found to compute them. */
      latencyMs?: number
      inliers?: number
      spreadMs?: number
      claps: Clap[]
    }

/**
 * Audio output latency (ms) from an AudioContext's reported values (seconds): baseLatency
 * (Web Audio processing) + outputLatency (device to speaker). Missing/invalid values count as 0.
 */
export function audioOutputLatencyMs(outputLatencyS: number | undefined, baseLatencyS: number | undefined): number {
  const s = (v: number | undefined) => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : 0)
  return (s(outputLatencyS) + s(baseLatencyS)) * 1000
}

/**
 * Converts a camera frame time (performance.now() ms) to the calibration clock: seconds since
 * beat 0 was heard, i.e. since its scheduled time plus the audio output latency.
 */
export function toHeardBeatClock(frameTimeMs: number, scheduledBeat0Ms: number, outputLatencyMs: number): number {
  return (frameTimeMs - (scheduledBeat0Ms + outputLatencyMs)) / 1000
}

/** Beat times (s) for a metronome starting at t = startS. */
export function metronomeBeats(bpm: number, count: number, startS = 0): number[] {
  const interval = 60 / bpm
  return Array.from({ length: count }, (_, i) => startS + i * interval)
}

/** True if a person is detected but either wrist's visibility is below the threshold. */
export function lowWristVisibility(landmarks: readonly Point[] | null, threshold = 0.5): boolean {
  if (!landmarks || landmarks.length <= RIGHT_WRIST) return false
  const v = (p: Point) => p.visibility ?? 1
  return v(landmarks[LEFT_WRIST]) < threshold || v(landmarks[RIGHT_WRIST]) < threshold
}

export function median(values: readonly number[]): number {
  if (values.length === 0) return NaN
  const s = [...values].sort((a, b) => a - b)
  const mid = s.length >> 1
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2
}

function quantile(values: readonly number[], q: number): number {
  if (values.length === 0) return NaN
  const s = [...values].sort((a, b) => a - b)
  const pos = (s.length - 1) * q
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  return s[lo] + (s[hi] - s[lo]) * (pos - lo)
}

/** Wrist-to-wrist distance (m), one sample per frame with a person, in time order. */
export function wristDistance(frames: readonly LatencyFrame[]): { t: number[]; d: number[] } {
  const samples = frames
    .filter((f) => f.worldLandmarks && f.worldLandmarks.length > RIGHT_WRIST && Number.isFinite(f.t))
    .map((f) => {
      const a = f.worldLandmarks![LEFT_WRIST]
      const b = f.worldLandmarks![RIGHT_WRIST]
      return { t: f.t, d: Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) }
    })
    .filter((s) => Number.isFinite(s.d))
    .sort((a, b) => a.t - b.t)
  const t: number[] = []
  const d: number[] = []
  for (const s of samples) {
    if (t.length && s.t <= t[t.length - 1]) continue // duplicate timestamp: keep the first
    t.push(s.t)
    d.push(s.d)
  }
  return { t, d }
}

/** Zero-phase Gaussian smoothing over irregular sample times. Does not cross gaps. */
export function gaussianSmooth(t: readonly number[], x: readonly number[], sigmaS: number, maxGapS = Infinity): number[] {
  if (sigmaS <= 0) return [...x]
  const radius = 3 * sigmaS
  return x.map((_, i) => {
    let sw = 0
    let sx = 0
    for (let j = i; j >= 0 && t[i] - t[j] <= radius; j--) {
      if (j < i && t[j + 1] - t[j] > maxGapS) break
      const w = Math.exp(-0.5 * ((t[i] - t[j]) / sigmaS) ** 2)
      sw += w
      sx += w * x[j]
    }
    for (let j = i + 1; j < x.length && t[j] - t[i] <= radius; j++) {
      if (t[j] - t[j - 1] > maxGapS) break
      const w = Math.exp(-0.5 * ((t[j] - t[i]) / sigmaS) ** 2)
      sw += w
      sx += w * x[j]
    }
    return sx / sw
  })
}

/**
 * Vertex of the parabola through three (t, x) points with irregular spacing. Returns the middle
 * point if the parabola doesn't open the right way or its vertex falls outside [t0, t2].
 */
export function parabolicVertex(
  t0: number,
  x0: number,
  t1: number,
  x1: number,
  t2: number,
  x2: number,
  kind: 'min' | 'max',
): { t: number; x: number } {
  const d0 = (t0 - t1) * (t0 - t2)
  const d1 = (t1 - t0) * (t1 - t2)
  const d2 = (t2 - t0) * (t2 - t1)
  const a = x0 / d0 + x1 / d1 + x2 / d2
  const b = -(x0 * (t1 + t2)) / d0 - (x1 * (t0 + t2)) / d1 - (x2 * (t0 + t1)) / d2
  const c = (x0 * t1 * t2) / d0 + (x1 * t0 * t2) / d1 + (x2 * t0 * t1) / d2
  if (!(kind === 'min' ? a > 0 : a < 0)) return { t: t1, x: x1 }
  const tv = -b / (2 * a)
  if (!(tv >= t0 && tv <= t2)) return { t: t1, x: x1 }
  return { t: tv, x: a * tv * tv + b * tv + c }
}

/** Claps (t in s, prominence in m), in time order. */
export function detectClaps(
  frames: readonly LatencyFrame[],
  options: Partial<LatencyOptions> & { minClapSeparationS: number },
): { t: number; prominence: number }[] {
  const o = { ...DEFAULT_LATENCY_OPTIONS, ...options }
  const W = o.minClapSeparationS
  const { t, d: raw } = wristDistance(frames)
  if (t.length < 3) return []
  const d = gaussianSmooth(t, raw, o.smoothSigmaS, o.maxFrameGapS)

  const candidates: { t: number; prominence: number }[] = []
  for (let i = 1; i < d.length - 1; i++) {
    // Need real neighbours on both sides to call this a minimum.
    if (t[i] - t[i - 1] > o.maxFrameGapS || t[i + 1] - t[i] > o.maxFrameGapS) continue
    if (!(d[i] <= d[i - 1] && d[i] < d[i + 1])) continue
    // Prominence: how far the dip is below the highest distance on EACH side within W.
    let left = d[i]
    for (let j = i - 1; j >= 0 && t[i] - t[j] <= W; j--) left = Math.max(left, d[j])
    let right = d[i]
    for (let j = i + 1; j < d.length && t[j] - t[i] <= W; j++) right = Math.max(right, d[j])
    const v = parabolicVertex(t[i - 1], d[i - 1], t[i], d[i], t[i + 1], d[i + 1], 'min')
    candidates.push({ t: v.t, prominence: Math.min(left, right) - v.x })
  }

  const threshold = Math.max(
    o.minProminenceM,
    o.relativeThreshold * (quantile(candidates.map((c) => c.prominence), 0.9) || 0),
  )
  // Non-maximum suppression: deepest claps first, drop anything too close to a kept one.
  const kept: { t: number; prominence: number }[] = []
  for (const c of candidates.filter((c) => c.prominence >= threshold).sort((a, b) => b.prominence - a.prominence)) {
    if (kept.every((k) => Math.abs(k.t - c.t) >= W)) kept.push(c)
  }
  return kept.sort((a, b) => a.t - b.t)
}

/**
 * Estimates latency (ms) from a calibration session: the pose stream while the player clapped
 * on each beat, and the measured beat times (count-in beats excluded). Positive means the clap
 * shows up after the beat is heard.
 */
export function estimateLatency(
  frames: readonly LatencyFrame[],
  beatTimes: readonly number[],
  options: Partial<LatencyOptions> = {},
): LatencyResult {
  if (beatTimes.length < 2) return { ok: false, reason: 'Need at least 2 beats', claps: [] }
  const beats = [...beatTimes].sort((a, b) => a - b)
  const interval = median(beats.slice(1).map((b, i) => b - beats[i]))
  const o = { ...DEFAULT_LATENCY_OPTIONS, minClapSeparationS: interval / 2, ...options }
  const found = detectClaps(frames, o)

  // Match each clap to the nearest beat. Claps more than half a beat outside the measured
  // range (e.g. count-in claps) don't belong to any beat.
  const claps: Clap[] = found.map((c) => {
    let best = 0
    for (let i = 1; i < beats.length; i++) if (Math.abs(c.t - beats[i]) < Math.abs(c.t - beats[best])) best = i
    const off = c.t - beats[best]
    const matched = Math.abs(off) <= interval / 2
    return {
      t: c.t,
      prominence: c.prominence,
      beat: matched ? best : null,
      offsetMs: matched ? off * 1000 : null,
      inlier: false,
    }
  })

  const matched = claps.filter((c) => c.offsetMs !== null)
  if (matched.length === 0) return { ok: false, reason: 'No claps detected', claps }

  const med = median(matched.map((c) => c.offsetMs!))
  for (const c of matched) c.inlier = Math.abs(c.offsetMs! - med) <= o.outlierMs
  const inlierOffsets = matched.filter((c) => c.inlier).map((c) => c.offsetMs!)
  const inliers = new Set(matched.filter((c) => c.inlier).map((c) => c.beat)).size

  const latencyMs = median(inlierOffsets)
  const mean = inlierOffsets.reduce((s, x) => s + x, 0) / inlierOffsets.length
  const spreadMs = Math.sqrt(inlierOffsets.reduce((s, x) => s + (x - mean) ** 2, 0) / inlierOffsets.length)

  if (inliers < o.minInliers) {
    return {
      ok: false,
      reason: `Only ${inliers} of ${beats.length} beats matched (need ${o.minInliers})`,
      latencyMs,
      inliers,
      spreadMs,
      claps,
    }
  }
  if (spreadMs > o.maxSpreadMs) {
    return {
      ok: false,
      reason: `Claps too uneven: spread ±${Math.round(spreadMs)} ms (max ${o.maxSpreadMs})`,
      latencyMs,
      inliers,
      spreadMs,
      claps,
    }
  }
  return { ok: true, latencyMs, inliers, spreadMs, claps }
}

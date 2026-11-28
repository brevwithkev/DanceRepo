import { describe, expect, it } from 'vitest'
import {
  LEFT_WRIST,
  RIGHT_WRIST,
  audioOutputLatencyMs,
  estimateLatency,
  gaussianSmooth,
  lowWristVisibility,
  median,
  metronomeBeats,
  parabolicVertex,
  toHeardBeatClock,
  type LatencyFrame,
} from './latency'

const BPM = 100
const INTERVAL = 60 / BPM
const BEATS = metronomeBeats(BPM, 16, 1.0)

/** Deterministic PRNG so the noisy synthetic stream is the same on every run. */
function lcg(seed: number): () => number {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 2 ** 32
  }
}

interface SyntheticOptions {
  delayMs: number
  /** Beat indices the player misses (no clap). */
  missed?: number[]
  /** Extra clap times (s), not on any beat. */
  extra?: number[]
  /** Per-beat extra offset (ms), e.g. to make the player uneven. */
  jitterMs?: (beat: number) => number
  fps?: number
  seed?: number
  /** Dip width (s) while the hands come together / move apart. Asymmetric like a real clap. */
  approachSigma?: number
  releaseSigma?: number
  /** First frame time (s); earlier than 0 to cover count-in claps. */
  startS?: number
}

/**
 * Wrists 0.6 m apart; each clap is a dip to 0.05 m whose minimum (hands together) sits exactly
 * at beat + delay. Frames arrive at ~30 fps with timing jitter and 3 mm noise per coordinate.
 */
function synthetic({
  delayMs,
  missed = [],
  extra = [],
  jitterMs = () => 0,
  fps = 30,
  seed = 1,
  approachSigma = 0.06,
  releaseSigma = 0.06,
  startS = 0,
}: SyntheticOptions): LatencyFrame[] {
  const rand = lcg(seed)
  const claps = [
    ...BEATS.map((b, i) => (missed.includes(i) ? null : b + (delayMs + jitterMs(i)) / 1000)).filter(
      (c): c is number => c !== null,
    ),
    ...extra,
  ]
  const frames: LatencyFrame[] = []
  const end = BEATS[BEATS.length - 1] + 1.5
  for (let n = 0; startS + n / fps < end; n++) {
    const t = startS + n / fps + (rand() - 0.5) * 0.008
    let d = 0.6
    for (const c of claps) {
      const s = t < c ? approachSigma : releaseSigma
      d -= 0.55 * Math.exp(-0.5 * ((t - c) / s) ** 2)
    }
    const noise = () => (rand() - 0.5) * 0.006
    const lms = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 1 }))
    lms[LEFT_WRIST] = { x: -d / 2 + noise(), y: -0.1 + noise(), z: noise(), visibility: 1 }
    lms[RIGHT_WRIST] = { x: d / 2 + noise(), y: -0.1 + noise(), z: noise(), visibility: 1 }
    frames.push({ t, worldLandmarks: lms })
  }
  return frames
}

const within = (actual: number, expected: number, tol = 30) => Math.abs(actual - expected) <= tol

describe('estimateLatency (clap detection)', () => {
  it('measures a clap stream delayed by 200 ms as 200 +/- 30 ms', () => {
    const r = estimateLatency(synthetic({ delayMs: 200 }), BEATS)
    expect(r.ok).toBe(true)
    if (!r.ok) return
    expect(within(r.latencyMs, 200)).toBe(true)
    expect(r.inliers).toBe(16)
  })

  it('measures 200 +/- 30 ms with 2 missed claps and 2 extra claps', () => {
    // Each extra clap sits in the gap left by a missed beat, far (>= 200 ms) from the true
    // latency, so it is detected, matched to a beat, and rejected as an outlier.
    const extra = [BEATS[3], BEATS[10] - 0.05]
    const r = estimateLatency(synthetic({ delayMs: 200, missed: [3, 10], extra, seed: 7 }), BEATS)
    expect(r.ok).toBe(true)
    if (!r.ok) return
    expect(within(r.latencyMs, 200)).toBe(true)
    expect(r.inliers).toBe(14)
    const rejected = r.claps.filter((c) => !c.inlier)
    expect(rejected.map((c) => c.t)).toHaveLength(2)
    rejected.forEach((c, i) => expect(Math.abs(c.t - extra[i])).toBeLessThan(0.03))
  })

  it('finds the moment the wrists are closest, not when they move fastest (asymmetric clap)', () => {
    // Fast approach, slow release: the steepest part of the dip is well before the minimum.
    const r = estimateLatency(synthetic({ delayMs: 200, approachSigma: 0.04, releaseSigma: 0.12, seed: 9 }), BEATS)
    expect(r.ok).toBe(true)
    if (r.ok) expect(within(r.latencyMs, 200)).toBe(true)
  })

  it('ignores count-in claps before the measured beats', () => {
    const countIn = [4, 3, 2, 1].map((k) => BEATS[0] - k * INTERVAL + 0.2)
    const r = estimateLatency(synthetic({ delayMs: 200, extra: countIn, seed: 4, startS: -2 }), BEATS)
    expect(r.ok).toBe(true)
    if (!r.ok) return
    expect(within(r.latencyMs, 200)).toBe(true)
    expect(r.inliers).toBe(16)
    expect(r.claps.filter((c) => c.beat === null)).toHaveLength(4)
  })

  it('works with zero and negative (anticipating) latency', () => {
    for (const delayMs of [0, -60, 120]) {
      const r = estimateLatency(synthetic({ delayMs, seed: 3 }), BEATS)
      expect(r.ok).toBe(true)
      if (r.ok) expect(within(r.latencyMs, delayMs)).toBe(true)
    }
  })

  it('works on a 15 fps stream (parabolic refinement between frames)', () => {
    const r = estimateLatency(synthetic({ delayMs: 200, fps: 15, seed: 5 }), BEATS)
    expect(r.ok).toBe(true)
    if (r.ok) expect(within(r.latencyMs, 200)).toBe(true)
  })

  it('ignores frames with no person', () => {
    const frames = synthetic({ delayMs: 200 }).map((f, i) => (i % 10 === 0 ? { ...f, worldLandmarks: null } : f))
    const r = estimateLatency(frames, BEATS)
    expect(r.ok).toBe(true)
    if (r.ok) expect(within(r.latencyMs, 200)).toBe(true)
  })

  it('accepts exactly 10 matched beats', () => {
    const r = estimateLatency(synthetic({ delayMs: 200, missed: [0, 2, 4, 6, 8, 10] }), BEATS)
    expect(r.ok).toBe(true)
    if (r.ok) expect(r.inliers).toBe(10)
  })

  it('rejects fewer than 10 matched beats', () => {
    const r = estimateLatency(synthetic({ delayMs: 200, missed: [0, 2, 4, 6, 8, 10, 12] }), BEATS)
    expect(r.ok).toBe(false)
    if (!r.ok) {
      expect(r.reason).toMatch(/Only 9 of 16 beats matched/)
      expect(r.inliers).toBe(9)
    }
  })

  it('rejects a spread above 60 ms', () => {
    // Alternating 120 / 280 ms: all within 150 ms of the median, but std dev 80 ms.
    const r = estimateLatency(synthetic({ delayMs: 200, jitterMs: (i) => (i % 2 ? 80 : -80) }), BEATS)
    expect(r.ok).toBe(false)
    if (!r.ok) {
      expect(r.reason).toMatch(/spread/)
      expect(r.spreadMs).toBeGreaterThan(60)
    }
  })

  it('accepts a moderately uneven player (spread ~40 ms)', () => {
    const r = estimateLatency(synthetic({ delayMs: 200, jitterMs: (i) => (i % 2 ? 40 : -40) }), BEATS)
    expect(r.ok).toBe(true)
    if (r.ok) expect(within(r.latencyMs, 200)).toBe(true)
  })

  it('fails when the player never claps', () => {
    const r = estimateLatency(synthetic({ delayMs: 0, missed: BEATS.map((_, i) => i) }), BEATS)
    expect(r.ok).toBe(false)
  })

  it('fails with no frames or too few beats', () => {
    expect(estimateLatency([], BEATS).ok).toBe(false)
    expect(estimateLatency(synthetic({ delayMs: 0 }), [1]).ok).toBe(false)
  })
})

describe('heard-beat clock (latency excludes the speaker delay)', () => {
  // Camera frames arrive on the performance.now() clock. Beat 0 was scheduled at 5000 ms and
  // the browser reports 150 ms of audio output latency, so it is heard at 5150 ms. The player
  // claps 100 ms after HEARING each click. (Totals stay under half a beat, 300 ms at 100 BPM,
  // the most nearest-beat matching can measure.)
  const SCHEDULED_BEAT0_MS = 5000
  const OUTPUT_MS = 150
  const perfFrames = synthetic({ delayMs: 100, seed: 11 }).map((f) => ({
    ...f,
    perfMs: SCHEDULED_BEAT0_MS + OUTPUT_MS + f.t * 1000,
  }))

  it('measures latency from when each click is heard: 100 +/- 30 ms, not 250', () => {
    const frames = perfFrames.map((f) => ({
      t: toHeardBeatClock(f.perfMs, SCHEDULED_BEAT0_MS, OUTPUT_MS),
      worldLandmarks: f.worldLandmarks,
    }))
    const r = estimateLatency(frames, BEATS)
    expect(r.ok).toBe(true)
    if (r.ok) expect(within(r.latencyMs, 100)).toBe(true)
  })

  it('would count the speaker delay twice if measured from the scheduled time', () => {
    const frames = perfFrames.map((f) => ({
      t: toHeardBeatClock(f.perfMs, SCHEDULED_BEAT0_MS, 0),
      worldLandmarks: f.worldLandmarks,
    }))
    const r = estimateLatency(frames, BEATS)
    expect(r.ok).toBe(true)
    if (r.ok) expect(within(r.latencyMs, 250)).toBe(true)
  })

  it('toHeardBeatClock is 0 at scheduled time + output latency', () => {
    expect(toHeardBeatClock(5150, 5000, 150)).toBe(0)
    expect(toHeardBeatClock(5750, 5000, 150)).toBeCloseTo(0.6, 9)
  })

  it('audioOutputLatencyMs sums outputLatency and baseLatency, treating missing values as 0', () => {
    expect(audioOutputLatencyMs(0.04, 0.01)).toBeCloseTo(50, 9)
    expect(audioOutputLatencyMs(undefined, 0.01)).toBeCloseTo(10, 9)
    expect(audioOutputLatencyMs(NaN, undefined)).toBe(0)
    expect(audioOutputLatencyMs(-1, 0)).toBe(0)
  })
})

describe('helpers', () => {
  it('metronomeBeats spaces beats 0.6 s apart at 100 BPM, including negative starts', () => {
    expect(metronomeBeats(100, 3, 2)).toEqual([2, 2.6, 3.2])
    expect(metronomeBeats(100, 2, -1.2)).toEqual([-1.2, -0.6])
  })

  it('median handles odd, even and empty inputs', () => {
    expect(median([3, 1, 2])).toBe(2)
    expect(median([4, 1, 3, 2])).toBe(2.5)
    expect(median([])).toBeNaN()
  })

  it('gaussianSmooth is zero-phase (does not shift a symmetric dip)', () => {
    const t = Array.from({ length: 101 }, (_, i) => i / 30)
    const x = t.map((ti) => 1 - Math.exp(-0.5 * ((ti - 5 / 3) / 0.1) ** 2))
    const s = gaussianSmooth(t, x, 0.03)
    expect(s.indexOf(Math.min(...s))).toBe(x.indexOf(Math.min(...x)))
  })

  it('parabolicVertex finds a minimum between irregular samples', () => {
    const f = (t: number) => 2 * (t - 0.37) ** 2 + 0.1
    const v = parabolicVertex(0.3, f(0.3), 0.35, f(0.35), 0.42, f(0.42), 'min')
    expect(v.t).toBeCloseTo(0.37, 9)
    expect(v.x).toBeCloseTo(0.1, 9)
    // A maximum-shaped triple has no minimum vertex: fall back to the middle sample.
    expect(parabolicVertex(0, 0, 1, 1, 2, 0, 'min')).toEqual({ t: 1, x: 1 })
  })

  it('lowWristVisibility flags either wrist below 0.5, and not when nobody is detected', () => {
    const lms = (l: number, r: number) =>
      Array.from({ length: 33 }, (_, i) => ({
        x: 0,
        y: 0,
        z: 0,
        visibility: i === LEFT_WRIST ? l : i === RIGHT_WRIST ? r : 1,
      }))
    expect(lowWristVisibility(lms(0.9, 0.9))).toBe(false)
    expect(lowWristVisibility(lms(0.49, 0.9))).toBe(true)
    expect(lowWristVisibility(lms(0.9, 0.3))).toBe(true)
    expect(lowWristVisibility(lms(0.5, 0.5))).toBe(false)
    expect(lowWristVisibility(null)).toBe(false)
  })
})

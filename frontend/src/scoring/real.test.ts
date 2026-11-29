// Scoring on real MediaPipe recordings (trimmed, landmarks only, in __fixtures__/real/).
// Times are the original recording times; each clip covers the stretch noted below.

import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { validateRecording, type PoseRecording, type RecordedLandmark } from '../pose/recording'
import { swapLabels } from './__fixtures__/synthetic'
import { compareFrame } from './compare'
import { SCORING_CONFIG, SEGMENTS } from './config'
import { playerFeatureFrames, type FeatureFrame } from './features'
import { rate } from './rating'
import { motionEnergy, scoreMove, type Move } from './scoreMove'

const load = (name: string): PoseRecording =>
  JSON.parse(readFileSync(new URL(`./__fixtures__/real/${name}.json`, import.meta.url), 'utf8'))

/** 5.8-9.8 s, lite model: arms down and still (5.9-6.4), raise, both arms held up (7.6-9.1). */
const ARMS_UP = load('arms_up')
/** 4.0-9.0 s, lite: squat (4.4-5.8, arms forward), stand still (6.4-7.6), squat (7.9-8.9). */
const SQUAT = load('squat')
/** 4.2 s of turning on the spot, lite: back to the camera ~4.1-4.5 and ~6.1-6.7 s. */
const SPIN = load('spin')
/** 4.5-9.0 s, full model: left forearm out of sight ~6.0-7.8 s (wrist visibility 0.23-0.45). */
const HIDDEN = load('hidden-arm-left-30fps-full')
/** 2.5-7.5 s of free dancing, full model, 20 fps. */
const FREEDANCE = load('freedance-20fps-full-1')

const ALL = { ARMS_UP, SQUAT, SPIN, HIDDEN, FREEDANCE }

const feats = (rec: PoseRecording): FeatureFrame[] => playerFeatureFrames(rec.frames)
const shift = (rec: PoseRecording, dt: number): PoseRecording => ({
  ...rec,
  frames: rec.frames.map((f) => ({ ...f, t: Math.round((f.t + dt) * 1000) / 1000 })),
})
const within = (fr: FeatureFrame[], a: number, b: number) => fr.filter((f) => f.t >= a && f.t < b)
const energy = (rec: PoseRecording, a: number, b: number) => {
  const fr = within(feats(rec), a, b)
  return motionEnergy(
    fr.map((f) => f.t),
    fr.map((f) => f.features),
  )
}
/** One-second moves covering [a, b). */
const movesIn = (a: number, b: number): Move[] =>
  Array.from({ length: Math.floor(b - a) }, (_, i) => ({ start: a + i, end: a + i + 1 }))
const score = (player: PoseRecording, coach: PoseRecording, moves: Move[], latencyMs = 0) => {
  const p = feats(player)
  const c = feats(coach)
  return moves.map((m) => scoreMove(p, c, m, latencyMs))
}

/** Report measured numbers in the test output (vitest --reporter=verbose shows them). */
const report = (what: string, values: Record<string, unknown>) =>
  console.log(`[real] ${what}: ${Object.entries(values).map(([k, v]) => `${k}=${typeof v === 'number' ? +v.toFixed(3) : JSON.stringify(v)}`).join(' ')}`)

describe('real fixtures', () => {
  it('are valid, trimmed recordings', () => {
    for (const [name, rec] of Object.entries(ALL)) {
      expect(validateRecording(rec).ok, name).toBe(true)
      const dur = rec.frames.at(-1)!.t - rec.frames[0].t
      expect(dur, name).toBeGreaterThan(3.5)
      expect(dur, name).toBeLessThan(5.5)
    }
  })
})

describe('motion energy on real recordings', () => {
  it('still-pose jitter is well below minCoachEnergy, dancing well above', () => {
    const still = {
      // (stretches start once the body has settled: 5.85-6.4 includes the arms coming to rest, 0.30)
      armsDown: energy(ARMS_UP, 6.0, 6.4),
      armsHeldUp: energy(ARMS_UP, 7.6, 9.1),
      standing: energy(SQUAT, 6.9, 7.6),
    }
    const moving = {
      armsRaise: energy(ARMS_UP, 6.4, 7.6),
      squats: energy(SQUAT, 4.0, 6.4),
      spin: energy(SPIN, 3.9, 8.1),
      hiddenArm: energy(HIDDEN, 4.5, 9.0),
      freedance: energy(FREEDANCE, 2.5, 7.5),
    }
    report('still rad/s', still)
    report('moving rad/s', moving)
    for (const e of Object.values(still)) {
      expect(e).toBeLessThan(SCORING_CONFIG.minCoachEnergy / 2)
      expect(e).toBeLessThan(SCORING_CONFIG.motionNoiseFloor)
    }
    for (const e of Object.values(moving)) expect(e).toBeGreaterThan(SCORING_CONFIG.minCoachEnergy * 1.5)
  })
})

describe('scoreMove on real recordings', () => {
  it('each clip compared to itself scores ~100', () => {
    const ranges: Record<string, [number, number]> = {
      ARMS_UP: [5.85, 9.7],
      SQUAT: [4.05, 8.95],
      SPIN: [3.95, 8.05],
      HIDDEN: [4.55, 8.95],
      FREEDANCE: [2.55, 7.4],
    }
    for (const [name, rec] of Object.entries(ALL)) {
      const s = score(rec, rec, movesIn(...ranges[name]))
      report(`${name} vs itself`, { scores: s.map((m) => +m.score.toFixed(1)), lags: s.map((m) => m.bestLagMs) })
      for (const m of s) {
        expect(m.unscorable, name).toBe(false)
        expect(m.score, name).toBeGreaterThan(97)
        expect(Math.abs(m.bestLagMs!), name).toBeLessThan(10)
      }
    }
  })

  it('arms held up vs a squat scores low', () => {
    const move = [{ start: 7.95, end: 8.85 }]
    const a = score(ARMS_UP, SQUAT, move)[0]
    const b = score(SQUAT, ARMS_UP, move)[0]
    report('arms_up vs squat', { score: a.score, pose: a.poseScore, reverse: b.score })
    for (const s of [a, b]) {
      expect(s.unscorable).toBe(false)
      expect(s.score).toBeLessThan(20)
      expect(rate(s.score)).toBe('X')
    }
  })

  it('freedance 250 ms late: the lag is found and the timing penalty applies; latency corrects it', () => {
    const moves = movesIn(3, 7)
    const base = score(FREEDANCE, FREEDANCE, moves)
    const late250 = score(shift(FREEDANCE, 0.25), FREEDANCE, moves)
    const late50 = score(shift(FREEDANCE, 0.05), FREEDANCE, moves)
    const corrected = score(shift(FREEDANCE, 0.25), FREEDANCE, moves, 250)
    report('freedance +250 ms', { lags: late250.map((m) => m.bestLagMs), scores: late250.map((m) => +m.score.toFixed(1)), timing: late250.map((m) => +m.timingFactor.toFixed(3)) })
    report('freedance +50 ms', { lags: late50.map((m) => m.bestLagMs), scores: late50.map((m) => +m.score.toFixed(1)) })
    report('freedance +250 ms, latency 250', { lags: corrected.map((m) => m.bestLagMs), scores: corrected.map((m) => +m.score.toFixed(1)) })
    late250.forEach((s, i) => {
      expect(s.bestLagMs).toBeGreaterThanOrEqual(240)
      expect(s.bestLagMs).toBeLessThanOrEqual(260)
      expect(s.timingFactor).toBeLessThan(0.55)
      expect(s.score).toBeLessThan(0.55 * base[i].score)
      expect(late50[i].bestLagMs).toBeGreaterThanOrEqual(40)
      expect(late50[i].bestLagMs).toBeLessThanOrEqual(60)
      expect(late50[i].timingFactor).toBe(1)
      expect(late50[i].score).toBeGreaterThan(95)
      expect(Math.abs(corrected[i].bestLagMs!)).toBeLessThan(15)
      expect(corrected[i].score).toBeGreaterThan(95)
    })
  })

  it('a frozen real pose (with real still-pose jitter) vs moving freedance rates X', () => {
    // Jitter: each still arms-up frame's offset from the stretch's mean pose.
    const still = ARMS_UP.frames.filter((f) => f.t >= 7.6 && f.t < 9.1)
    const mean = still[0].worldLandmarks.map((_, i) => {
      const m = { x: 0, y: 0, z: 0 }
      for (const f of still) {
        m.x += f.worldLandmarks[i].x / still.length
        m.y += f.worldLandmarks[i].y / still.length
        m.z += f.worldLandmarks[i].z / still.length
      }
      return m
    })
    for (const m of movesIn(3, 7)) {
      const held = FREEDANCE.frames.reduce((a, f) => (Math.abs(f.t - (m.start + 0.5)) < Math.abs(a.t - (m.start + 0.5)) ? f : a))
      const frozen: PoseRecording = {
        ...FREEDANCE,
        frames: FREEDANCE.frames.map((f, k) => {
          const j = still[k % still.length]
          const world = held.worldLandmarks.map(
            (p, i): RecordedLandmark => ({ ...p, x: p.x + j.worldLandmarks[i].x - mean[i].x, y: p.y + j.worldLandmarks[i].y - mean[i].y, z: p.z + j.worldLandmarks[i].z - mean[i].z }),
          )
          return { t: f.t, landmarks: held.landmarks, worldLandmarks: world }
        }),
      }
      const s = score(frozen, FREEDANCE, [m])[0]
      report(`frozen at ${held.t}`, { score: s.score, pose: s.poseScore, motion: s.motionFactor, playerEnergy: s.playerEnergy, coachEnergy: s.coachEnergy })
      expect(s.coachEnergy).toBeGreaterThan(SCORING_CONFIG.minCoachEnergy)
      expect(s.playerEnergy).toBeLessThan(SCORING_CONFIG.motionNoiseFloor)
      expect(rate(s.score)).toBe('X')
    }
  })
})

describe('hidden arm (real): scored on what is visible', () => {
  const LF = SEGMENTS.indexOf('leftForearm')
  const LU = SEGMENTS.indexOf('leftUpperArm')
  const cfg = SCORING_CONFIG
  /** Share of a frame's total weight that a segment gets (player and coach the same clip). */
  const share = (f: FeatureFrame, seg: number) => {
    const w = SEGMENTS.map((s, i) => (f.features.vis[i] < cfg.minSegmentVisibility ? 0 : cfg.segmentWeights[s] * f.features.vis[i]))
    return w[seg] / w.reduce((a, b) => a + b, 0)
  }
  const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

  /** The left forearm (and hand) folded back over the upper arm: a clearly different pose. */
  const foldLeftForearm = (rec: PoseRecording, a: number, b: number): PoseRecording => ({
    ...rec,
    frames: rec.frames.map((f) => {
      if (f.t < a || f.t >= b) return f
      const w = f.worldLandmarks.slice()
      const el = w[13]
      for (const i of [15, 17, 19, 21]) w[i] = { ...w[i], x: 2 * el.x - w[i].x, y: 2 * el.y - w[i].y, z: 2 * el.z - w[i].z }
      return { ...f, worldLandmarks: w }
    }),
  })

  it("the hidden forearm's weight drops to ~0, and frames stay scorable", () => {
    const fr = feats(HIDDEN)
    const hidden = within(fr, 6.0, 7.8)
    const visible = within(fr, 4.6, 5.4)
    const m = {
      hiddenForearmShare: mean(hidden.map((f) => share(f, LF))),
      hiddenUpperArmShare: mean(hidden.map((f) => share(f, LU))),
      visibleForearmShare: mean(visible.map((f) => share(f, LF))),
      hiddenFramesZeroForearm: hidden.filter((f) => share(f, LF) === 0).length / hidden.length,
      minTotalWeight: Math.min(...hidden.map((f) => compareFrame(f.features, f.features)?.totalWeight ?? 0)),
    }
    report('hidden arm weights', m)
    expect(m.visibleForearmShare).toBeGreaterThan(0.1)
    expect(m.hiddenForearmShare).toBeLessThan(0.03)
    // Every hidden frame is still judged on the rest of the body (not null).
    for (const f of hidden) expect(compareFrame(f.features, f.features)).not.toBeNull()
    expect(m.minTotalWeight).toBeGreaterThan(cfg.minFrameWeight)
  })

  it('whatever the hidden forearm does is not punished; the same change in view is', () => {
    const hiddenMoves = [{ start: 6.0, end: 7.0 }, { start: 7.0, end: 7.8 }]
    const visibleMoves = [{ start: 4.6, end: 5.6 }]
    const inHiding = score(foldLeftForearm(HIDDEN, 6.0, 7.8), HIDDEN, hiddenMoves)
    const inView = score(foldLeftForearm(HIDDEN, 4.6, 5.6), HIDDEN, visibleMoves)
    report('forearm folded while hidden', { scores: inHiding.map((s) => +s.score.toFixed(1)), scorable: inHiding.map((s) => +s.scorableFraction.toFixed(2)) })
    report('forearm folded in view', { scores: inView.map((s) => +s.score.toFixed(1)) })
    for (const s of inHiding) {
      expect(s.unscorable).toBe(false)
      expect(s.scorableFraction).toBe(1)
      expect(s.score).toBeGreaterThan(90)
    }
    // One forearm pointing the opposite way is 1.5 of ~11 weight: it costs ~20 points, not more.
    for (const s of inView) expect(s.score).toBeLessThan(90)
  })
})

describe('spin (real): facing away and the left/right swap', () => {
  const fr = feats(SPIN)
  const at = (a: number, b: number) => within(fr, a, b)

  it('facesCamera is false with the back turned and true facing the camera', () => {
    const back = [...at(4.1, 4.5), ...at(6.1, 6.7)]
    const front = [...at(5.0, 5.55), ...at(7.3, 7.85)]
    const noseVisBack = SPIN.frames.filter((f) => (f.t >= 4.1 && f.t < 4.5) || (f.t >= 6.1 && f.t < 6.7)).map((f) => f.worldLandmarks[0].visibility)
    report('spin facesCamera', {
      falseFraction: fr.filter((f) => !f.features.facesCamera).length / fr.length,
      backFrames: back.length,
      frontFrames: front.length,
      minNoseVisWithBackTurned: Math.min(...noseVisBack),
    })
    for (const f of back) expect(f.features.facesCamera, `t=${f.t}`).toBe(false)
    for (const f of front) expect(f.features.facesCamera, `t=${f.t}`).toBe(true)
    // Why nose depth is needed: MediaPipe keeps the nose "visible" with the back turned.
    expect(Math.min(...noseVisBack)).toBeGreaterThan(0.9)
  })

  it('a left/right label mix-up is forgiven only on frames where the dancer faces away', () => {
    const mixed = feats(swapLabels(SPIN))
    const res = fr.map((f, i) => ({ face: f.features.facesCamera, fs: compareFrame(f.features, mixed[i].features)! }))
    for (const r of res) expect(r.fs.swapped).toBe(!r.face)
    const away = res.filter((r) => !r.face)
    const facing = res.filter((r) => r.face)
    report('spin vs label-swapped spin', {
      awayFrames: away.length,
      awayMeanScore: away.reduce((a, r) => a + r.fs.score, 0) / away.length,
      facingFrames: facing.length,
      facingMeanScore: facing.reduce((a, r) => a + r.fs.score, 0) / facing.length,
      facingMeanErrorDeg: facing.reduce((a, r) => a + r.fs.errorDeg, 0) / facing.length,
    })
    for (const r of away) expect(r.fs.score).toBe(100)
  })
})

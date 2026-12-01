// Score one move: one lag for the whole move, a timing penalty for that lag, and a motion term.

import { compareFrame } from './compare'
import { SCORING_CONFIG, SEGMENTS, type Segment } from './config'
import { angleBetween, featuresAt, type FeatureFrame, type PoseFeatures } from './features'

export interface Move {
  /** Song seconds. */
  start: number
  end: number
  excluded?: boolean
}

export interface MoveScore {
  /** 0-100; 0 when unscorable. */
  score: number
  unscorable: boolean
  /** Lag of the player after latency correction (ms, + = player late) with the lowest error: the
   * lag the pose score uses. null when unscorable. */
  bestLagMs: number | null
  /** Lag the timing penalty uses: bestLagMs if it beats lag 0 by lagEvidenceDeg of mean angle
   * error, else 0. null when unscorable. */
  judgedLagMs: number | null
  /** Mean frame score at the best lag, before timing and motion. */
  poseScore: number
  timingFactor: number
  motionFactor: number
  /** Fraction of the move's coach frames scorable at the best lag. */
  scorableFraction: number
  playerEnergy: number
  coachEnergy: number
  /** Mean angle error (degrees) per segment over the scorable frames at the best lag, as compared
   * (after any left/right swap). null where the segment never had weight. Diagnostics only. */
  segmentErrorDeg: Record<Segment, number | null>
}

export type SegmentErrors = Record<Segment, number | null>

interface LagEval {
  lagMs: number
  /** Mean angle error + the lag prior: what the lag search minimizes. */
  cost: number
  meanError: number
  meanScore: number
  scorable: number
  samples: (PoseFeatures | null)[]
  segmentErrorDeg: SegmentErrors
}

/** Timing factor for the remaining lag: 1 within tolerance, linear down to the floor at the search limit. */
export function timingFactor(lagMs: number, cfg = SCORING_CONFIG): number {
  const a = Math.abs(lagMs)
  if (a <= cfg.timingToleranceMs) return 1
  const span = cfg.lagSearchMs - cfg.timingToleranceMs
  const f = 1 - ((a - cfg.timingToleranceMs) / span) * (1 - cfg.timingFloor)
  return Math.max(cfg.timingFloor, f)
}

/**
 * Motion energy: mean change in segment directions per second (rad/s), over segments visible
 * in both samples. Each sample is compared with the first one at least motionWindowS later
 * (so frame-to-frame jitter doesn't count as movement). Samples are at times `t` (sorted).
 */
export function motionEnergy(t: readonly number[], samples: readonly (PoseFeatures | null)[], cfg = SCORING_CONFIG): number {
  let sum = 0
  let n = 0
  let j = 0
  for (let k = 0; k < samples.length; k++) {
    j = Math.max(j, k + 1)
    while (j < samples.length && t[j] - t[k] < cfg.motionWindowS - 1e-9) j++
    if (j >= samples.length) break
    const a = samples[k]
    const b = samples[j]
    const dt = t[j] - t[k]
    if (!a || !b || dt <= 0) continue
    let s = 0
    let m = 0
    SEGMENTS.forEach((_, i) => {
      if (Math.min(a.vis[i], b.vis[i]) < cfg.minSegmentVisibility) return
      s += angleBetween(a.dirs[i], b.dirs[i])
      m++
    })
    if (m) {
      sum += s / m / dt
      n++
    }
  }
  return n ? sum / n : 0
}

function evalLag(player: readonly FeatureFrame[], coach: readonly FeatureFrame[], lagMs: number, cfg: typeof SCORING_CONFIG): LagEval {
  let err = 0
  let score = 0
  let scorable = 0
  const segSum = SEGMENTS.map(() => 0)
  const segN = SEGMENTS.map(() => 0)
  const samples = coach.map((c) => {
    const p = featuresAt(player, c.t + lagMs / 1000, cfg.maxPlayerGapS)
    if (!p) return null
    const fs = compareFrame(p, c.features, cfg)
    if (fs) {
      err += fs.errorDeg
      score += fs.score
      scorable++
      fs.segmentErrorDeg.forEach((e, i) => {
        if (e === null) return
        segSum[i] += e
        segN[i]++
      })
    }
    return p
  })
  const meanError = scorable ? err / scorable : Infinity
  return {
    lagMs,
    cost: meanError + (cfg.lagPriorDegPer100Ms * Math.abs(lagMs)) / 100,
    meanError,
    meanScore: scorable ? score / scorable : 0,
    scorable,
    samples,
    segmentErrorDeg: Object.fromEntries(SEGMENTS.map((s, i) => [s, segN[i] ? segSum[i] / segN[i] : null])) as SegmentErrors,
  }
}

const UNSCORABLE = (coachEnergy = 0): MoveScore => ({
  score: 0,
  unscorable: true,
  bestLagMs: null,
  judgedLagMs: null,
  poseScore: 0,
  timingFactor: 0,
  motionFactor: 0,
  scorableFraction: 0,
  playerEnergy: 0,
  coachEnergy,
  segmentErrorDeg: Object.fromEntries(SEGMENTS.map((s) => [s, null])) as SegmentErrors,
})

/**
 * Score a move.
 *
 * playerFrames: the player's feature frames on the song clock as captured (sorted by t).
 * latencyMs: the system delay (camera, processing, screen); player times are shifted by it.
 * One lag in -lagSearchMs..+lagSearchMs is searched for the whole move (lowest mean angle error
 * plus a small prior toward 0, refined between grid steps), so loose timing and held poses can't score frame by frame. The
 * lag left over is the player's own timing and is penalized by timingFactor, but only when the
 * error curve gives evidence for it: the found lag must beat lag 0 by lagEvidenceDeg of mean
 * angle error, else timing is judged at lag 0.
 */
export function scoreMove(
  playerFrames: readonly FeatureFrame[],
  coachFrames: readonly FeatureFrame[],
  move: Move,
  latencyMs: number,
  cfg = SCORING_CONFIG,
): MoveScore {
  const coach = coachFrames.filter((f) => f.t >= move.start - 1e-9 && f.t < move.end - 1e-9)
  if (coach.length === 0) return UNSCORABLE()
  const shift = latencyMs / 1000
  const player = playerFrames.map((f) => ({ t: f.t - shift, features: f.features }))
  const needed = Math.ceil(coach.length * cfg.minScorableFraction)
  const ok = (e: LagEval) => e.scorable >= needed && e.scorable > 0

  const steps = Math.round(cfg.lagSearchMs / cfg.lagStepMs)
  const grid: LagEval[] = []
  for (let k = -steps; k <= steps; k++) grid.push(evalLag(player, coach, (k * cfg.lagSearchMs) / steps, cfg))
  let bi = -1
  grid.forEach((e, i) => {
    if (!ok(e)) return
    const b = bi >= 0 ? grid[bi] : null
    if (!b || e.cost < b.cost - 1e-9 || (Math.abs(e.cost - b.cost) <= 1e-9 && Math.abs(e.lagMs) < Math.abs(b.lagMs)))
      bi = i
  })
  const coachT = coach.map((c) => c.t)
  const coachEnergy = motionEnergy(coachT, coach.map((c) => c.features), cfg)
  if (bi < 0) return UNSCORABLE(coachEnergy)

  // Refine between grid steps: vertex of the parabola through the best lag and its neighbours.
  let best = grid[bi]
  if (bi > 0 && bi < grid.length - 1 && ok(grid[bi - 1]) && ok(grid[bi + 1])) {
    const [e0, e1, e2] = [grid[bi - 1].cost, best.cost, grid[bi + 1].cost]
    const denom = e0 - 2 * e1 + e2
    if (denom > 1e-9) {
      const step = grid[bi + 1].lagMs - best.lagMs
      const off = Math.max(-0.5, Math.min(0.5, (0.5 * (e0 - e2)) / denom)) * step
      const refined = evalLag(player, coach, best.lagMs + off, cfg)
      if (ok(refined) && refined.cost <= best.cost) best = refined
    }
  }

  const playerEnergy = motionEnergy(coachT, best.samples, cfg)
  let motionFactor = 1
  if (coachEnergy > cfg.minCoachEnergy) {
    const p = Math.max(0, playerEnergy - cfg.motionNoiseFloor)
    const c = Math.max(0, coachEnergy - cfg.motionNoiseFloor)
    const ratio = c > 0 ? Math.min(1, p / c) : 1
    motionFactor = cfg.motionA + cfg.motionB * ratio
  }
  // Lag 0 is always on the grid (k = 0). If it can't be scored there is nothing to compare with.
  const zero = grid[steps]
  const judgedLag = !ok(zero) || zero.meanError - best.meanError >= cfg.lagEvidenceDeg ? best.lagMs : 0
  const timing = timingFactor(judgedLag, cfg)
  const score = Math.max(0, Math.min(100, best.meanScore * timing * motionFactor))
  return {
    score,
    unscorable: false,
    bestLagMs: Math.round(best.lagMs),
    judgedLagMs: Math.round(judgedLag),
    poseScore: best.meanScore,
    timingFactor: timing,
    motionFactor,
    scorableFraction: best.scorable / coach.length,
    playerEnergy,
    coachEnergy,
    segmentErrorDeg: best.segmentErrorDeg,
  }
}

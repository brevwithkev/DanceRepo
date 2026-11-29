// Compare one player frame with one coach frame.

import { SCORING_CONFIG, SEGMENTS } from './config'
import { angleBetween, swapLeftRight, type PoseFeatures } from './features'

export interface FrameScore {
  /** 0-100 */
  score: number
  /** Sum of segment weights (config weight x visibility) that went into the score. */
  totalWeight: number
  /** Weighted mean angle error, degrees (continuous; used to pick the lag). */
  errorDeg: number
  /** True if the left/right-swapped coach matched better (only possible when someone faces away). */
  swapped: boolean
  /** Angle error per segment in degrees (SEGMENTS order), null where the segment got no weight. */
  segmentErrorDeg: (number | null)[]
}

/** Piecewise-linear y(x) through sorted points, flat beyond the first and last point. */
export function piecewiseLinear(x: number, points: ReadonlyArray<readonly [number, number]>): number {
  if (x <= points[0][0]) return points[0][1]
  for (let i = 1; i < points.length; i++) {
    const [x0, y0] = points[i - 1]
    const [x1, y1] = points[i]
    if (x <= x1) return y0 + ((x - x0) / (x1 - x0)) * (y1 - y0)
  }
  return points[points.length - 1][1]
}

function compareDirect(player: PoseFeatures, coach: PoseFeatures, cfg: typeof SCORING_CONFIG) {
  let err = 0
  let total = 0
  const segmentErrorDeg = SEGMENTS.map((s, i): number | null => {
    const v = Math.min(player.vis[i], coach.vis[i])
    if (v < cfg.minSegmentVisibility) return null
    const w = cfg.segmentWeights[s] * v
    const a = angleBetween(player.dirs[i], coach.dirs[i])
    err += w * a
    total += w
    return a * (180 / Math.PI)
  })
  return { errorDeg: total > 0 ? (err / total) * (180 / Math.PI) : Infinity, totalWeight: total, segmentErrorDeg }
}

/**
 * Score a player frame against a coach frame, or null if too little is visible to judge
 * (total weight below cfg.minFrameWeight).
 *
 * Only when the coach OR the player is not facing the camera, the coach is also compared with
 * left and right swapped and the better result kept: MediaPipe mixes up left and right on
 * dancers facing away. Never when both face the camera, or the wrong arm would score as right.
 */
export function compareFrame(player: PoseFeatures, coach: PoseFeatures, cfg = SCORING_CONFIG): FrameScore | null {
  let best = { ...compareDirect(player, coach, cfg), swapped: false }
  if (!player.facesCamera || !coach.facesCamera) {
    const alt = compareDirect(player, swapLeftRight(coach), cfg)
    if (alt.totalWeight >= cfg.minFrameWeight && alt.errorDeg < best.errorDeg) best = { ...alt, swapped: true }
  }
  if (best.totalWeight < cfg.minFrameWeight) return null
  return { ...best, score: piecewiseLinear(best.errorDeg, cfg.angleScoreCurve) }
}

// Re-score a saved play with the current scoring code and config: the same moves, the same player
// frames, and each move sees exactly the player frames it saw live (up to its cutoffT). Pure
// TypeScript; frontend/scripts/rescore-play.mjs runs it on a data/plays file.

import { SCORING_CONFIG, type Rating } from './config'
import type { LossFactor } from './diagnostics'
import { coachFeatureFrames, type FeatureFrame } from './features'
import { RATINGS, applyMoveScore, summarizePlay, type MoveResult, type PlayResults } from './liveScorer'
import { scoreMove } from './scoreMove'

/** A player frame in a play save: the map frame format, song time t in seconds. Never mirrored. */
export interface SavedPlayerFrame {
  t: number
  world: number[][]
  vis: number[]
}

/** Player feature frames from saved frames (same conversion as the map's, without any mirroring). */
export function savedFeatureFrames(frames: readonly SavedPlayerFrame[], cfg = SCORING_CONFIG): FeatureFrame[] {
  return coachFeatureFrames(frames, cfg)
}

/**
 * Re-scores every move that was scored live; excluded and paused moves stay as they were. A move
 * is re-scored with the player frames up to its live cutoffT (none if it had none).
 */
export function rescorePlay(
  old: Pick<PlayResults, 'latencyMs' | 'moves'>,
  playerFrames: readonly FeatureFrame[],
  coach: readonly FeatureFrame[],
  cfg = SCORING_CONFIG,
): PlayResults {
  const moves = old.moves.map((m): MoveResult => {
    const copy = { ...m }
    if (m.status !== 'scored') return copy
    const cut = m.cutoffT
    const seen = cut === null ? [] : playerFrames.filter((f) => f.t <= cut + 1e-9)
    applyMoveScore(copy, scoreMove(seen, coach, m, old.latencyMs, cfg), cut, cfg)
    return copy
  })
  return summarizePlay(moves, old.latencyMs, cfg)
}

export interface RescoreComparison {
  total: { old: number; new: number }
  counts: Record<Rating, { old: number; new: number }>
  /** Mean points (of 100) lost per judged move to each factor. null: not in the old save. */
  pointsLost: Record<LossFactor, { old: number | null; new: number | null }>
  biggestLoss: Record<LossFactor | 'none', { old: number | null; new: number | null }>
  /** Moves whose rating went up / down / stayed. */
  ratingChanges: { up: number; down: number; same: number }
}

const RANK: Record<Rating, number> = { X: 0, OK: 1, GOOD: 2, SUPER: 3, PERFECT: 4 }

export function compareResults(old: PlayResults, fresh: PlayResults): RescoreComparison {
  const ob = old.breakdown as Partial<PlayResults['breakdown']> | undefined
  const nb = fresh.breakdown
  const ratingChanges = { up: 0, down: 0, same: 0 }
  fresh.moves.forEach((m, i) => {
    const o = old.moves[i]
    if (m.status !== 'scored' || o?.status !== 'scored' || !m.rating || !o.rating) return
    const d = RANK[m.rating] - RANK[o.rating]
    ratingChanges[d > 0 ? 'up' : d < 0 ? 'down' : 'same']++
  })
  const factors = ['pose', 'timing', 'motion'] as const
  return {
    total: { old: old.total, new: fresh.total },
    counts: Object.fromEntries(RATINGS.map((r) => [r, { old: old.counts[r] ?? 0, new: fresh.counts[r] }])) as RescoreComparison['counts'],
    pointsLost: Object.fromEntries(
      factors.map((k) => [k, { old: ob?.meanPointsLost?.[k] ?? null, new: nb.meanPointsLost[k] }]),
    ) as RescoreComparison['pointsLost'],
    biggestLoss: Object.fromEntries(
      [...factors, 'none' as const].map((k) => [k, { old: ob?.biggestLoss?.[k] ?? null, new: nb.biggestLoss[k] }]),
    ) as RescoreComparison['biggestLoss'],
    ratingChanges,
  }
}

/** The comparison as a small text table (what rescore-play.mjs prints). */
export function formatComparison(c: RescoreComparison): string {
  const n = (x: number | null, d = 0) => (x === null ? '-' : x.toFixed(d))
  const delta = (o: number | null, v: number | null, d = 0) => {
    if (o === null || v === null) return ''
    const s = (v - o).toFixed(d)
    return Number(s) === 0 ? (0).toFixed(d) : `${Number(s) > 0 ? '+' : ''}${s}`
  }
  const rows: string[][] = [
    ['', 'old', 'new', 'change'],
    ['total', n(c.total.old), n(c.total.new), delta(c.total.old, c.total.new)],
    ...RATINGS.map((r) => [r, n(c.counts[r].old), n(c.counts[r].new), delta(c.counts[r].old, c.counts[r].new)]),
    ...(['pose', 'timing', 'motion'] as const).map((k) => {
      const v = c.pointsLost[k]
      return [`pts lost/move: ${k}`, n(v.old, 1), n(v.new, 1), delta(v.old, v.new, 1)]
    }),
    ...(['pose', 'timing', 'motion', 'none'] as const).map((k) => {
      const v = c.biggestLoss[k]
      return [`lost most to: ${k}`, n(v.old), n(v.new), delta(v.old, v.new)]
    }),
  ]
  const w = rows[0].map((_, i) => Math.max(...rows.map((r) => r[i].length)))
  const line = (r: string[]) => r.map((x, i) => (i === 0 ? x.padEnd(w[i]) : x.padStart(w[i]))).join('  ')
  const { up, down, same } = c.ratingChanges
  return [...rows.map(line), '', `ratings: ${up} moves up, ${down} down, ${same} unchanged`].join('\n')
}

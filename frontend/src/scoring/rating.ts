// Move ratings and the song total.

import { SCORING_CONFIG, type Rating } from './config'

export type { Rating }

/** Rating for a move score (0-100). Cutoffs from config. */
export function rate(score: number, cfg = SCORING_CONFIG): Rating {
  const c = cfg.ratingCutoffs
  if (score >= c.PERFECT) return 'PERFECT'
  if (score >= c.SUPER) return 'SUPER'
  if (score >= c.GOOD) return 'GOOD'
  if (score >= c.OK) return 'OK'
  return 'X'
}

/**
 * Song total: excluded moves are skipped; every other move is worth maxTotalScore / count x its
 * rating's value. Rounded and clamped to [0, maxTotalScore].
 */
export function totalScore(moves: ReadonlyArray<{ rating: Rating; excluded?: boolean }>, cfg = SCORING_CONFIG): number {
  const scored = moves.filter((m) => !m.excluded)
  if (scored.length === 0) return 0
  const per = cfg.maxTotalScore / scored.length
  const sum = scored.reduce((acc, m) => acc + per * cfg.ratingValues[m.rating], 0)
  return Math.max(0, Math.min(cfg.maxTotalScore, Math.round(sum)))
}

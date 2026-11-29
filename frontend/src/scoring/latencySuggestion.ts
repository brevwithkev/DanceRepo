// After a song: should the player's latency setting change? Never applied automatically. The
// player's own early/late habits must stay judged, so this only ever suggests, and only when the
// well-danced moves are consistently off by more than the timing tolerance (e.g. after switching
// to Bluetooth speakers).

import { SCORING_CONFIG, type Rating } from './config'

const RANK: Record<Rating, number> = { X: 0, OK: 1, GOOD: 2, SUPER: 3, PERFECT: 4 }

export interface LagSample {
  rating: Rating | null
  bestLagMs: number | null
  unscorable?: boolean
  /** Excluded or paused moves: not used. */
  skipped?: boolean
}

export interface LatencySuggestion {
  /** Median best lag of the qualifying moves (ms, + = player late). */
  medianLagMs: number
  /** How many moves the median is over. */
  moves: number
  /** True when |median| is outside the timing tolerance: show the suggestion. */
  suggest: boolean
  /** currentLatencyMs + median, rounded: what "Use this as my latency" saves. */
  suggestedLatencyMs: number
}

export function median(xs: readonly number[]): number {
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

/** null when too few moves qualify (fewer than latencySuggestionMinMoves rated Good or better). */
export function latencySuggestion(
  moves: readonly LagSample[],
  currentLatencyMs: number,
  cfg = SCORING_CONFIG,
): LatencySuggestion | null {
  const minRank = RANK[cfg.latencySuggestionMinRating]
  const lags = moves
    .filter((m) => !m.skipped && !m.unscorable && m.rating !== null && RANK[m.rating] >= minRank && m.bestLagMs !== null)
    .map((m) => m.bestLagMs!)
  if (lags.length < cfg.latencySuggestionMinMoves) return null
  const medianLagMs = median(lags)
  return {
    medianLagMs,
    moves: lags.length,
    suggest: Math.abs(medianLagMs) > cfg.timingToleranceMs,
    suggestedLatencyMs: Math.round(currentLatencyMs + medianLagMs),
  }
}

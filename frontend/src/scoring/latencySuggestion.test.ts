import { describe, expect, it } from 'vitest'
import { SCORING_CONFIG, type Rating } from './config'
import { latencySuggestion, median, type LagSample } from './latencySuggestion'

const moves = (n: number, rating: Rating | null, bestLagMs: number | null, extra: Partial<LagSample> = {}): LagSample[] =>
  Array.from({ length: n }, () => ({ rating, bestLagMs, ...extra }))

describe('latencySuggestion', () => {
  it('needs at least 20 moves rated Good or better', () => {
    expect(SCORING_CONFIG.latencySuggestionMinMoves).toBe(20)
    expect(latencySuggestion(moves(19, 'PERFECT', 200), 100)).toBeNull()
    expect(latencySuggestion([...moves(19, 'PERFECT', 200), ...moves(30, 'OK', 200)], 100)).toBeNull()
    expect(latencySuggestion(moves(20, 'GOOD', 200), 100)).toMatchObject({ moves: 20, medianLagMs: 200 })
  })

  it('suggests current latency + the median lag when it is outside the timing tolerance', () => {
    const late = [...moves(10, 'PERFECT', 160), ...moves(6, 'SUPER', 180), ...moves(8, 'GOOD', 140)]
    expect(latencySuggestion(late, 120)).toEqual({ medianLagMs: 160, moves: 24, suggest: true, suggestedLatencyMs: 280 })
    const early = moves(25, 'SUPER', -150)
    expect(latencySuggestion(early, 120)).toMatchObject({ suggest: true, suggestedLatencyMs: -30 })
  })

  it('does not suggest anything inside the tolerance (the boundary included)', () => {
    expect(latencySuggestion(moves(25, 'PERFECT', 80), 200)).toMatchObject({ medianLagMs: 80, suggest: false })
    expect(latencySuggestion(moves(25, 'PERFECT', SCORING_CONFIG.timingToleranceMs), 200)!.suggest).toBe(false)
    expect(latencySuggestion(moves(25, 'PERFECT', -SCORING_CONFIG.timingToleranceMs), 200)!.suggest).toBe(false)
  })

  it('uses only Good-or-better moves: badly danced moves have meaningless lags', () => {
    const r = latencySuggestion([...moves(21, 'GOOD', 0), ...moves(40, 'X', 290), ...moves(40, 'OK', -290)], 150)
    expect(r).toMatchObject({ moves: 21, medianLagMs: 0, suggest: false })
  })

  it('ignores unscorable, skipped (excluded/paused) and lag-less moves', () => {
    const r = latencySuggestion(
      [
        ...moves(20, 'PERFECT', 150),
        ...moves(30, 'PERFECT', -200, { unscorable: true }),
        ...moves(30, 'PERFECT', -200, { skipped: true }),
        ...moves(30, 'PERFECT', null),
        ...moves(30, null, -200),
      ],
      0,
    )
    expect(r).toMatchObject({ moves: 20, medianLagMs: 150, suggestedLatencyMs: 150 })
  })

  it('median', () => {
    expect(median([3, 1, 2])).toBe(2)
    expect(median([4, 1, 3, 2])).toBe(2.5)
  })
})

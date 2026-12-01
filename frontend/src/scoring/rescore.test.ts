import { describe, expect, it } from 'vitest'
import { sampleMapFrames, samplePlay } from '../play/__fixtures__/samplePlay'
import { SCORING_CONFIG } from './config'
import { coachFeatureFrames } from './features'
import { compareResults, formatComparison, rescorePlay, savedFeatureFrames } from './rescore'

// What rescore-play.mjs does with a saved play, after a JSON round trip (as read from disk).
const save = JSON.parse(JSON.stringify(samplePlay())) as ReturnType<typeof samplePlay>
const coach = coachFeatureFrames(sampleMapFrames())
const player = savedFeatureFrames(save.playerFrames)

describe('rescorePlay', () => {
  it('with the same config, reproduces the live results from the saved (rounded) frames', () => {
    const fresh = rescorePlay(save.results, player, coach)
    expect(fresh.total).toBe(save.results.total)
    expect(fresh.counts).toEqual(save.results.counts)
    fresh.moves.forEach((m, i) => {
      const o = save.results.moves[i]
      expect(m.status).toBe(o.status)
      expect(m.rating).toBe(o.rating)
      expect(m.unscorable).toBe(o.unscorable)
      expect(m.cutoffT).toBe(o.cutoffT)
      if (o.score !== null) expect(m.score).toBeCloseTo(o.score, 0)
    })
  })

  it('uses the current config: excluded and paused moves stay, scored moves are re-rated', () => {
    const generous = { ...SCORING_CONFIG, ratingCutoffs: { OK: 0, GOOD: 0, SUPER: 0, PERFECT: 0 } }
    const fresh = rescorePlay(save.results, player, coach, generous)
    expect(fresh.moves.map((m) => m.status)).toEqual(save.results.moves.map((m) => m.status))
    expect(fresh.moves.filter((m) => m.status === 'scored').every((m) => m.rating === 'PERFECT')).toBe(true)
    expect(fresh.total).toBeGreaterThan(save.results.total)
  })

  it('each move sees only the player frames up to its live cutoffT', () => {
    const results = structuredClone(save.results)
    const m0 = results.moves[0]
    m0.cutoffT = m0.start - 0.5 // as if no frame of the move had arrived when it was scored
    const fresh = rescorePlay(results, player, coach)
    expect(fresh.moves[0].unscorable).toBe(true)
    expect(fresh.moves[3].unscorable).toBe(false)
  })

  it('compares old vs new total, counts and per-factor losses', () => {
    const generous = { ...SCORING_CONFIG, ratingCutoffs: { OK: 0, GOOD: 0, SUPER: 0, PERFECT: 0 } }
    const c = compareResults(save.results, rescorePlay(save.results, player, coach, generous))
    expect(c.total.old).toBe(save.results.total)
    expect(c.counts.PERFECT.new).toBe(save.results.scoredMoves)
    expect(c.pointsLost.pose.old).toBe(save.results.breakdown.meanPointsLost.pose)
    expect(c.ratingChanges.down).toBe(0)
    expect(c.ratingChanges.up + c.ratingChanges.same).toBe(save.results.scoredMoves)
    const text = formatComparison(c)
    expect(text).toMatch(/^\s+old\s+new\s+change$/m)
    expect(text).toMatch(new RegExp(`^total\\s+${save.results.total}\\s+${c.total.new}\\s+\\+`, 'm'))
    expect(text).toContain('pts lost/move: timing')
  })
})

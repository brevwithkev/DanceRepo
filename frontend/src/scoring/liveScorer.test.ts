import { describe, expect, it } from 'vitest'
import type { PoseRecording } from '../pose/recording'
import { dance, record } from './__fixtures__/synthetic'
import { SCORING_CONFIG } from './config'
import { playerFeatureFrames, type FeatureFrame } from './features'
import { LiveScorer, type MapMove, type MoveResult } from './liveScorer'
import { scoreMove } from './scoreMove'

const feats = (rec: PoseRecording): FeatureFrame[] => playerFeatureFrames(rec.frames)
const COACH = feats(record(dance, { durationS: 9, seed: 1 }))
const MOVES: MapMove[] = [1, 2, 3, 4, 5, 6, 7].map((s, i) => ({ id: i, start: s, end: s + 1, excluded: i === 5 }))

/**
 * Plays a song: each player frame reaches the scorer when it arrives, i.e. at song time t (the
 * player's own delay is inside t). The scorer is ticked on every frame, like the page's loop.
 */
function play(scorer: LiveScorer, player: FeatureFrame[], hooks: { at?: (t: number) => void } = {}) {
  const settled: MoveResult[] = []
  for (const f of player) {
    hooks.at?.(f.t)
    scorer.addPlayerFrame(f.t, f.features)
    settled.push(...scorer.tick(f.t))
  }
  return settled
}

describe('LiveScorer', () => {
  const latencyMs = 200
  // The player is 200 ms behind the coach: exactly the system latency.
  const player = feats(record(dance, { durationS: 9.5, startT: 0.2, seed: 2 }))

  it('scores each move once its player frames have arrived: end + latency + 150 ms + one frame', () => {
    const scorer = new LiveScorer(COACH, MOVES, latencyMs)
    const settled = play(scorer, player)
    const scored = settled.filter((m) => m.status === 'scored')
    expect(scored.map((m) => m.id)).toEqual([0, 1, 2, 3, 4, 6])
    for (const m of scored) {
      const due = m.end + 0.2 + 0.15 + scorer.playerFrameS
      expect(m.settledAtT!).toBeGreaterThanOrEqual(due)
      expect(m.settledAtT!).toBeLessThan(due + 2 / 30)
      // Every player frame matching the move's last coach frame (shifted by latency) was in.
      expect(m.cutoffT!).toBeGreaterThanOrEqual(m.end + 0.2)
      expect(m.cutoffT!).toBeLessThanOrEqual(m.settledAtT!)
      expect(m.score!).toBeGreaterThan(95)
      expect(Math.abs(m.bestLagMs!)).toBeLessThan(15)
      expect(m.unscorable).toBe(false)
    }
    expect(scorer.playerFrameS).toBeCloseTo(1 / 30, 3)
  })

  it('does not score a move before it is due', () => {
    const scorer = new LiveScorer(COACH, MOVES, latencyMs)
    const early = player.filter((f) => f.t < scorer.dueTime(MOVES[0]) - 0.01)
    expect(play(scorer, early)).toEqual([])
    expect(scorer.moves[0].status).toBe('pending')
  })

  it('rescoring a move with the player frames up to its cutoff reproduces the live score exactly', () => {
    const scorer = new LiveScorer(COACH, MOVES, latencyMs)
    play(scorer, player)
    for (const m of scorer.moves.filter((x) => x.status === 'scored')) {
      const again = scoreMove(
        scorer.playerFrames.filter((f) => f.t <= m.cutoffT!),
        COACH,
        m,
        latencyMs,
      )
      expect(again.score).toBe(m.score)
      expect(again.bestLagMs).toBe(m.bestLagMs)
    }
  })

  it('skips excluded moves and moves overlapping a pause, including a pause during the latency wait', () => {
    const scorer = new LiveScorer(COACH, MOVES, latencyMs)
    let paused35 = false
    let paused62 = false
    play(scorer, player, {
      at: (t) => {
        if (!paused35 && t >= 3.5) {
          scorer.markPause(3.5)
          paused35 = true
        }
        // Move 5 (5-6 s) has ended, but its last player frames are still in flight.
        if (!paused62 && t >= 6.2) {
          scorer.markPause(6.2)
          paused62 = true
        }
      },
    })
    const status = scorer.moves.map((m) => m.status)
    expect(status).toEqual(['scored', 'scored', 'paused', 'scored', 'paused', 'excluded', 'scored'])
    const r = scorer.results()
    expect(r).toMatchObject({ scoredMoves: 4, pausedMoves: 2, excludedMoves: 1 })
    expect(r.total).toBe(SCORING_CONFIG.maxTotalScore) // 4 PERFECT out of 4 counted moves
  })

  it('drops player frames that are not after the previous one', () => {
    const scorer = new LiveScorer(COACH, MOVES, latencyMs)
    expect(scorer.addPlayerFrame(1, player[0].features)).toBe(true)
    expect(scorer.addPlayerFrame(1, player[1].features)).toBe(false)
    expect(scorer.addPlayerFrame(0.99, player[1].features)).toBe(false)
    expect(scorer.playerFrames).toHaveLength(1)
  })

  it('flush() settles the rest with the frames it has (song over); missing frames are unscorable, rated X', () => {
    const scorer = new LiveScorer(COACH, MOVES, latencyMs)
    play(
      scorer,
      player.filter((f) => f.t < 4.6),
    )
    expect(scorer.done).toBe(false)
    const rest = scorer.flush(12)
    expect(scorer.done).toBe(true)
    expect(rest.map((m) => m.id)).toEqual([3, 4, 6])
    expect(rest.map((m) => [m.status, m.unscorable, m.rating])).toEqual([
      ['scored', false, rest[0].rating],
      ['scored', true, 'X'],
      ['scored', true, 'X'],
    ])
    expect(rest.every((m) => m.settledAtT === 12)).toBe(true)
  })

  it('running total and results: counts, 5 worst moves lowest first, total never above 13,333', () => {
    const moves: MapMove[] = Array.from({ length: 16 }, (_, i) => ({ id: i, start: 0.5 + i * 0.5, end: 1 + i * 0.5 }))
    const coach = feats(record(dance, { durationS: 10, seed: 1 }))
    // Frozen during 3-5.5 s, dancing otherwise.
    const mixed = feats(record((t) => dance(t < 3.2 || t > 5.7 ? t - 0.2 : 3), { durationS: 10.5, startT: 0, seed: 3 }))
    const scorer = new LiveScorer(coach, moves, latencyMs)
    const running: number[] = []
    for (const f of mixed) {
      scorer.addPlayerFrame(f.t, f.features)
      if (scorer.tick(f.t).length) running.push(scorer.runningTotal())
    }
    scorer.flush(11)
    const r = scorer.results()
    for (let i = 1; i < running.length; i++) expect(running[i]).toBeGreaterThanOrEqual(running[i - 1])
    expect(scorer.runningTotal()).toBe(r.total)
    expect(r.total).toBeLessThanOrEqual(SCORING_CONFIG.maxTotalScore)
    expect(Object.values(r.counts).reduce((a, b) => a + b, 0)).toBe(r.scoredMoves)
    expect(r.scoredMoves).toBe(16)
    expect(r.worst).toHaveLength(5)
    const scores = r.worst.map((m) => m.score!)
    expect([...scores].sort((a, b) => a - b)).toEqual(scores)
    expect(Math.max(...scores)).toBeLessThanOrEqual(Math.min(...r.moves.filter((m) => !r.worst.includes(m)).map((m) => m.score!)))
    // The worst moves are the frozen ones.
    for (const m of r.worst) expect(m.start).toBeGreaterThanOrEqual(3 - 0.5)
    expect(r.counts.X).toBeGreaterThan(0)
  })

  it('results include the latency suggestion: off by +200 ms on a long song -> suggested', () => {
    const moves: MapMove[] = Array.from({ length: 26 }, (_, i) => ({ id: i, start: 1 + i, end: 2 + i }))
    const coach = feats(record(dance, { durationS: 28.5, seed: 1 }))
    const late = feats(record(dance, { durationS: 29, startT: 0.2, seed: 5 }))
    const off = new LiveScorer(coach, moves, 0)
    play(off, late)
    off.flush(30)
    const s = off.results().latencySuggestion!
    expect(s.suggest).toBe(true)
    expect(s.moves).toBeGreaterThanOrEqual(20)
    expect(Math.abs(s.medianLagMs - 200)).toBeLessThan(15)
    expect(Math.abs(s.suggestedLatencyMs - 200)).toBeLessThan(15)

    const ok = new LiveScorer(coach, moves, 200)
    play(ok, late)
    ok.flush(30)
    expect(ok.results().latencySuggestion).toMatchObject({ suggest: false })
  })
})

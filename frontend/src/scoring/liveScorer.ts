// Live scoring during play: collects the player's frames on the song clock and scores each move
// once all its player frames can have arrived. Pure TypeScript: the play page feeds it, and an
// offline rescore can replay the same frames (each move's cutoffT says which frames it saw).

import { SCORING_CONFIG, type Rating } from './config'
import { breakdown, type Breakdown } from './diagnostics'
import type { FeatureFrame, PoseFeatures } from './features'
import { latencySuggestion, type LatencySuggestion } from './latencySuggestion'
import { rate, totalScore } from './rating'
import { scoreMove, type MoveScore, type SegmentErrors } from './scoreMove'

export interface MapMove {
  id: number
  start: number
  end: number
  excluded?: boolean
}

/** pending: not due yet. excluded: marked in the map. paused: overlapped a pause, not scored. */
export type MoveStatus = 'pending' | 'scored' | 'excluded' | 'paused'

export interface MoveResult {
  id: number
  start: number
  end: number
  status: MoveStatus
  /** Raw move score 0-100 (null unless scored). */
  score: number | null
  rating: Rating | null
  /** Lag with the lowest error (the pose score's lag). */
  bestLagMs: number | null
  /** Lag the timing penalty used: bestLagMs, or 0 when it didn't beat lag 0 by lagEvidenceDeg. */
  judgedLagMs: number | null
  unscorable: boolean
  /** Latest player-frame song time the scorer included (null: no player frames yet). */
  cutoffT: number | null
  /** Song time at which the move was settled. */
  settledAtT: number | null
  poseScore: number | null
  timingFactor: number | null
  motionFactor: number | null
  /** Motion energy (rad/s) of the player and coach over the move. */
  playerEnergy: number | null
  coachEnergy: number | null
  /** Mean angle error (degrees) per segment at the best lag; null if not scored / never visible. */
  segmentErrorDeg: SegmentErrors | null
}

export interface PlayResults {
  latencyMs: number
  total: number
  counts: Record<Rating, number>
  /** The 5 lowest-scoring scored moves, lowest first. */
  worst: MoveResult[]
  moves: MoveResult[]
  scoredMoves: number
  pausedMoves: number
  excludedMoves: number
  latencySuggestion: LatencySuggestion | null
  breakdown: Breakdown
}

export const RATINGS: readonly Rating[] = ['PERFECT', 'SUPER', 'GOOD', 'OK', 'X']

export class LiveScorer {
  readonly latencyMs: number
  readonly moves: MoveResult[]
  /** The player's frames on the song clock, strictly increasing t. */
  readonly playerFrames: FeatureFrame[] = []
  private readonly coach: readonly FeatureFrame[]
  private readonly cfg: typeof SCORING_CONFIG
  private readonly pauses: number[] = []
  private frameS: number
  private next = 0

  constructor(coach: readonly FeatureFrame[], moves: readonly MapMove[], latencyMs: number, cfg = SCORING_CONFIG) {
    this.coach = coach
    this.latencyMs = latencyMs
    this.cfg = cfg
    this.frameS = cfg.defaultPlayerFrameS
    this.moves = [...moves]
      .sort((a, b) => a.start - b.start)
      .map((m) => ({
        id: m.id,
        start: m.start,
        end: m.end,
        status: m.excluded ? 'excluded' : 'pending',
        score: null,
        rating: null,
        bestLagMs: null,
        judgedLagMs: null,
        unscorable: false,
        cutoffT: null,
        settledAtT: null,
        poseScore: null,
        timingFactor: null,
        motionFactor: null,
        playerEnergy: null,
        coachEnergy: null,
        segmentErrorDeg: null,
      }))
  }

  /** Song time after which a move can be scored. */
  dueTime(m: Pick<MapMove, 'end'>): number {
    return m.end + (this.latencyMs + this.cfg.liveScoreExtraDelayMs) / 1000 + this.frameS
  }

  /** Average player frame interval (s), used as the "one frame" of the wait. */
  get playerFrameS(): number {
    return this.frameS
  }

  /** Adds a player frame at song time t. Frames not after the previous one are dropped (false). */
  addPlayerFrame(t: number, features: PoseFeatures): boolean {
    const last = this.playerFrames.at(-1)
    if (last && t <= last.t) return false
    if (last) {
      const dt = t - last.t
      if (dt < this.cfg.maxPlayerGapS) this.frameS += 0.1 * (dt - this.frameS)
    }
    this.playerFrames.push({ t, features })
    return true
  }

  /** Play stopped at song time t (pause or stall). Moves whose window [start, due] contains t aren't scored. */
  markPause(t: number): void {
    this.pauses.push(t)
  }

  /** Settles every move due by song time `now`, in order. Returns the moves settled in this call. */
  tick(now: number): MoveResult[] {
    const settled: MoveResult[] = []
    while (this.next < this.moves.length) {
      const m = this.moves[this.next]
      if (m.status === 'pending') {
        if (now < this.dueTime(m)) break
        this.settle(m, now)
        settled.push(m)
      }
      this.next++
    }
    return settled
  }

  /** Settles all remaining moves (the song is over and the wait has passed). */
  flush(now: number): MoveResult[] {
    return this.tick(Infinity).map((m) => {
      m.settledAtT = now
      return m
    })
  }

  get done(): boolean {
    return this.next >= this.moves.length
  }

  /** Song time by which every move is due (the last move's due time). */
  get lastDueTime(): number {
    const pending = this.moves.filter((m) => m.status !== 'excluded')
    return pending.length ? Math.max(...pending.map((m) => this.dueTime(m))) : 0
  }

  private settle(m: MoveResult, now: number): void {
    m.settledAtT = now
    const due = this.dueTime(m)
    if (this.pauses.some((p) => p >= m.start && p <= due)) {
      m.status = 'paused'
      return
    }
    const s = scoreMove(this.playerFrames, this.coach, m, this.latencyMs, this.cfg)
    applyMoveScore(m, s, this.playerFrames.at(-1)?.t ?? null, this.cfg)
  }

  /** Score so far: every move that can still count is worth the same share of 13,333. */
  runningTotal(): number {
    const counting = this.moves.filter((m) => m.status === 'pending' || m.status === 'scored').length
    if (counting === 0) return 0
    const per = this.cfg.maxTotalScore / counting
    const sum = this.moves.reduce((a, m) => a + (m.status === 'scored' ? per * this.cfg.ratingValues[m.rating!] : 0), 0)
    return Math.max(0, Math.min(this.cfg.maxTotalScore, Math.round(sum)))
  }

  results(): PlayResults {
    return summarizePlay(this.moves, this.latencyMs, this.cfg)
  }
}

/** Writes a move's score into its result (status scored). cutoffT: the latest player frame it saw. */
export function applyMoveScore(m: MoveResult, s: MoveScore, cutoffT: number | null, cfg = SCORING_CONFIG): void {
  m.status = 'scored'
  m.score = s.score
  m.rating = rate(s.score, cfg)
  m.bestLagMs = s.bestLagMs
  m.judgedLagMs = s.judgedLagMs
  m.unscorable = s.unscorable
  m.cutoffT = cutoffT
  m.poseScore = s.poseScore
  m.timingFactor = s.timingFactor
  m.motionFactor = s.motionFactor
  m.playerEnergy = s.playerEnergy
  m.coachEnergy = s.coachEnergy
  m.segmentErrorDeg = s.segmentErrorDeg
}

/** Total, counts, worst moves, latency suggestion and breakdown of a play's settled moves. */
export function summarizePlay(moves: MoveResult[], latencyMs: number, cfg = SCORING_CONFIG): PlayResults {
  const scored = moves.filter((m) => m.status === 'scored')
  const counts = Object.fromEntries(RATINGS.map((r) => [r, scored.filter((m) => m.rating === r).length])) as Record<Rating, number>
  const worst = [...scored].sort((a, b) => a.score! - b.score! || a.start - b.start).slice(0, 5)
  return {
    latencyMs,
    total: totalScore(
      moves.map((m) => ({ rating: m.rating ?? 'X', excluded: m.status === 'excluded' || m.status === 'paused' })),
      cfg,
    ),
    counts,
    worst,
    moves,
    scoredMoves: scored.length,
    pausedMoves: moves.filter((m) => m.status === 'paused').length,
    excludedMoves: moves.filter((m) => m.status === 'excluded').length,
    latencySuggestion: latencySuggestion(
      moves.map((m) => ({ rating: m.rating, bestLagMs: m.bestLagMs, unscorable: m.unscorable, skipped: m.status !== 'scored' })),
      latencyMs,
      cfg,
    ),
    breakdown: breakdown(moves),
  }
}

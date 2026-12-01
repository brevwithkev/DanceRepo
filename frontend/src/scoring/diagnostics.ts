// Diagnostics for a played song: why moves lost points (pose / timing / motion, per segment) and
// whether the player's camera is tilted compared with the coach. Read-only: nothing here changes
// a score. Pure TypeScript.

import { SEGMENTS, type Segment } from './config'
import type { Landmark } from './features'

// ---------------------------------------------------------------------------------------------
// Results breakdown

export const SEGMENT_GROUPS = {
  arms: ['leftUpperArm', 'leftForearm', 'rightUpperArm', 'rightForearm'],
  legs: ['leftThigh', 'leftShin', 'rightThigh', 'rightShin'],
  torso: ['torso'],
} as const satisfies Record<string, readonly Segment[]>
export type SegmentGroup = keyof typeof SEGMENT_GROUPS

/** The per-move numbers the breakdown needs (a scored MoveResult has them all). */
export interface MoveDiagnostics {
  status: string
  score: number | null
  unscorable: boolean
  poseScore: number | null
  timingFactor: number | null
  motionFactor: number | null
  bestLagMs: number | null
  /** Lag the timing penalty used (absent in saves made before it existed). */
  judgedLagMs?: number | null
  segmentErrorDeg: Record<Segment, number | null> | null
}

export type LossFactor = 'pose' | 'timing' | 'motion'

export interface Breakdown {
  /** Scored, scorable moves the averages are over. */
  moves: number
  unscorableMoves: number
  /** Mean angle error (degrees) per segment and per group: mean over moves of each move's mean. */
  segmentErrorDeg: Record<Segment, number | null>
  groupErrorDeg: Record<SegmentGroup, number | null>
  meanPoseScore: number | null
  meanTimingFactor: number | null
  meanLagMs: number | null
  meanAbsLagMs: number | null
  /** Mean |lag| the timing penalty used (0 where the found lag had too little evidence). */
  meanAbsJudgedLagMs: number | null
  /** Moves whose timing was judged at their found, non-zero lag. */
  lagJudgedMoves: number
  meanMotionFactor: number | null
  /** How many moves lost the most to each factor ("none": nothing lost). */
  biggestLoss: Record<LossFactor | 'none', number>
  /** Mean points (of 100) lost per move to each factor. */
  meanPointsLost: Record<LossFactor, number | null>
}

const mean = (xs: readonly number[]): number | null => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null)

/**
 * Splits a move's lost points (100 - score) between its three factors. score = 100 x pose x
 * timing x motion (as fractions), so each factor gets a share proportional to -ln(factor):
 * order-independent, and a factor of 1 gets nothing.
 */
export function pointsLost(m: { poseScore: number; timingFactor: number; motionFactor: number; score: number }): Record<LossFactor, number> {
  const f = { pose: m.poseScore / 100, timing: m.timingFactor, motion: m.motionFactor }
  const logs = Object.fromEntries(Object.entries(f).map(([k, v]) => [k, Math.max(0, -Math.log(Math.max(1e-3, Math.min(1, v))))])) as Record<LossFactor, number>
  const sum = logs.pose + logs.timing + logs.motion
  const lost = Math.max(0, 100 - m.score)
  if (sum <= 1e-12) return { pose: 0, timing: 0, motion: 0 }
  return { pose: (lost * logs.pose) / sum, timing: (lost * logs.timing) / sum, motion: (lost * logs.motion) / sum }
}

export function breakdown(moves: readonly MoveDiagnostics[]): Breakdown {
  const scored = moves.filter((m) => m.status === 'scored')
  const ok = scored.filter((m) => !m.unscorable && m.poseScore !== null && m.timingFactor !== null && m.motionFactor !== null)
  const segmentErrorDeg = Object.fromEntries(
    SEGMENTS.map((s) => [s, mean(ok.map((m) => m.segmentErrorDeg?.[s]).filter((e): e is number => e != null))]),
  ) as Record<Segment, number | null>
  const groupErrorDeg = Object.fromEntries(
    Object.entries(SEGMENT_GROUPS).map(([g, segs]) => [
      g,
      mean(ok.flatMap((m) => segs.map((s) => m.segmentErrorDeg?.[s]).filter((e): e is number => e != null))),
    ]),
  ) as Record<SegmentGroup, number | null>

  const biggestLoss: Record<LossFactor | 'none', number> = { pose: 0, timing: 0, motion: 0, none: 0 }
  const lost = ok.map((m) => pointsLost({ poseScore: m.poseScore!, timingFactor: m.timingFactor!, motionFactor: m.motionFactor!, score: m.score! }))
  for (const l of lost) {
    const top = (['pose', 'timing', 'motion'] as const).reduce((a, b) => (l[b] > l[a] ? b : a))
    biggestLoss[l[top] > 1e-9 ? top : 'none']++
  }
  const lags = ok.map((m) => m.bestLagMs).filter((x): x is number => x !== null)
  const judged = ok.map((m) => m.judgedLagMs).filter((x): x is number => x != null)
  return {
    moves: ok.length,
    unscorableMoves: scored.filter((m) => m.unscorable).length,
    segmentErrorDeg,
    groupErrorDeg,
    meanPoseScore: mean(ok.map((m) => m.poseScore!)),
    meanTimingFactor: mean(ok.map((m) => m.timingFactor!)),
    meanLagMs: mean(lags),
    meanAbsLagMs: mean(lags.map(Math.abs)),
    meanAbsJudgedLagMs: mean(judged.map(Math.abs)),
    lagJudgedMoves: judged.filter((x) => x !== 0).length,
    meanMotionFactor: mean(ok.map((m) => m.motionFactor!)),
    biggestLoss,
    meanPointsLost: {
      pose: mean(lost.map((l) => l.pose)),
      timing: mean(lost.map((l) => l.timing)),
      motion: mean(lost.map((l) => l.motion)),
    },
  }
}

// ---------------------------------------------------------------------------------------------
// Camera tilt / posture: how far the torso and legs lean from vertical, in raw world coordinates
// (no z scaling). A tilted camera leans EVERY segment by the same amount; MediaPipe depth errors
// bend some segments (e.g. knees) and not others. So this reports each segment separately.

/** Segments whose lean is measured, from their lower to their upper joint (the "up" direction). */
export const POSTURE_SEGMENTS = ['torso', 'leftThigh', 'rightThigh', 'leftShin', 'rightShin'] as const
export type PostureSegment = (typeof POSTURE_SEGMENTS)[number]

/** Joints must be at least this visible for a segment's lean to count. */
const POSTURE_MIN_VIS = 0.5
/** Coach "standing": both knees bent less than this (degrees). */
const STANDING_MAX_KNEE_DEG = 20
/** The countdown measurement uses only its last this-many seconds (time to walk into place). */
export const COUNTDOWN_MEASURE_S = 1.5
/** A torso lean offset larger than this (degrees) is reported as systematic. */
export const TILT_OFFSET_WARN_DEG = 5
/** Within this many degrees, the thighs lean like the torso (whole-body tilt). */
const SAME_LEAN_DEG = 4

export interface Tilt {
  /** Forward/back lean, degrees: + = upper end toward the camera (-z). */
  pitchDeg: number
  /** Sideways lean, degrees: + = upper end toward +x (the dancer's left when facing the camera). */
  rollDeg: number
}

type V3 = [number, number, number]
const vis = (p: Landmark) => p.visibility ?? 1
const midpoint = (a: Landmark, b: Landmark): Landmark => ({
  x: (a.x + b.x) / 2,
  y: (a.y + b.y) / 2,
  z: (a.z + b.z) / 2,
  visibility: Math.min(vis(a), vis(b)),
})
const sub = (a: Landmark, b: Landmark): V3 => [a.x - b.x, a.y - b.y, a.z - b.z]
const deg = (r: number) => (r * 180) / Math.PI

function ends(lms: readonly Landmark[], s: PostureSegment): [lower: Landmark, upper: Landmark] {
  switch (s) {
    case 'torso':
      return [midpoint(lms[23], lms[24]), midpoint(lms[11], lms[12])]
    case 'leftThigh':
      return [lms[25], lms[23]]
    case 'rightThigh':
      return [lms[26], lms[24]]
    case 'leftShin':
      return [lms[27], lms[25]]
    case 'rightShin':
      return [lms[28], lms[26]]
  }
}

/** Lean of the vector `up` from vertical (world y is down). */
export function tiltOf(up: V3): Tilt | null {
  if (Math.hypot(...up) < 1e-9) return null
  return { pitchDeg: deg(Math.atan2(-up[2], -up[1])), rollDeg: deg(Math.atan2(up[0], -up[1])) }
}

/** Torso (hip-mid -> shoulder-mid) lean from vertical. */
export function torsoTilt(lms: readonly Landmark[]): Tilt | null {
  const [lo, hi] = ends(lms, 'torso')
  return tiltOf(sub(hi, lo))
}

/** Lean of every visible posture segment of one frame. */
export function segmentTilts(lms: readonly Landmark[]): Partial<Record<PostureSegment, Tilt>> {
  const out: Partial<Record<PostureSegment, Tilt>> = {}
  for (const s of POSTURE_SEGMENTS) {
    const [lo, hi] = ends(lms, s)
    if (vis(lo) < POSTURE_MIN_VIS || vis(hi) < POSTURE_MIN_VIS) continue
    const t = tiltOf(sub(hi, lo))
    if (t) out[s] = t
  }
  return out
}

function angleDeg(a: V3, b: V3): number {
  const c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (Math.hypot(...a) * Math.hypot(...b))
  return deg(Math.acos(Math.max(-1, Math.min(1, c))))
}

/** Knee bend (degrees between thigh and shin) of both legs, null where a leg isn't visible. */
export function kneeBends(lms: readonly Landmark[]): [left: number | null, right: number | null] {
  const bend = (hip: number, knee: number, ankle: number) =>
    [hip, knee, ankle].some((i) => vis(lms[i]) < POSTURE_MIN_VIS) ? null : angleDeg(sub(lms[knee], lms[hip]), sub(lms[ankle], lms[knee]))
  return [bend(23, 25, 27), bend(24, 26, 28)]
}

/** Both knees visible and nearly straight. */
export function isStanding(lms: readonly Landmark[]): boolean {
  const [l, r] = kneeBends(lms)
  return l !== null && r !== null && l < STANDING_MAX_KNEE_DEG && r < STANDING_MAX_KNEE_DEG
}

export interface TiltStat extends Tilt {
  /** Frames the medians are over. */
  frames: number
  /** Interquartile range of pitch and roll (degrees): how steady the measurement is. */
  pitchIqrDeg: number
  rollIqrDeg: number
}

const quantile = (sorted: readonly number[], q: number) => {
  const i = (sorted.length - 1) * q
  const lo = Math.floor(i)
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (i - lo)
}

/** Median tilt (null when empty). */
export function tiltStat(tilts: readonly Tilt[]): TiltStat | null {
  if (!tilts.length) return null
  const p = tilts.map((t) => t.pitchDeg).sort((a, b) => a - b)
  const r = tilts.map((t) => t.rollDeg).sort((a, b) => a - b)
  return {
    pitchDeg: quantile(p, 0.5),
    rollDeg: quantile(r, 0.5),
    frames: tilts.length,
    pitchIqrDeg: quantile(p, 0.75) - quantile(p, 0.25),
    rollIqrDeg: quantile(r, 0.75) - quantile(r, 0.25),
  }
}

export type Posture = Record<PostureSegment, TiltStat | null>

/** Median lean per segment over frames (each frame: its segmentTilts). */
export function postureStat(frames: readonly Partial<Record<PostureSegment, Tilt>>[]): Posture {
  return Object.fromEntries(
    POSTURE_SEGMENTS.map((s) => [s, tiltStat(frames.map((f) => f[s]).filter((t): t is Tilt => t !== undefined))]),
  ) as Posture
}

/** Map frames ({world: 33 x [x,y,z], vis}) -> landmark arrays. */
export function mapFrameLandmarks(frames: ReadonlyArray<{ world: ReadonlyArray<readonly number[]>; vis: readonly number[] }>): Landmark[][] {
  return frames.map((f) => f.world.map((p, i) => ({ x: p[0], y: p[1], z: p[2], visibility: f.vis[i] })))
}

/** The coach's posture: standing frames (knees straight) and all frames (the whole choreography). */
export function coachPosture(frames: readonly (readonly Landmark[])[]): { standing: Posture; song: Posture } {
  return {
    standing: postureStat(frames.filter(isStanding).map(segmentTilts)),
    song: postureStat(frames.map(segmentTilts)),
  }
}

export type PostureOffset = Record<PostureSegment, Tilt | null>

/** a - b per segment (null where either is missing). */
export function postureOffset(a: Posture, b: Posture): PostureOffset {
  return Object.fromEntries(
    POSTURE_SEGMENTS.map((s) => {
      const x = a[s]
      const y = b[s]
      return [s, x && y ? { pitchDeg: x.pitchDeg - y.pitchDeg, rollDeg: x.rollDeg - y.rollDeg } : null]
    }),
  ) as PostureOffset
}

export interface TiltReport {
  /** The player standing at the end of the 3-2-1 countdown. */
  countdown: Posture
  /** The coach's standing frames (knees straight). */
  coachStanding: Posture
  /** The player over the whole song vs the coach over the whole map: the same choreography. */
  song: Posture
  coachSong: Posture
  countdownOffset: PostureOffset
  songOffset: PostureOffset
  /** Which offset the verdict below uses: the countdown when measured, else the song. */
  verdictFrom: 'countdown' | 'song' | null
  /** Torso lean offset above TILT_OFFSET_WARN_DEG. */
  systematic: boolean
  /** The thighs are offset like the torso (within SAME_LEAN_DEG): the whole body leans, as with a
   * tilted camera. false: only some segments lean (MediaPipe bending the body). null: unknown. */
  looksLikeCameraTilt: boolean | null
}

export function tiltReport(countdown: Posture, song: Posture, coach: { standing: Posture; song: Posture }): TiltReport {
  const countdownOffset = postureOffset(countdown, coach.standing)
  const songOffset = postureOffset(song, coach.song)
  const verdictFrom = countdownOffset.torso ? 'countdown' : songOffset.torso ? 'song' : null
  const off = verdictFrom === 'countdown' ? countdownOffset : songOffset
  const torso = off.torso
  const systematic = !!torso && (Math.abs(torso.pitchDeg) > TILT_OFFSET_WARN_DEG || Math.abs(torso.rollDeg) > TILT_OFFSET_WARN_DEG)
  const thighs = [off.leftThigh, off.rightThigh].filter((t): t is Tilt => t !== null)
  const looksLikeCameraTilt =
    torso && thighs.length
      ? thighs.every((t) => Math.abs(t.pitchDeg - torso.pitchDeg) <= SAME_LEAN_DEG && Math.abs(t.rollDeg - torso.rollDeg) <= SAME_LEAN_DEG)
      : null
  return { countdown, coachStanding: coach.standing, song, coachSong: coach.song, countdownOffset, songOffset, verdictFrom, systematic, looksLikeCameraTilt }
}

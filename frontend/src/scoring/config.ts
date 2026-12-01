// Every tunable number of the scoring lives here (CLAUDE.md: scoring is pure TypeScript in
// src/scoring; offline tools import the same code and the same numbers).

export const SEGMENTS = [
  'leftUpperArm',
  'leftForearm',
  'rightUpperArm',
  'rightForearm',
  'leftThigh',
  'leftShin',
  'rightThigh',
  'rightShin',
  'torso',
] as const
export type Segment = (typeof SEGMENTS)[number]

export type Rating = 'X' | 'OK' | 'GOOD' | 'SUPER' | 'PERFECT'

export const SCORING_CONFIG = {
  /** z (depth) is multiplied by this before normalizing a segment: single-camera depth is the noisiest axis. */
  zScale: 0.5,

  /** Relative weight of each segment in a frame's score: arms matter most in Just Dance. */
  segmentWeights: {
    leftUpperArm: 1.5,
    leftForearm: 1.5,
    rightUpperArm: 1.5,
    rightForearm: 1.5,
    leftThigh: 1,
    leftShin: 1,
    rightThigh: 1,
    rightShin: 1,
    torso: 1,
  } satisfies Record<Segment, number>,
  /** A segment's weight is also multiplied by its visibility (the lowest of its endpoints in player
   * and coach); below this visibility it gets weight 0. */
  minSegmentVisibility: 0.3,
  /** A frame whose total weight is below this is unscorable (null), not 0. All segments fully
   * visible = 11; this is about both arms at visibility 0.65. */
  minFrameWeight: 4,

  /** Weighted mean angle error (degrees) -> frame score 0-100, piecewise linear, flat outside. */
  angleScoreCurve: [
    [15, 100],
    [60, 0],
  ] as ReadonlyArray<readonly [number, number]>,

  /** facesCamera: false when shoulder width in x / torso length is below this (side-on)... */
  minShoulderWidthRatio: 0.35,
  /** ...or the nose is less than this far (x torso length) in front of the shoulder midpoint
   * (toward the camera, -z). Real recordings: about 0.35-0.45 in front facing the camera, 0.3-0.45
   * behind with the back turned. MediaPipe keeps nose visibility near 1 even then. */
  minNoseForwardRatio: 0.1,
  /** ...or nose visibility is below this (facing away). */
  minNoseVisibility: 0.5,

  /** Lag search for a whole move: -lagSearchMs..+lagSearchMs in lagStepMs steps (refined between steps). */
  lagSearchMs: 300,
  lagStepMs: 1000 / 30,
  /** The lag is chosen by mean angle error + this many degrees per 100 ms of |lag|, so a move
   * with no clear best lag (held poses, slow moves) is judged at ~0 instead of at a random lag. */
  lagPriorDegPer100Ms: 0.5,
  /** The timing penalty uses the found lag only if its mean angle error beats lag 0 by at least
   * this many degrees; otherwise timing is judged at lag 0 (a flat error curve is no evidence of
   * bad timing; good-feeling had 41/283 moves at |lag| >= 270 ms, as many early as late). The pose
   * score always uses the found lag. */
  lagEvidenceDeg: 3,
  /** Player samples further than this from both neighbours (a gap in the recording) are missing. */
  maxPlayerGapS: 0.25,

  /** Timing: full score while |best lag| <= timingToleranceMs, then linear down to timingFloor
   * at |lag| = lagSearchMs. latencyMs is the system delay; any lag left is the player's timing. */
  timingToleranceMs: 100,
  timingFloor: 0.3,

  /** Motion energy compares directions this far apart in time, so landmark jitter between
   * consecutive frames doesn't count as movement. */
  motionWindowS: 0.2,
  /** Motion term, applied only when the coach moves (energy in rad/s above this). */
  minCoachEnergy: 0.5,
  /** MediaPipe jitter on a still real pose measures 0.07-0.22 rad/s (lite model). This is
   * subtracted from both energies before their ratio, so holding still counts as ~0 motion. */
  motionNoiseFloor: 0.3,
  /** final = pose x timing x (motionA + motionB x min(1, p / c)), with p and c the player and
   * coach energies minus motionNoiseFloor (at least 0). Only moving LESS than the coach costs
   * points; moving more is not penalized. motionA < 0.4: standing still through a moving section
   * can't reach OK. */
  motionA: 0.35,
  motionB: 0.65,

  /** A move with fewer scorable frames than this fraction (at the best lag) is unscorable. */
  minScorableFraction: 0.5,

  /** Lowest score for each rating. */
  ratingCutoffs: { OK: 40, GOOD: 55, SUPER: 70, PERFECT: 85 },
  /** Share of a move's points each rating earns. */
  ratingValues: { X: 0, OK: 0.3, GOOD: 0.6, SUPER: 0.8, PERFECT: 1.0 } satisfies Record<Rating, number>,
  maxTotalScore: 13333,

  /** Live play: a move is scored once song time passes its end + latencyMs + this + one player
   * frame, so the player frames that match its last coach frames have arrived. */
  liveScoreExtraDelayMs: 150,
  /** Player frame interval assumed until measured (s); then an average of the measured intervals. */
  defaultPlayerFrameS: 1 / 30,

  /** Latency suggestion after a song (never applied automatically): the median best lag of the
   * moves rated at least latencySuggestionMinRating, if there are at least this many. It is
   * suggested only when the median is outside timingToleranceMs. */
  latencySuggestionMinMoves: 20,
  latencySuggestionMinRating: 'GOOD' as Rating,
}

export type ScoringConfig = typeof SCORING_CONFIG

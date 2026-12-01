import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { validateRecording, type PoseRecording } from '../pose/recording'
import { armsUp, asymmetric, dance, otherSide, raiseArm, record, squat, swapLabels, type Limb, type PoseSpec } from './__fixtures__/synthetic'
import { compareFrame, piecewiseLinear } from './compare'
import { SCORING_CONFIG, SEGMENTS } from './config'
import { coachFeatureFrames, facesCamera, playerFeatureFrames, poseFeatures, swapLeftRight, type FeatureFrame } from './features'
import { rate, totalScore } from './rating'
import { scoreMove, timingFactor, type Move } from './scoreMove'

const feats = (rec: PoseRecording): FeatureFrame[] => playerFeatureFrames(rec.frames)
const MOVES: Move[] = [1, 2, 3, 4].map((s) => ({ start: s, end: s + 1 }))
const DANCE = record(dance, { durationS: 6, seed: 1 })

function scores(player: PoseRecording, coach: PoseRecording, latencyMs = 0, moves = MOVES) {
  const p = feats(player)
  const c = feats(coach)
  return moves.map((m) => scoreMove(p, c, m, latencyMs))
}

describe('fixtures', () => {
  it('are valid recordings', () => {
    for (const rec of [DANCE, record(armsUp, { durationS: 1 }), record(raiseArm('left'), { durationS: 3 })])
      expect(validateRecording(rec).ok).toBe(true)
  })
})

describe('features', () => {
  it('are unit vectors independent of body size and position', () => {
    const lms = DANCE.frames[10].worldLandmarks
    const big = lms.map((p) => ({ ...p, x: 1.7 * p.x + 0.4, y: 1.7 * p.y - 0.2, z: 1.7 * p.z + 1 }))
    const a = poseFeatures(lms)
    const b = poseFeatures(big)
    a.dirs.forEach((d, i) => {
      expect(Math.hypot(...d)).toBeCloseTo(1, 9)
      d.forEach((x, k) => expect(b.dirs[i][k]).toBeCloseTo(x, 9))
    })
    expect(a.dirs).toHaveLength(SEGMENTS.length)
  })

  it('scale z by 0.5 before normalizing', () => {
    const lms = record(() => ({ ...armsUp(), lArm: { upper: [90, 45], lower: [90, 45] } }), { durationS: 0.1, noiseM: 0 }).frames[0].worldLandmarks
    const d = poseFeatures(lms).dirs[SEGMENTS.indexOf('leftUpperArm')]
    // raw direction (0.707, 0, -0.707): z halved -> angle atan(0.5) below horizontal
    expect(Math.atan2(-d[2], d[0])).toBeCloseTo(Math.atan(0.5), 3)
  })

  it('facesCamera: false side-on or facing away', () => {
    const at = (spec: PoseSpec) => record(() => spec, { durationS: 0.1, noiseM: 0 }).frames[0].worldLandmarks
    expect(facesCamera(at(armsUp()))).toBe(true)
    expect(facesCamera(at({ ...armsUp(), turn: 80 }))).toBe(false)
    expect(facesCamera(at({ ...armsUp(), turn: 180, noseVis: 0.1 }))).toBe(false)
  })

  it('reads map frames (world arrays + vis) the same as recording frames', () => {
    const f = DANCE.frames[5]
    const asMap = coachFeatureFrames([{ t: f.t, world: f.worldLandmarks.map((p) => [p.x, p.y, p.z]), vis: f.worldLandmarks.map((p) => p.visibility) }])
    expect(asMap[0].features).toEqual(poseFeatures(f.worldLandmarks))
  })
})

describe('compareFrame', () => {
  const f = poseFeatures(DANCE.frames[20].worldLandmarks)

  it('maps the mean angle error through the config curve', () => {
    expect(piecewiseLinear(10, SCORING_CONFIG.angleScoreCurve)).toBe(100)
    expect(piecewiseLinear(37.5, SCORING_CONFIG.angleScoreCurve)).toBe(50)
    expect(piecewiseLinear(90, SCORING_CONFIG.angleScoreCurve)).toBe(0)
    expect(compareFrame(f, f)!.score).toBe(100)
  })

  it('is unscorable (null), not 0, when too little is visible', () => {
    const hidden = { ...f, vis: f.vis.map(() => 0.2) }
    expect(compareFrame(hidden, f)).toBeNull()
    const armsOnly = { ...f, vis: f.vis.map((_, i) => (i < 4 ? 0.9 : 0.1)) }
    expect(compareFrame(armsOnly, f)!.totalWeight).toBeCloseTo(4 * 1.5 * 0.9)
  })

  it('weights arms above legs', () => {
    const c = SCORING_CONFIG.segmentWeights
    expect(c.leftUpperArm).toBeGreaterThan(c.leftThigh)
    expect(c.rightForearm).toBeGreaterThan(c.rightShin)
  })

  it('swaps left/right only when someone faces away', () => {
    const swapped = swapLeftRight(f)
    const front = compareFrame(swapped, f)!
    expect(front.swapped).toBe(false)
    expect(front.score).toBeLessThan(60)
    const away = compareFrame({ ...swapped, facesCamera: false }, f)!
    expect(away.swapped).toBe(true)
    expect(away.score).toBe(100)
  })
})

describe('scoreMove', () => {
  it('a recording compared to itself scores ~100', () => {
    for (const s of scores(DANCE, DANCE)) {
      expect(s.unscorable).toBe(false)
      expect(s.score).toBeGreaterThan(97)
      expect(Math.abs(s.bestLagMs!)).toBeLessThan(10)
    }
  })

  it('a different recording of the same dance (other noise, 15 fps coach) scores ~100', () => {
    const coach = record(dance, { durationS: 6, fps: 15, seed: 7 })
    for (const s of scores(DANCE, coach)) expect(s.score).toBeGreaterThan(95)
  })

  it('arms-up vs squat scores low', () => {
    for (const s of scores(record(armsUp, { durationS: 6 }), record(squat, { durationS: 6, seed: 4 }))) {
      expect(s.score).toBeLessThan(20)
      expect(rate(s.score)).toBe('X')
    }
  })

  it('latency is corrected, but leftover lag is judged (the lag search does not hide bad timing)', () => {
    const late = record(dance, { durationS: 6, startT: 0.3, seed: 2 })
    const corrected = scores(late, DANCE, 300)
    const uncorrected = scores(late, DANCE, 0)
    corrected.forEach((s, i) => {
      expect(s.score).toBeGreaterThan(95)
      expect(Math.abs(s.bestLagMs!)).toBeLessThan(15)
      expect(uncorrected[i].bestLagMs).toBeGreaterThan(280)
      expect(uncorrected[i].score).toBeLessThan(0.4 * s.score)
    })
  })

  it('timing penalty: 50 ms late keeps full score, 250 ms late loses most of it', () => {
    const s50 = scores(record(dance, { durationS: 6, startT: 0.05, seed: 3 }), DANCE)
    const s250 = scores(record(dance, { durationS: 6, startT: 0.25, seed: 3 }), DANCE)
    s50.forEach((s, i) => {
      expect(s.bestLagMs).toBeGreaterThanOrEqual(40)
      expect(s.bestLagMs).toBeLessThanOrEqual(60)
      expect(s.timingFactor).toBe(1)
      expect(s.score).toBeGreaterThan(95)
      expect(s250[i].bestLagMs).toBeGreaterThanOrEqual(240)
      expect(s250[i].bestLagMs).toBeLessThanOrEqual(260)
      expect(s250[i].score).toBeLessThan(0.55 * s.score)
    })
  })

  it('timing factor: 1 within tolerance, linear down to the floor at the search limit', () => {
    expect(timingFactor(-100)).toBe(1)
    expect(timingFactor(200)).toBeCloseTo(0.65)
    expect(timingFactor(300)).toBeCloseTo(SCORING_CONFIG.timingFloor)
    expect(timingFactor(-1000)).toBe(SCORING_CONFIG.timingFloor)
  })

  it('a frozen pose rates X on moving sections', () => {
    for (const m of MOVES) {
      const frozen = record(() => dance(m.start + 0.5), { durationS: 6, seed: 5 })
      const s = scores(frozen, DANCE, 0, [m])[0]
      expect(s.coachEnergy).toBeGreaterThan(SCORING_CONFIG.minCoachEnergy)
      expect(s.motionFactor).toBeLessThan(0.65)
      expect(rate(s.score)).toBe('X')
    }
  })

  it('holding still while the coach holds still is fine', () => {
    const s = scores(record(armsUp, { durationS: 6, seed: 6 }), record(armsUp, { durationS: 6, seed: 9 }))
    for (const m of s) {
      expect(m.motionFactor).toBe(1)
      expect(rate(m.score)).toBe('PERFECT')
    }
  })

  it('wrong arm: the same move mirrored onto the other side scores low when facing the camera', () => {
    const coach = record(asymmetric, { durationS: 6, seed: 12 })
    const right = scores(record(asymmetric, { durationS: 6, seed: 8 }), coach)
    const wrong = scores(record(otherSide(asymmetric), { durationS: 6, seed: 8 }), coach)
    right.forEach((s, i) => {
      expect(s.score).toBeGreaterThan(95)
      expect(wrong[i].score).toBeLessThan(20)
    })
  })

  it("MediaPipe's left/right mix-up is forgiven when the player faces away", () => {
    const away = (t: number): PoseSpec => ({ ...dance(t), noseVis: 0.1 })
    const mixedUp = swapLabels(record(away, { durationS: 6, seed: 8 }))
    for (const s of scores(mixedUp, DANCE)) expect(s.score).toBeGreaterThan(95)
    // ...but not when the player faces the camera
    for (const s of scores(swapLabels(record(dance, { durationS: 6, seed: 8 })), DANCE)) expect(s.score).toBeLessThan(40)
  })

  it('fewer than half the frames scorable -> unscorable with score 0', () => {
    const gappy: PoseRecording = { ...DANCE, frames: DANCE.frames.filter((f) => f.t < 1.3 || f.t > 2.9) }
    const s = scores(gappy, DANCE, 0, [{ start: 1, end: 3 }])[0]
    expect(s).toMatchObject({ score: 0, unscorable: true, bestLagMs: null })
    const hidden: PoseRecording = { ...DANCE, frames: DANCE.frames.map((f) => ({ ...f, worldLandmarks: f.worldLandmarks.map((p) => ({ ...p, visibility: 0.1 })) })) }
    expect(scores(hidden, DANCE, 0, [MOVES[0]])[0].unscorable).toBe(true)
  })
})

describe('rating and total', () => {
  it('rates by the config cutoffs', () => {
    expect([0, 39.9, 40, 54.9, 55, 69.9, 70, 84.9, 85, 100].map((s) => rate(s))).toEqual([
      'X', 'X', 'OK', 'OK', 'GOOD', 'GOOD', 'SUPER', 'SUPER', 'PERFECT', 'PERFECT',
    ])
  })

  it('totals 13,333 for all PERFECT, skipping excluded moves', () => {
    expect(totalScore([{ rating: 'PERFECT' }, { rating: 'PERFECT' }, { rating: 'X', excluded: true }])).toBe(13333)
    expect(totalScore([{ rating: 'PERFECT' }, { rating: 'GOOD' }, { rating: 'OK' }, { rating: 'X' }])).toBe(Math.round((13333 / 4) * 1.9))
    expect(totalScore([{ rating: 'SUPER' }, { rating: 'SUPER' }, { rating: 'SUPER' }])).toBe(Math.round(13333 * 0.8))
    expect(totalScore([])).toBe(0)
    expect(totalScore([{ rating: 'PERFECT', excluded: true }])).toBe(0)
  })
})

describe('contract with the mapper (backend/tests/fixtures/contract_map.json)', () => {
  const path = fileURLToPath(new URL('../../../backend/tests/fixtures/contract_map.json', import.meta.url))
  const map = JSON.parse(readFileSync(path, 'utf8'))
  const coach = coachFeatureFrames(map.frames)
  const moves: Move[] = map.moves
  // The coach raises their LEFT arm; the map is mirrored, so it matches a player raising their RIGHT.
  const play = (side: 'left' | 'right') =>
    moves.map((m) => scoreMove(feats(record(raiseArm(side), { durationS: map.duration_s + 0.4, seed: 11 })), coach, m, 0))

  it('is the mirrored map the mapper writes', () => {
    expect(map.mirrored).toBe(true)
    expect(map.landmark_order).toBe('mediapipe_pose_33')
  })

  it('a player raising their RIGHT arm matches', () => {
    for (const s of play('right')) expect(s.score).toBeGreaterThan(85)
  })

  it('a player raising their LEFT arm does not (once the arm is up)', () => {
    const s = play('left')
    expect(s[1].score).toBeLessThan(40)
    expect(s[2].score).toBeLessThan(40)
  })
})

describe('lag evidence: timing is judged at a non-zero lag only if it beats lag 0 by lagEvidenceDeg', () => {
  // A slow move (the left arm rising 6°/s): shifting it 300 ms changes the pose by under 2°, so the
  // error curve is nearly flat and the lag it finds says little about the player's timing.
  const slow = (t: number): PoseSpec => {
    const s = armsUp()
    const a = 60 + 6 * t
    return { ...s, lArm: { upper: [a, 0], lower: [a + 5, 0] } }
  }
  const noPrior = { ...SCORING_CONFIG, lagPriorDegPer100Ms: 0 }

  it('a flat-cost move gets timing 1 (judged at lag 0), the pose score still uses the found lag', () => {
    const coach = record(slow, { durationS: 6, seed: 21 })
    const player = record(slow, { durationS: 6, startT: 0.3, seed: 22 })
    for (const m of MOVES) {
      const s = scoreMove(feats(player), feats(coach), m, 0, noPrior)
      expect(Math.abs(s.bestLagMs!)).toBeGreaterThan(SCORING_CONFIG.timingToleranceMs)
      expect(s.judgedLagMs).toBe(0)
      expect(s.timingFactor).toBe(1)
      // Without the evidence rule the same move would lose points to timing.
      const strict = scoreMove(feats(player), feats(coach), m, 0, { ...noPrior, lagEvidenceDeg: 0 })
      expect(strict.timingFactor).toBeLessThan(1)
      expect(s.poseScore).toBe(strict.poseScore)
    }
  })

  it('a real 250 ms late copy still loses most of its score (the found lag is judged)', () => {
    const late = scores(record(dance, { durationS: 6, startT: 0.25, seed: 3 }), DANCE)
    const onTime = scores(record(dance, { durationS: 6, seed: 3 }), DANCE)
    late.forEach((s, i) => {
      expect(s.bestLagMs).toBeGreaterThanOrEqual(240)
      expect(s.judgedLagMs).toBe(s.bestLagMs)
      expect(s.score).toBeLessThan(0.55 * onTime[i].score)
    })
  })

  it('on time: found and judged lag are both ~0', () => {
    for (const s of scores(DANCE, DANCE)) expect(Math.abs(s.judgedLagMs!)).toBeLessThan(10)
  })
})

describe('motion: only moving less than the coach is penalized', () => {
  // The coach dances at half speed; the player does the same with both arms swinging 30° at 2 Hz on top.
  const coachPose = (t: number) => dance(t / 2)
  const wiggle = (t: number): PoseSpec => {
    const s = coachPose(t)
    const w = 30 * Math.sin(2 * Math.PI * 2 * t)
    const swing = (l: Limb, d: number): Limb => ({ upper: [l.upper[0] + d, l.upper[1]], lower: [l.lower[0] + d, l.lower[1]] })
    return { ...s, lArm: swing(s.lArm, w), rArm: swing(s.rArm, -w) }
  }

  it('moving more than the coach keeps motion factor 1', () => {
    const coach = record(coachPose, { durationS: 6, seed: 31 })
    for (const s of scores(record(wiggle, { durationS: 6, seed: 32 }), coach)) {
      expect(s.coachEnergy).toBeGreaterThan(SCORING_CONFIG.minCoachEnergy)
      expect(s.playerEnergy).toBeGreaterThan(1.3 * s.coachEnergy)
      expect(s.motionFactor).toBe(1)
    }
  })

  it('moving less is penalized in proportion: motionA + motionB x p / c (noise floor subtracted)', () => {
    const coach = record(wiggle, { durationS: 6, seed: 33 })
    for (const s of scores(record(coachPose, { durationS: 6, seed: 34 }), coach)) {
      const floor = SCORING_CONFIG.motionNoiseFloor
      const ratio = Math.max(0, s.playerEnergy - floor) / Math.max(0, s.coachEnergy - floor)
      expect(ratio).toBeLessThan(0.8)
      expect(s.motionFactor).toBeCloseTo(SCORING_CONFIG.motionA + SCORING_CONFIG.motionB * ratio, 9)
    }
  })
})

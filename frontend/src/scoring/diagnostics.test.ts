import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import type { PoseRecording } from '../pose/recording'
import { armsUp, asymmetric, dance, otherSide, raiseArm, record, skeleton, squat, type PoseSpec } from './__fixtures__/synthetic'
import { compareFrame } from './compare'
import { SEGMENTS, type Segment } from './config'
import {
  POSTURE_SEGMENTS,
  breakdown,
  coachPosture,
  isStanding,
  kneeBends,
  mapFrameLandmarks,
  pointsLost,
  postureStat,
  segmentTilts,
  tiltReport,
  torsoTilt,
  type MoveDiagnostics,
} from './diagnostics'
import { playerFeatureFrames, poseFeatures, swapLeftRight, type Landmark } from './features'
import { LiveScorer } from './liveScorer'
import { scoreMove } from './scoreMove'

const lmsOf = (spec: PoseSpec): Landmark[] => skeleton(spec).map(([x, y, z]) => ({ x, y, z, visibility: 0.95 }))
const feats = (rec: PoseRecording) => playerFeatureFrames(rec.frames)

/** Rotate landmarks about the x axis (a camera pitched up/down): + leans shoulders toward the camera. */
function pitch(lms: Landmark[], degs: number): Landmark[] {
  const a = (degs * Math.PI) / 180
  // Up is -y; leaning toward the camera moves the shoulders to -z.
  return lms.map((p) => ({ ...p, y: Math.cos(a) * p.y - Math.sin(a) * p.z, z: Math.sin(a) * p.y + Math.cos(a) * p.z }))
}
function roll(lms: Landmark[], degs: number): Landmark[] {
  const a = (degs * Math.PI) / 180
  // + moves the shoulders toward +x.
  return lms.map((p) => ({ ...p, x: Math.cos(a) * p.x - Math.sin(a) * p.y, y: Math.sin(a) * p.x + Math.cos(a) * p.y }))
}

describe('per-segment errors', () => {
  it('compareFrame reports each segment angle, null for segments without weight', () => {
    const coach = poseFeatures(lmsOf(armsUp()))
    const spec = armsUp()
    const player = poseFeatures(lmsOf({ ...spec, rArm: { upper: [spec.rArm.upper[0] - 40, 0], lower: [spec.rArm.lower[0] - 40, 0] } }))
    const fs = compareFrame(player, coach)!
    const e = Object.fromEntries(SEGMENTS.map((s, i) => [s, fs.segmentErrorDeg[i]]))
    expect(e.rightUpperArm!).toBeCloseTo(40, 0)
    expect(e.rightForearm!).toBeCloseTo(40, 0)
    for (const s of ['leftUpperArm', 'leftForearm', 'leftThigh', 'rightShin', 'torso']) expect(e[s]!).toBeLessThan(0.5)

    const hidden = { ...player, vis: player.vis.map((v, i) => (SEGMENTS[i] === 'leftShin' ? 0.1 : v)) }
    expect(compareFrame(hidden, coach)!.segmentErrorDeg[SEGMENTS.indexOf('leftShin')]).toBeNull()
  })

  it('after a left/right swap the segment errors are those of the swapped comparison', () => {
    const f = poseFeatures(lmsOf(asymmetric(1)))
    const fs = compareFrame({ ...swapLeftRight(f), facesCamera: false }, f)!
    expect(fs.swapped).toBe(true)
    for (const e of fs.segmentErrorDeg) expect(e!).toBeLessThan(1e-3)
  })

  it('scoreMove: the wrong arm shows up in the arm segments, not the legs or torso', () => {
    const coach = feats(record(raiseArm('right'), { durationS: 3.4, seed: 1 }))
    const right = scoreMove(feats(record(raiseArm('right'), { durationS: 3.4, seed: 2 })), coach, { start: 1.5, end: 3 }, 0)
    const wrong = scoreMove(feats(record(raiseArm('left'), { durationS: 3.4, seed: 2 })), coach, { start: 1.5, end: 3 }, 0)
    for (const s of SEGMENTS) expect(right.segmentErrorDeg[s]!).toBeLessThan(3)
    for (const s of ['leftUpperArm', 'leftForearm', 'rightUpperArm', 'rightForearm'] as Segment[]) expect(wrong.segmentErrorDeg[s]!).toBeGreaterThan(90)
    for (const s of ['leftThigh', 'leftShin', 'rightThigh', 'rightShin', 'torso'] as Segment[]) expect(wrong.segmentErrorDeg[s]!).toBeLessThan(3)
  })

  it('LiveScorer keeps them per move and summarizes them in results().breakdown', () => {
    const coach = feats(record(dance, { durationS: 6, seed: 1 }))
    const player = feats(record(otherSide(asymmetric), { durationS: 6.5, seed: 3 }))
    const scorer = new LiveScorer(coach, [1, 2, 3, 4].map((s, id) => ({ id, start: s, end: s + 1 })), 0)
    for (const f of player) {
      scorer.addPlayerFrame(f.t, f.features)
      scorer.tick(f.t)
    }
    scorer.flush(7)
    const r = scorer.results()
    for (const m of r.moves) {
      expect(m.segmentErrorDeg).not.toBeNull()
      expect(m.playerEnergy).not.toBeNull()
    }
    expect(r.breakdown.moves).toBe(4)
    expect(r.breakdown.groupErrorDeg.arms!).toBeGreaterThan(r.breakdown.groupErrorDeg.torso!)
  })
})

describe('breakdown', () => {
  const seg = (arm: number, leg: number, torso: number) =>
    Object.fromEntries(SEGMENTS.map((s) => [s, s === 'torso' ? torso : s.includes('Arm') || s.includes('Forearm') ? arm : leg])) as Record<Segment, number>
  const move = (over: Partial<MoveDiagnostics>): MoveDiagnostics => ({
    status: 'scored',
    score: 50,
    unscorable: false,
    poseScore: 100,
    timingFactor: 1,
    motionFactor: 1,
    bestLagMs: 0,
    segmentErrorDeg: seg(10, 20, 5),
    ...over,
  })

  it('splits lost points between pose, timing and motion by -ln(factor)', () => {
    expect(pointsLost({ poseScore: 50, timingFactor: 1, motionFactor: 1, score: 50 })).toEqual({ pose: 50, timing: 0, motion: 0 })
    const l = pointsLost({ poseScore: 50, timingFactor: 0.5, motionFactor: 1, score: 25 })
    expect(l.pose).toBeCloseTo(37.5, 9)
    expect(l.timing).toBeCloseTo(37.5, 9)
    expect(l.motion).toBe(0)
    expect(pointsLost({ poseScore: 100, timingFactor: 1, motionFactor: 1, score: 100 })).toEqual({ pose: 0, timing: 0, motion: 0 })
    const z = pointsLost({ poseScore: 0, timingFactor: 0.9, motionFactor: 0.9, score: 0 })
    expect(z.pose + z.timing + z.motion).toBeCloseTo(100, 9)
    expect(z.pose).toBeGreaterThan(90)
  })

  it('averages over scored, scorable moves and counts the biggest loss per move', () => {
    const b = breakdown([
      move({ poseScore: 60, score: 60, segmentErrorDeg: seg(30, 10, 4), bestLagMs: 100 }),
      move({ poseScore: 95, timingFactor: 0.5, score: 47.5, segmentErrorDeg: seg(10, 20, 6), bestLagMs: -200 }),
      move({ poseScore: 90, motionFactor: 0.4, score: 36, segmentErrorDeg: seg(20, 30, 2), bestLagMs: 0 }),
      move({ poseScore: 100, score: 100, segmentErrorDeg: { ...seg(0, 0, 0), leftShin: null } }),
      move({ unscorable: true, score: 0, poseScore: 0, segmentErrorDeg: seg(90, 90, 90) }),
      move({ status: 'paused', segmentErrorDeg: seg(90, 90, 90) }),
      move({ status: 'excluded', segmentErrorDeg: null, poseScore: null }),
    ])
    expect(b.moves).toBe(4)
    expect(b.unscorableMoves).toBe(1)
    expect(b.groupErrorDeg.arms).toBeCloseTo(15, 9)
    expect(b.groupErrorDeg.torso).toBeCloseTo(3, 9)
    // legs: 4 x 10, 4 x 20, 4 x 30, 3 x 0 (left shin missing) over 15 values
    expect(b.groupErrorDeg.legs).toBeCloseTo(240 / 15, 9)
    expect(b.segmentErrorDeg.leftShin).toBeCloseTo(20, 9)
    expect(b.meanTimingFactor).toBeCloseTo(0.875, 9)
    expect(b.meanMotionFactor).toBeCloseTo(0.85, 9)
    expect(b.meanLagMs).toBeCloseTo(-25, 9)
    expect(b.meanAbsLagMs).toBeCloseTo(75, 9)
    expect(b.biggestLoss).toEqual({ pose: 1, timing: 1, motion: 1, none: 1 })
  })

  it('handles a song with nothing scorable', () => {
    const b = breakdown([move({ unscorable: true })])
    expect(b).toMatchObject({ moves: 0, unscorableMoves: 1, meanPoseScore: null, meanLagMs: null })
    expect(b.groupErrorDeg.arms).toBeNull()
  })
})

describe('camera tilt / posture', () => {
  const standing = lmsOf(armsUp())
  const many = (lms: Landmark[], n: number) => Array.from({ length: n }, () => segmentTilts(lms))

  it('torsoTilt: upright is 0, and it reads pitch (toward the camera) and roll (toward +x)', () => {
    const t0 = torsoTilt(standing)!
    expect(t0.pitchDeg).toBeCloseTo(0, 6)
    expect(t0.rollDeg).toBeCloseTo(0, 6)
    expect(torsoTilt(pitch(standing, 12))!.pitchDeg).toBeCloseTo(12, 6)
    expect(torsoTilt(pitch(standing, -7))!.pitchDeg).toBeCloseTo(-7, 6)
    expect(torsoTilt(roll(standing, 9))!.rollDeg).toBeCloseTo(9, 6)
  })

  it('a tilted camera leans every segment by the same amount', () => {
    const t = segmentTilts(pitch(standing, 10))
    for (const s of POSTURE_SEGMENTS) expect(t[s]!.pitchDeg).toBeCloseTo(10 + segmentTilts(standing)[s]!.pitchDeg, 6)
  })

  it('segments with hidden joints are left out; knees and standing', () => {
    const t = segmentTilts(standing.map((p, i) => (i === 27 ? { ...p, visibility: 0.2 } : p)))
    expect(t.leftShin).toBeUndefined()
    expect(t.rightShin).toBeDefined()
    const [l, r] = kneeBends(standing)
    expect(l!).toBeLessThan(2)
    expect(r!).toBeLessThan(2)
    expect(isStanding(standing)).toBe(true)
    expect(isStanding(pitch(standing, 15))).toBe(true) // judged on the knees, not world vertical
    expect(isStanding(lmsOf(squat()))).toBe(false)
  })

  it('postureStat: medians per segment', () => {
    const p = postureStat([...many(pitch(standing, 10), 9), ...many(pitch(standing, 30), 2)])
    expect(p.torso!.frames).toBe(11)
    expect(p.torso!.pitchDeg).toBeCloseTo(10, 6)
  })

  it('tiltReport: a whole-body lean (tilted camera) is flagged as camera tilt', () => {
    const coach = coachPosture(Array.from({ length: 20 }, () => standing))
    const tilted = postureStat(many(pitch(standing, 8), 15))
    const r = tiltReport(tilted, tilted, coach)
    expect(r.verdictFrom).toBe('countdown')
    expect(r.countdownOffset.torso!.pitchDeg).toBeCloseTo(8, 6)
    expect(r.countdownOffset.leftShin!.pitchDeg).toBeCloseTo(8, 6)
    expect(r.systematic).toBe(true)
    expect(r.looksLikeCameraTilt).toBe(true)
  })

  it('tiltReport: only the torso leaning is not camera tilt; small offsets are not systematic', () => {
    const coach = coachPosture(Array.from({ length: 20 }, () => standing))
    // Bend at the hips only: rotate the upper body landmarks.
    const bent = (degs: number) => {
      const up = pitch(standing, degs)
      return standing.map((p, i) => (i <= 22 ? { ...up[i], y: up[i].y, z: up[i].z } : p))
    }
    const r = tiltReport(postureStat(many(bent(9), 10)), postureStat([]), coach)
    expect(r.systematic).toBe(true)
    expect(r.looksLikeCameraTilt).toBe(false)
    const small = tiltReport(postureStat([]), postureStat(many(pitch(standing, 3), 10)), coach)
    expect(small.verdictFrom).toBe('song')
    expect(small.systematic).toBe(false)
    const none = tiltReport(postureStat([]), postureStat([]), coach)
    expect(none).toMatchObject({ verdictFrom: null, systematic: false, looksLikeCameraTilt: null })
  })

  it('the contract coach (synthetic, upright) stands at ~0 degrees', () => {
    const map = JSON.parse(readFileSync(new URL('../../../backend/tests/fixtures/contract_map.json', import.meta.url), 'utf8'))
    const c = coachPosture(mapFrameLandmarks(map.frames))
    expect(c.standing.torso!.frames).toBeGreaterThan(10)
    expect(Math.abs(c.standing.torso!.pitchDeg)).toBeLessThan(2)
    expect(Math.abs(c.standing.torso!.rollDeg)).toBeLessThan(2)
  })
})

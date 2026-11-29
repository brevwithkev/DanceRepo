// Synthetic pose recordings for scoring tests, in the real recording format
// (src/pose/recording.ts). Deterministic: a seeded PRNG adds ~3 mm of landmark noise.
//
// World coordinates follow MediaPipe: metres, hip-centred, x = the dancer's LEFT side
// (+x for a dancer facing the camera), y down, z negative toward the camera.

import { RECORDING_FORMAT, RECORDING_VERSION, type PoseRecording, type RecordedLandmark } from '../../pose/recording'

type V = [number, number, number]

/** Limb directions in degrees. raise: 0 = hanging down, 90 = out to the side, 180 = straight up.
 * fwd: elevation toward the camera (90 = pointing at the camera). */
export interface Limb {
  upper: [raise: number, fwd: number]
  lower: [raise: number, fwd: number]
}

export interface PoseSpec {
  lArm: Limb
  rArm: Limb
  lLeg: Limb
  rLeg: Limb
  /** Rotation of the whole body about the vertical axis (degrees; 90 = side-on, 180 = back to camera). */
  turn?: number
  noseVis?: number
  vis?: number
}

const LEN = { upperArm: 0.28, forearm: 0.25, thigh: 0.42, shin: 0.4 }

function dir(raise: number, fwd: number, side: number): V {
  const r = (raise * Math.PI) / 180
  const f = (fwd * Math.PI) / 180
  return [side * Math.sin(r) * Math.cos(f), Math.cos(r) * Math.cos(f), -Math.sin(f)]
}

const add = (a: V, d: V, s: number): V => [a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s]

/** 33 world landmarks for a pose spec (no noise). */
export function skeleton(spec: PoseSpec): V[] {
  const p: V[] = Array.from({ length: 33 }, () => [0, 0, 0] as V)
  p[0] = [0, -0.72, -0.1]
  for (const [side, s] of [
    ['l', 1],
    ['r', -1],
  ] as const) {
    const o = side === 'l' ? 0 : 1 // left landmark indices are odd-before-even pairs: left = lower index
    const eye: [number, number, number] = [1 + 3 * o, 2 + 3 * o, 3 + 3 * o]
    p[eye[0]] = [0.02 * s, -0.75, -0.08]
    p[eye[1]] = [0.035 * s, -0.75, -0.08]
    p[eye[2]] = [0.05 * s, -0.75, -0.08]
    p[7 + o] = [0.08 * s, -0.73, 0]
    p[9 + o] = [0.025 * s, -0.68, -0.09]
    const arm = side === 'l' ? spec.lArm : spec.rArm
    const leg = side === 'l' ? spec.lLeg : spec.rLeg
    const sh: V = [0.18 * s, -0.5, 0]
    const el = add(sh, dir(arm.upper[0], arm.upper[1], s), LEN.upperArm)
    const fd = dir(arm.lower[0], arm.lower[1], s)
    const wr = add(el, fd, LEN.forearm)
    p[11 + o] = sh
    p[13 + o] = el
    p[15 + o] = wr
    p[17 + o] = add(wr, fd, 0.08) // pinky
    p[19 + o] = add(wr, fd, 0.09) // index
    p[21 + o] = add(wr, fd, 0.06) // thumb
    const hip: V = [0.1 * s, 0, 0]
    const kn = add(hip, dir(leg.upper[0], leg.upper[1], s), LEN.thigh)
    const sd = dir(leg.lower[0], leg.lower[1], s)
    const an = add(kn, sd, LEN.shin)
    p[23 + o] = hip
    p[25 + o] = kn
    p[27 + o] = an
    p[29 + o] = [an[0], an[1] + 0.05, an[2] + 0.05] // heel
    p[31 + o] = [an[0], an[1] + 0.06, an[2] - 0.12] // foot index
  }
  const turn = ((spec.turn ?? 0) * Math.PI) / 180
  if (turn) {
    const c = Math.cos(turn)
    const sn = Math.sin(turn)
    for (const q of p) [q[0], q[2]] = [c * q[0] + sn * q[2], -sn * q[0] + c * q[2]]
  }
  return p
}

function prng(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export interface RecordOptions {
  durationS: number
  fps?: number
  /** Added to every frame time (s): a late (+) or early (-) player. */
  startT?: number
  noiseM?: number
  seed?: number
}

/** A recording of pose(t) for t in [0, durationS), frame times shifted by startT. */
export function record(pose: (t: number) => PoseSpec, opts: RecordOptions): PoseRecording {
  const fps = opts.fps ?? 30
  const rnd = prng(opts.seed ?? 1)
  const noise = opts.noiseM ?? 0.003
  const n = Math.floor(opts.durationS * fps)
  const frames = []
  for (let k = 0; k < n; k++) {
    const t = k / fps
    const spec = pose(t)
    const world = skeleton(spec).map((q, i): RecordedLandmark => {
      const vis = i === 0 ? (spec.noseVis ?? spec.vis ?? 0.95) : (spec.vis ?? 0.95)
      return {
        x: q[0] + (rnd() - 0.5) * 2 * noise,
        y: q[1] + (rnd() - 0.5) * 2 * noise,
        z: q[2] + (rnd() - 0.5) * 2 * noise,
        visibility: vis,
      }
    })
    const image = world.map((q) => ({ x: 0.5 - 0.3 * q.x, y: 0.55 + 0.3 * q.y, z: q.z, visibility: q.visibility }))
    frames.push({ t: Math.round((t + (opts.startT ?? 0)) * 1000) / 1000, landmarks: image, worldLandmarks: world })
  }
  return { format: RECORDING_FORMAT, version: RECORDING_VERSION, model: 'synthetic', createdAt: '2026-11-28T00:00:00.000Z', frames }
}

const sin = (f: number, t: number, ph = 0) => Math.sin(2 * Math.PI * f * t + ph)

/** A continuous, non-periodic, left/right-asymmetric dance, facing the camera. */
export function dance(t: number): PoseSpec {
  const lu = 95 + 65 * sin(0.8, t) + 15 * sin(1.9, t, 1)
  const ru = 55 + 45 * sin(0.55, t, 1.2) + 10 * sin(1.4, t, 2)
  return {
    lArm: { upper: [lu, 20 * sin(0.4, t)], lower: [lu + 45 * sin(1.3, t, 0.5), 35 + 30 * sin(0.7, t, 2)] },
    rArm: { upper: [ru, 40 + 30 * sin(0.33, t, 0.3)], lower: [ru + 60 + 30 * sin(1.1, t), 20 * sin(0.9, t, 1)] },
    lLeg: { upper: [12 + 10 * sin(1.1, t), 15 * sin(0.6, t, 1)], lower: [5 + 8 * sin(1.1, t, 0.8), -10 * sin(0.6, t, 1)] },
    rLeg: { upper: [6 + 6 * sin(0.9, t, 2), 25 * sin(0.45, t)], lower: [3, -20 * sin(0.45, t, 0.4)] },
  }
}

/** Clearly left/right-asymmetric, facing the camera: the left arm works overhead, the right arm
 * stays low, the left leg kicks out to the side. */
export function asymmetric(t: number): PoseSpec {
  const lu = 150 + 25 * sin(0.9, t)
  return {
    lArm: { upper: [lu, 10 * sin(0.5, t)], lower: [lu + 20 * sin(1.4, t, 1), 15 * sin(0.7, t)] },
    rArm: { upper: [15 + 10 * sin(0.8, t, 2), 10], lower: [25 + 30 * sin(1.2, t), 30 + 20 * sin(0.6, t)] },
    lLeg: { upper: [30 + 12 * sin(1.1, t), 0], lower: [25 + 10 * sin(1.1, t, 0.5), 0] },
    rLeg: { upper: [4, 0], lower: [3, 0] },
  }
}

const straightLeg: Limb = { upper: [4, 0], lower: [3, 0] }

/** Both arms straight up, standing. */
export function armsUp(): PoseSpec {
  return { lArm: { upper: [172, 0], lower: [176, 0] }, rArm: { upper: [172, 0], lower: [176, 0] }, lLeg: straightLeg, rLeg: straightLeg }
}

/** Squat: thighs forward, shins back, arms reaching forward. */
export function squat(): PoseSpec {
  const leg: Limb = { upper: [10, 65], lower: [5, -25] }
  const arm: Limb = { upper: [20, 75], lower: [15, 80] }
  return { lArm: arm, rArm: arm, lLeg: leg, rLeg: leg }
}

/** Raising one arm out to the side and up, timed like the mapper's contract coach
 * (backend/mapper/contract.py): hanging 0-1 s, smooth raise 1-2 s, straight up 2-3 s. */
export function raiseArm(side: 'left' | 'right') {
  return (t: number): PoseSpec => {
    const u = Math.min(1, Math.max(0, t - 1))
    const a = (180 * (1 - Math.cos(Math.PI * u))) / 2
    const raised: Limb = { upper: [6 + a, 0], lower: [4.6 + a, 0] }
    const down: Limb = { upper: [6, 0], lower: [4.6, 0] }
    return { lArm: side === 'left' ? raised : down, rArm: side === 'right' ? raised : down, lLeg: straightLeg, rLeg: straightLeg }
  }
}

/** The same move done with the other side of the body (a geometric mirror: the wrong arm). */
export function otherSide(pose: (t: number) => PoseSpec) {
  return (t: number): PoseSpec => {
    const s = pose(t)
    return { ...s, lArm: s.rArm, rArm: s.lArm, lLeg: s.rLeg, rLeg: s.lLeg }
  }
}

/** Left and right LABELS swapped on every landmark, geometry unchanged (MediaPipe's mix-up). */
export function swapLabels(rec: PoseRecording): PoseRecording {
  const perm = Array.from({ length: 33 }, (_, i) => {
    if (i === 0) return 0
    if (i <= 6) return i <= 3 ? i + 3 : i - 3
    return i % 2 === 1 ? i + 1 : i - 1
  })
  return { ...rec, frames: rec.frames.map((f) => ({ ...f, landmarks: perm.map((j) => f.landmarks[j]), worldLandmarks: perm.map((j) => f.worldLandmarks[j]) })) }
}

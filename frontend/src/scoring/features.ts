// Pose features for scoring: unit direction vectors of 8 limb segments + the torso.
//
// Unit vectors make the score independent of body size and position. Segments, not joint
// angles: a shoulder angle can't tell arm-forward from arm-out-to-the-side. z is scaled down
// before normalizing because single-camera depth is the noisiest axis.
//
// Coach frames come from the map (already mirrored by the mapper); player frames are exactly
// what MediaPipe reports (never mirrored). Both use MediaPipe's 33-landmark order.

import { SCORING_CONFIG, SEGMENTS, type Segment } from './config'

export type Vec3 = readonly [number, number, number]

export interface Landmark {
  x: number
  y: number
  z: number
  visibility?: number
}

export const NOSE = 0
const L_SHOULDER = 11
const R_SHOULDER = 12
const L_HIP = 23
const R_HIP = 24

/** [from, to] landmark indices; the torso is special-cased (hip-mid -> shoulder-mid). */
const SEGMENT_JOINTS: Record<Exclude<Segment, 'torso'>, readonly [number, number]> = {
  leftUpperArm: [11, 13],
  leftForearm: [13, 15],
  rightUpperArm: [12, 14],
  rightForearm: [14, 16],
  leftThigh: [23, 25],
  leftShin: [25, 27],
  rightThigh: [24, 26],
  rightShin: [26, 28],
}

/** Segment index -> its left/right partner (the torso is its own partner). */
export const SWAP_INDEX: readonly number[] = SEGMENTS.map((s) => {
  const partner = s.startsWith('left') ? s.replace('left', 'right') : s.startsWith('right') ? s.replace('right', 'left') : s
  return SEGMENTS.indexOf(partner as Segment)
})

export interface PoseFeatures {
  /** One unit vector per SEGMENTS entry (z scaled before normalizing). */
  dirs: Vec3[]
  /** Visibility per segment: the lower of its endpoints. */
  vis: number[]
  facesCamera: boolean
}

export interface FeatureFrame {
  /** Song time in seconds. */
  t: number
  features: PoseFeatures
}

const visOf = (p: Landmark) => p.visibility ?? 1

function unit(dx: number, dy: number, dz: number, zScale: number): Vec3 {
  const z = dz * zScale
  const n = Math.hypot(dx, dy, z)
  return n > 1e-9 ? [dx / n, dy / n, z / n] : [0, 0, 0]
}

function mid(a: Landmark, b: Landmark): Landmark {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2, visibility: Math.min(visOf(a), visOf(b)) }
}

/**
 * False when the dancer is side-on (shoulder width in x small relative to torso length) or
 * facing away (nose behind the shoulders, or barely visible). Then MediaPipe often mixes up
 * left and right.
 */
export function facesCamera(lms: readonly Landmark[], cfg = SCORING_CONFIG): boolean {
  const shoulderMid = mid(lms[L_SHOULDER], lms[R_SHOULDER])
  const hipMid = mid(lms[L_HIP], lms[R_HIP])
  const torso = Math.hypot(shoulderMid.x - hipMid.x, shoulderMid.y - hipMid.y, shoulderMid.z - hipMid.z)
  const width = Math.abs(lms[L_SHOULDER].x - lms[R_SHOULDER].x)
  if (torso < 1e-6 || width / torso < cfg.minShoulderWidthRatio) return false
  // Back turned: the nose is behind the shoulders (z grows away from the camera).
  if ((shoulderMid.z - lms[NOSE].z) / torso < cfg.minNoseForwardRatio) return false
  return visOf(lms[NOSE]) >= cfg.minNoseVisibility
}

/** Features of one frame of 33 world landmarks (metres). */
export function poseFeatures(lms: readonly Landmark[], cfg = SCORING_CONFIG): PoseFeatures {
  if (lms.length < 33) throw new Error(`expected 33 landmarks, got ${lms.length}`)
  const dirs: Vec3[] = []
  const vis: number[] = []
  for (const s of SEGMENTS) {
    const [a, b] =
      s === 'torso' ? [mid(lms[L_HIP], lms[R_HIP]), mid(lms[L_SHOULDER], lms[R_SHOULDER])] : SEGMENT_JOINTS[s].map((i) => lms[i])
    dirs.push(unit(b.x - a.x, b.y - a.y, b.z - a.z, cfg.zScale))
    vis.push(Math.min(visOf(a), visOf(b)))
  }
  return { dirs, vis, facesCamera: facesCamera(lms, cfg) }
}

/** The same pose with every left segment relabelled right and vice versa (no geometry change). */
export function swapLeftRight(f: PoseFeatures): PoseFeatures {
  return { dirs: SWAP_INDEX.map((j) => f.dirs[j]), vis: SWAP_INDEX.map((j) => f.vis[j]), facesCamera: f.facesCamera }
}

/** Map frames (schema v1: {t, world: 33 x [x, y, z], vis: 33}) -> feature frames. */
export function coachFeatureFrames(
  frames: ReadonlyArray<{ t: number; world: ReadonlyArray<readonly number[]>; vis: readonly number[] }>,
  cfg = SCORING_CONFIG,
): FeatureFrame[] {
  return frames.map((f) => ({
    t: f.t,
    features: poseFeatures(
      f.world.map((p, i) => ({ x: p[0], y: p[1], z: p[2], visibility: f.vis[i] })),
      cfg,
    ),
  }))
}

/** Player frames (recording format: {t, worldLandmarks}) -> feature frames. Never mirrored. */
export function playerFeatureFrames(
  frames: ReadonlyArray<{ t: number; worldLandmarks: readonly Landmark[] }>,
  cfg = SCORING_CONFIG,
): FeatureFrame[] {
  return frames.map((f) => ({ t: f.t, features: poseFeatures(f.worldLandmarks, cfg) }))
}

/** Angle in radians between two unit vectors. */
export function angleBetween(a: Vec3, b: Vec3): number {
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
  return Math.acos(Math.max(-1, Math.min(1, d)))
}

/**
 * Features at time t, linearly interpolated between the two neighbouring frames (directions
 * re-normalized). null outside the frames or across a gap longer than maxGapS.
 * `frames` must be sorted by t.
 */
export function featuresAt(frames: readonly FeatureFrame[], t: number, maxGapS = SCORING_CONFIG.maxPlayerGapS): PoseFeatures | null {
  const n = frames.length
  if (n === 0 || t < frames[0].t - 1e-9 || t > frames[n - 1].t + 1e-9) return null
  let lo = 0
  let hi = n - 1
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1
    if (frames[m].t <= t) lo = m
    else hi = m
  }
  const a = frames[lo]
  const b = frames[hi]
  if (lo === hi || b.t - a.t < 1e-9) return a.features
  if (b.t - a.t > maxGapS) return null
  const w = Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t)))
  const fa = a.features
  const fb = b.features
  return {
    dirs: fa.dirs.map((da, i) => {
      const db = fb.dirs[i]
      const x = da[0] + w * (db[0] - da[0])
      const y = da[1] + w * (db[1] - da[1])
      const z = da[2] + w * (db[2] - da[2])
      const len = Math.hypot(x, y, z)
      return len > 1e-9 ? ([x / len, y / len, z / len] as Vec3) : da
    }),
    vis: fa.vis.map((va, i) => va + w * (fb.vis[i] - va)),
    facesCamera: w < 0.5 ? fa.facesCamera : fb.facesCamera,
  }
}

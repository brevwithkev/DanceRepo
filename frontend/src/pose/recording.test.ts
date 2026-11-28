import { describe, expect, it } from 'vitest'
import { PoseRecorder, RECORDING_LANDMARKS, validateRecording, type RecordedLandmark } from './recording'

function lms(seed = 0): RecordedLandmark[] {
  return Array.from({ length: RECORDING_LANDMARKS }, (_, i) => ({
    x: 0.5 + i * 0.001 + seed * 1e-4,
    y: 0.25 + i * 0.01,
    z: -0.1,
    visibility: 0.9,
  }))
}

function validRecording() {
  return {
    format: 'jd-pose-recording',
    version: 1,
    model: 'pose_landmarker_lite',
    createdAt: '2026-11-27T12:00:00.000Z',
    frames: [
      { t: 0, landmarks: lms(), worldLandmarks: lms() },
      { t: 0.033, landmarks: lms(1), worldLandmarks: lms(1) },
    ],
  }
}

describe('validateRecording', () => {
  it('accepts a valid recording', () => {
    const r = validateRecording(validRecording())
    expect(r.ok).toBe(true)
  })

  it('accepts a JSON round trip', () => {
    expect(validateRecording(JSON.parse(JSON.stringify(validRecording()))).ok).toBe(true)
  })

  it('rejects non-objects', () => {
    expect(validateRecording(null).ok).toBe(false)
    expect(validateRecording([]).ok).toBe(false)
    expect(validateRecording('x').ok).toBe(false)
  })

  it.each([
    ['missing model', (r: any) => delete r.model, 'model'],
    ['empty model', (r: any) => (r.model = ''), 'model'],
    ['wrong format', (r: any) => (r.format = 'other'), 'format'],
    ['wrong version', (r: any) => (r.version = 2), 'version'],
    ['bad createdAt', (r: any) => (r.createdAt = 'yesterday'), 'createdAt'],
    ['frames not array', (r: any) => (r.frames = {}), 'frames'],
    ['negative t', (r: any) => (r.frames[0].t = -1), 'frames[0].t'],
    ['NaN t', (r: any) => (r.frames[0].t = NaN), 'frames[0].t'],
    ['non-increasing t', (r: any) => (r.frames[1].t = 0), 'frames[1].t'],
    ['32 landmarks', (r: any) => r.frames[0].landmarks.pop(), 'frames[0].landmarks'],
    ['missing worldLandmarks', (r: any) => delete r.frames[1].worldLandmarks, 'frames[1].worldLandmarks'],
    ['landmark missing visibility', (r: any) => delete r.frames[0].landmarks[5].visibility, 'frames[0].landmarks[5].visibility'],
    ['landmark string coord', (r: any) => (r.frames[0].worldLandmarks[2].x = '1'), 'frames[0].worldLandmarks[2].x'],
  ])('rejects %s', (_name, mutate, field) => {
    const rec = validRecording()
    mutate(rec)
    const r = validateRecording(rec)
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.errors.some((e) => e.startsWith(field))).toBe(true)
  })

  it('caps the number of errors reported', () => {
    const rec = validRecording()
    rec.frames = Array.from({ length: 100 }, () => ({ t: -1, landmarks: [], worldLandmarks: [] }))
    const r = validateRecording(rec)
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.errors.length).toBeLessThanOrEqual(20)
  })
})

describe('PoseRecorder', () => {
  it('records 10 s of 30 fps frames as seconds since start, then stops', () => {
    const rec = new PoseRecorder('pose_landmarker_lite', 10, new Date('2026-11-27T12:00:00Z'))
    const start = 123456.7 // arbitrary performance.now() origin
    let done = false
    let i = 0
    while (!done) {
      done = rec.add(start + (i * 1000) / 30, lms(i), lms(i))
      i++
      expect(i).toBeLessThan(1000)
    }
    const r = rec.toRecording()
    expect(validateRecording(r).ok).toBe(true)
    expect(r.model).toBe('pose_landmarker_lite')
    expect(r.createdAt).toBe('2026-11-27T12:00:00.000Z')
    expect(r.frames[0].t).toBe(0)
    expect(r.frames.length).toBe(300)
    expect(r.frames.at(-1)!.t).toBeLessThan(10)
    expect(r.frames.at(-1)!.t).toBeGreaterThan(9.9)
    // Further results are ignored once done.
    expect(rec.add(start + 20000, lms(), lms())).toBe(true)
    expect(rec.toRecording().frames.length).toBe(300)
  })

  it('omits frames with no person but keeps their time base', () => {
    const rec = new PoseRecorder('pose_landmarker_full', 10)
    rec.add(1000, null, null)
    rec.add(1500, lms(), lms())
    rec.add(2000, null, null)
    rec.add(2250, lms(), lms())
    expect(rec.toRecording().frames.map((f) => f.t)).toEqual([0.5, 1.25])
  })

  it('copies landmarks with 5-decimal precision and no extra fields', () => {
    const rec = new PoseRecorder('pose_landmarker_lite', 10)
    const input = lms().map((p) => ({ ...p, x: 0.123456789, presence: 0.5 }))
    rec.add(0, input, input)
    input[0].x = 99 // mutating the source after add does not affect the recording
    const f = rec.toRecording().frames[0]
    expect(f.landmarks[0]).toEqual({ x: 0.12346, y: 0.25, z: -0.1, visibility: 0.9 })
    expect(f.worldLandmarks[0].x).toBe(0.12346)
  })

  it('does not mirror landmarks', () => {
    const rec = new PoseRecorder('pose_landmarker_lite', 10)
    const input = lms()
    input[15] = { x: 0.2, y: 0.3, z: 0, visibility: 1 } // left wrist on image-left
    rec.add(0, input, input)
    expect(rec.toRecording().frames[0].landmarks[15].x).toBe(0.2)
  })

  it('reports elapsed seconds', () => {
    const rec = new PoseRecorder('pose_landmarker_lite', 10)
    expect(rec.elapsedS).toBe(0)
    rec.add(0, lms(), lms())
    rec.add(2500, lms(), lms())
    expect(rec.elapsedS).toBe(2.5)
    expect(rec.done).toBe(false)
  })
})

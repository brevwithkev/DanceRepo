import { describe, expect, it } from 'vitest'
import { DEFAULT_LATENCY_OPTIONS, LEFT_WRIST, RIGHT_WRIST, estimateLatency, metronomeBeats } from '../scoring/latency'
import {
  CALIBRATION_RUN_FORMAT,
  buildCalibrationRun,
  calibrationRunFilename,
  toRunFrame,
  type RunFrameInput,
} from './calibrationRun'

const lms = (leftX: number, rightX: number, vis = 0.9) =>
  Array.from({ length: 33 }, (_, i) => ({
    x: i === LEFT_WRIST ? leftX : i === RIGHT_WRIST ? rightX : 0,
    y: 0.123456789,
    z: 0,
    visibility: vis,
  }))

const input = (over: Partial<RunFrameInput> = {}): RunFrameInput => ({
  frameTimeMs: 5150.123456,
  frameTimeSource: 'rvfc-presentationTime',
  captureTimeMs: 5110.5,
  landmarks: lms(0.4, 0.6),
  worldLandmarks: lms(-0.3, 0.3, 0.8),
  ...over,
})

describe('toRunFrame', () => {
  it('keeps both timestamps, says t comes from frameTimeMs, and stores both wrists with visibility', () => {
    const f = toRunFrame(input(), 0.000123456)
    expect(f).toEqual({
      t: 0.000123,
      tFrom: 'frameTimeMs',
      frameTimeMs: 5150.123,
      frameTimeSource: 'rvfc-presentationTime',
      captureTimeMs: 5110.5,
      wrists: {
        left: { x: -0.3, y: 0.12346, z: 0, visibility: 0.8 },
        right: { x: 0.3, y: 0.12346, z: 0, visibility: 0.8 },
      },
      imageWrists: {
        left: { x: 0.4, y: 0.12346, z: 0, visibility: 0.9 },
        right: { x: 0.6, y: 0.12346, z: 0, visibility: 0.9 },
      },
    })
  })

  it('records a missing captureTime as null and no person as null wrists', () => {
    const f = toRunFrame(input({ captureTimeMs: undefined, frameTimeSource: 'raf', landmarks: null, worldLandmarks: null }), 1)
    expect(f.captureTimeMs).toBeNull()
    expect(f.frameTimeSource).toBe('raf')
    expect(f.wrists).toBeNull()
    expect(f.imageWrists).toBeNull()
  })
})

describe('buildCalibrationRun', () => {
  // A tiny clap stream: wrists 0.6 m apart, closing to 0.05 m 200 ms after each beat.
  const beats = metronomeBeats(100, 16, 0)
  const frames = Array.from({ length: 400 }, (_, n) => {
    const t = -1 + n / 30
    let d = 0.6
    for (const b of beats) d -= 0.55 * Math.exp(-0.5 * ((t - (b + 0.2)) / 0.06) ** 2)
    return { t, worldLandmarks: lms(-d / 2, d / 2) }
  })
  const result = estimateLatency(frames, beats)
  const runFrames = frames.map((f) =>
    toRunFrame(input({ frameTimeMs: 5150 + f.t * 1000, worldLandmarks: f.worldLandmarks }), f.t),
  )

  const run = buildCalibrationRun({
    model: 'pose_landmarker_lite',
    bpm: 100,
    countInBeats: metronomeBeats(100, 4, -2.4),
    beats,
    scheduledBeat0PerfMs: 5000,
    audioOutputLatencyMs: 150,
    outputLatencyS: 0.14,
    baseLatencyS: 0.01,
    options: DEFAULT_LATENCY_OPTIONS,
    result,
    frames: runFrames,
    now: new Date('2026-11-27T22:15:03.456Z'),
  })

  it('contains beats, frames, claps with offsets/inlier flags, the output latency and the result', () => {
    expect(result.ok).toBe(true)
    expect(run.format).toBe(CALIBRATION_RUN_FORMAT)
    expect(run.beats).toHaveLength(16)
    expect(run.countInBeats).toEqual([-2.4, -1.8, -1.2, -0.6])
    expect(run.audioOutputLatencyMs).toBe(150)
    expect(run.reported).toEqual({ outputLatencyS: 0.14, baseLatencyS: 0.01 })
    expect(run.frames).toHaveLength(400)
    expect(run.claps).toHaveLength(16)
    for (const c of run.claps) {
      expect(c.inlier).toBe(true)
      expect(typeof c.beat).toBe('number')
      expect(Math.abs(c.offsetMs! - 200)).toBeLessThan(30)
    }
    expect(run.result.ok).toBe(true)
    expect(run.result.reason).toBeNull()
    expect(Math.abs(run.result.latencyMs! - 200)).toBeLessThan(30)
    expect(run.options.minInliers).toBe(10)
  })

  it('survives a JSON round trip unchanged', () => {
    expect(JSON.parse(JSON.stringify(run))).toEqual(run)
  })

  it('records a rejected run with its reason', () => {
    const failed = buildCalibrationRun({
      model: 'm',
      bpm: 100,
      countInBeats: [],
      beats,
      scheduledBeat0PerfMs: 0,
      audioOutputLatencyMs: 0,
      options: DEFAULT_LATENCY_OPTIONS,
      result: { ok: false, reason: 'No claps detected', claps: [] },
      frames: [],
    })
    expect(failed.result).toEqual({ ok: false, reason: 'No claps detected', latencyMs: null, inliers: null, spreadMs: null })
    expect(failed.reported).toEqual({ outputLatencyS: null, baseLatencyS: null })
  })

  it('names the file after the run time', () => {
    expect(calibrationRunFilename(run)).toBe('calibration-20261127-221503.json')
  })
})

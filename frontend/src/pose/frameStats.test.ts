import { describe, expect, it } from 'vitest'
import {
  Ema,
  LEFT_ANKLE,
  MonotonicTimestamp,
  NUM_LANDMARKS,
  RateMeter,
  RIGHT_ANKLE,
  StepBackDetector,
  visibilityColor,
} from './frameStats'

function pose(leftAnkle = 0.9, rightAnkle = 0.9) {
  const lms = Array.from({ length: NUM_LANDMARKS }, () => ({ visibility: 0.9 }))
  lms[LEFT_ANKLE] = { visibility: leftAnkle }
  lms[RIGHT_ANKLE] = { visibility: rightAnkle }
  return lms
}

describe('MonotonicTimestamp', () => {
  it('passes through increasing times', () => {
    const c = new MonotonicTimestamp()
    expect([c.next(10), c.next(20.5), c.next(33)]).toEqual([10, 20.5, 33])
  })

  it('never repeats or goes backwards', () => {
    const c = new MonotonicTimestamp()
    const out = [100, 100, 100, 99, 50, 103, 104].map((t) => c.next(t))
    for (let i = 1; i < out.length; i++) expect(out[i]).toBeGreaterThan(out[i - 1])
    expect(out).toEqual([100, 101, 102, 103, 104, 105, 106])
  })
})

describe('RateMeter', () => {
  it('reports results per second over a 1 s window', () => {
    const m = new RateMeter()
    for (let i = 0; i <= 60; i++) m.add((i * 1000) / 30) // 0..2000 ms at 30 Hz
    expect(m.rate(2000)).toBe(30)
  })

  it('counts results, not calls to rate()', () => {
    const m = new RateMeter()
    for (let t = 0; t <= 1000; t += 100) m.add(t) // 10 Hz
    // Polling rate() often (like rAF would) does not change the answer.
    for (let i = 0; i < 60; i++) m.rate(1000)
    expect(m.rate(1000)).toBe(10)
  })

  it('drops to zero when results stop', () => {
    const m = new RateMeter()
    for (let t = 0; t < 1000; t += 50) m.add(t)
    expect(m.rate(5000)).toBe(0)
  })
})

describe('Ema', () => {
  it('starts at the first value and moves toward new ones', () => {
    const e = new Ema(0.5)
    expect(e.value).toBeNull()
    expect(e.add(10)).toBe(10)
    expect(e.add(20)).toBe(15)
  })
})

describe('visibilityColor', () => {
  it('uses green > 0.7, yellow 0.4-0.7, red < 0.4', () => {
    expect(visibilityColor(0.95)).toBe('green')
    expect(visibilityColor(0.71)).toBe('green')
    expect(visibilityColor(0.7)).toBe('yellow')
    expect(visibilityColor(0.55)).toBe('yellow')
    expect(visibilityColor(0.4)).toBe('yellow')
    expect(visibilityColor(0.39)).toBe('red')
    expect(visibilityColor(0)).toBe('red')
  })
})

describe('StepBackDetector', () => {
  it('warns only after an ankle is below 0.5 for more than 1 s', () => {
    const d = new StepBackDetector()
    expect(d.update(0, pose(0.3, 0.9))).toBe(false)
    expect(d.update(500, pose(0.3, 0.9))).toBe(false)
    expect(d.update(1000, pose(0.3, 0.9))).toBe(false)
    expect(d.update(1033, pose(0.3, 0.9))).toBe(true)
  })

  it('triggers on either ankle', () => {
    const d = new StepBackDetector()
    d.update(0, pose(0.9, 0.2))
    expect(d.update(1500, pose(0.9, 0.2))).toBe(true)
  })

  it('resets when both ankles become visible', () => {
    const d = new StepBackDetector()
    d.update(0, pose(0.3, 0.3))
    expect(d.update(1200, pose(0.3, 0.3))).toBe(true)
    expect(d.update(1300, pose(0.8, 0.8))).toBe(false)
    expect(d.update(1400, pose(0.3, 0.8))).toBe(false)
    expect(d.update(2300, pose(0.3, 0.8))).toBe(false)
    expect(d.update(2500, pose(0.3, 0.8))).toBe(true)
  })

  it('a single good frame interrupts the 1 s hold', () => {
    const d = new StepBackDetector()
    d.update(0, pose(0.3, 0.9))
    d.update(900, pose(0.6, 0.9))
    expect(d.update(1500, pose(0.3, 0.9))).toBe(false)
  })

  it('does not warn when no person is detected, and resets', () => {
    const d = new StepBackDetector()
    d.update(0, pose(0.3, 0.3))
    expect(d.update(800, null)).toBe(false)
    expect(d.update(1500, pose(0.3, 0.3))).toBe(false)
  })
})

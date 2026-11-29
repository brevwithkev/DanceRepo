import { describe, expect, it } from 'vitest'
import { SongClock, formatSongTime } from './songClock'

describe('SongClock', () => {
  it('has no song time until anchored', () => {
    const c = new SongClock()
    expect(c.ready).toBe(false)
    expect(c.songTime(1000)).toBeNull()
  })

  it('converts performance.now() ms to song seconds through the latest anchor', () => {
    const c = new SongClock()
    c.set(10, 5000)
    expect(c.songTime(5000)).toBe(10)
    expect(c.songTime(5250)).toBeCloseTo(10.25, 9)
    // A camera frame that arrived just before the anchoring coach frame is shown.
    expect(c.songTime(4980)).toBeCloseTo(9.98, 9)
    c.set(10.5, 5520) // the next coach frame re-anchors (absorbs small drift)
    expect(c.songTime(5520)).toBe(10.5)
    expect(c.songTime(6020)).toBeCloseTo(11, 9)
  })

  it('follows the playback rate', () => {
    const c = new SongClock()
    c.set(2, 0, 0.5)
    expect(c.songTime(1000)).toBeCloseTo(2.5, 9)
  })

  it('clear() (pause, stall) stops conversions until re-anchored', () => {
    const c = new SongClock()
    c.set(10, 5000)
    c.clear()
    expect(c.ready).toBe(false)
    expect(c.songTime(5100)).toBeNull()
    c.set(10, 9000) // resumed at the same media time, later on the wall clock
    expect(c.songTime(9100)).toBeCloseTo(10.1, 9)
  })
})

describe('formatSongTime', () => {
  it('formats m:ss.s', () => {
    expect(formatSongTime(0)).toBe('0:00.0')
    expect(formatSongTime(7.25)).toBe('0:07.3')
    expect(formatSongTime(83.04)).toBe('1:23.0')
    expect(formatSongTime(59.97)).toBe('1:00.0')
  })
})

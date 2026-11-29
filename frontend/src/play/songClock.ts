// Song time from the coach video. The play page sets the anchor on every coach-video frame
// (requestVideoFrameCallback: that frame's mediaTime and when it is displayed), and converts
// each player frame's camera-arrival time (performance.now() ms) to song seconds through it.
// Never frame counts. Pure TypeScript so it is unit tested in Node.

export interface ClockAnchor {
  /** Song seconds (video media time) of the anchoring coach frame. */
  mediaTime: number
  /** performance.now() ms at which that frame is shown. */
  perfMs: number
  /** Playback rate (1 in play). */
  rate: number
}

export class SongClock {
  private anchor: ClockAnchor | null = null

  /** Anchor on a coach frame. Called from the coach video's frame callback. */
  set(mediaTime: number, perfMs: number, rate = 1): void {
    this.anchor = { mediaTime, perfMs, rate }
  }

  /** No valid anchor (paused, stalled, not started): conversions return null until the next set(). */
  clear(): void {
    this.anchor = null
  }

  get ready(): boolean {
    return this.anchor !== null
  }

  get current(): ClockAnchor | null {
    return this.anchor
  }

  /** Song seconds at performance.now() time perfMs, extrapolated from the anchor. */
  songTime(perfMs: number): number | null {
    const a = this.anchor
    return a ? a.mediaTime + ((perfMs - a.perfMs) / 1000) * a.rate : null
  }
}

/** m:ss.s for results lists. */
export function formatSongTime(t: number): string {
  const tenths = Math.round(t * 10)
  const m = Math.floor(tenths / 600)
  const s = (tenths - m * 600) / 10
  return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`
}

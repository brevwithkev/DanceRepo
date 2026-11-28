// Pure helpers for the live pose loop. No DOM or MediaPipe code, so they are unit tested in Node.
// All times here are performance.now() milliseconds.

/** MediaPipe landmark indices used by the page. */
export const LEFT_ANKLE = 27
export const RIGHT_ANKLE = 28
export const NUM_LANDMARKS = 33

/**
 * Produces strictly increasing timestamps for detectForVideo. MediaPipe throws if a
 * timestamp is not greater than the previous one, which can happen if two frames are
 * processed within the same performance.now() tick or the clock is coarsened.
 */
export class MonotonicTimestamp {
  private last = -Infinity
  next(nowMs: number): number {
    const ts = nowMs > this.last ? nowMs : this.last + 1
    this.last = ts
    return ts
  }
}

/** Counts events (pose results) in a sliding window to report a per-second rate. */
export class RateMeter {
  private times: number[] = []
  private readonly windowMs: number
  constructor(windowMs = 1000) {
    this.windowMs = windowMs
  }

  add(tMs: number): void {
    this.times.push(tMs)
    this.prune(tMs)
  }

  /** Events per second over the window ending at nowMs. */
  rate(nowMs: number): number {
    this.prune(nowMs)
    return (this.times.length * 1000) / this.windowMs
  }

  private prune(nowMs: number): void {
    const cutoff = nowMs - this.windowMs
    let i = 0
    while (i < this.times.length && this.times[i] <= cutoff) i++
    if (i > 0) this.times.splice(0, i)
  }
}

/** Exponential moving average, used to smooth the displayed inference time. */
export class Ema {
  value: number | null = null
  private readonly alpha: number
  constructor(alpha = 0.1) {
    this.alpha = alpha
  }
  add(x: number): number {
    this.value = this.value === null ? x : this.value + this.alpha * (x - this.value)
    return this.value
  }
}

export type VisibilityColor = 'green' | 'yellow' | 'red'

/** Joint color by visibility: green > 0.7, yellow 0.4-0.7, red < 0.4. */
export function visibilityColor(visibility: number): VisibilityColor {
  if (visibility > 0.7) return 'green'
  if (visibility >= 0.4) return 'yellow'
  return 'red'
}

type HasVisibility = { visibility: number }

/**
 * "Step back" warning: true once either ankle's visibility has stayed below the
 * threshold for longer than holdMs. Resets when both ankles are visible again or when
 * no person is detected (that case shows "Move into frame" instead).
 */
export class StepBackDetector {
  private lowSince: number | null = null
  private readonly threshold: number
  private readonly holdMs: number
  constructor(threshold = 0.5, holdMs = 1000) {
    this.threshold = threshold
    this.holdMs = holdMs
  }

  update(tMs: number, landmarks: readonly HasVisibility[] | null): boolean {
    if (!landmarks || landmarks.length < NUM_LANDMARKS) {
      this.lowSince = null
      return false
    }
    const low =
      landmarks[LEFT_ANKLE].visibility < this.threshold ||
      landmarks[RIGHT_ANKLE].visibility < this.threshold
    if (!low) {
      this.lowSince = null
      return false
    }
    if (this.lowSince === null) this.lowSince = tMs
    return tMs - this.lowSince > this.holdMs
  }
}

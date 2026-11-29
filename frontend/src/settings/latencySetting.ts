// Calibration settings. The backend settings table is the source of truth; localStorage is a
// cache so pages can show/use the last values instantly (and offline). Storage and fetch are
// injected so this is unit tested in Node.
//   latency_ms               player + camera delay, measured from when each click is heard
//   audio_output_latency_ms  audio output latency the browser reported during calibration
import { getSetting, putSetting } from '../api'

export const LATENCY_KEY = 'latency_ms'
export const OUTPUT_LATENCY_KEY = 'audio_output_latency_ms'
export const LATENCY_STORAGE_KEY = 'jd.latency_ms'
export const OUTPUT_LATENCY_STORAGE_KEY = 'jd.audio_output_latency_ms'

type KV = Pick<Storage, 'getItem' | 'setItem'>

export interface Calibration {
  latencyMs: number | null
  audioOutputLatencyMs: number | null
}

function readNumber(storage: KV | undefined, key: string): number | null {
  try {
    const raw = storage?.getItem(key)
    if (raw == null) return null
    const n = Number(raw)
    return Number.isFinite(n) ? n : null
  } catch {
    return null
  }
}

function writeNumber(storage: KV | undefined, key: string, value: number): void {
  try {
    storage?.setItem(key, String(value))
  } catch {
    // Storage unavailable (private mode, quota): the backend still has the value.
  }
}

export function readCachedLatency(storage: KV | undefined): number | null {
  return readNumber(storage, LATENCY_STORAGE_KEY)
}

export function readCachedCalibration(storage: KV | undefined): Calibration {
  return {
    latencyMs: readNumber(storage, LATENCY_STORAGE_KEY),
    audioOutputLatencyMs: readNumber(storage, OUTPUT_LATENCY_STORAGE_KEY),
  }
}

function cache(storage: KV | undefined, c: Calibration): void {
  if (c.latencyMs !== null) writeNumber(storage, LATENCY_STORAGE_KEY, c.latencyMs)
  if (c.audioOutputLatencyMs !== null) writeNumber(storage, OUTPUT_LATENCY_STORAGE_KEY, c.audioOutputLatencyMs)
}

export type LoadedCalibration = Calibration & { source: 'backend' | 'cache' }

/** Reads both values from the backend and refreshes the cache; falls back to the cache if the backend is down. */
export async function loadCalibration(storage: KV | undefined, fetchImpl: typeof fetch = fetch): Promise<LoadedCalibration> {
  try {
    const [latencyMs, audioOutputLatencyMs] = await Promise.all([
      getSetting<number>(LATENCY_KEY, fetchImpl),
      getSetting<number>(OUTPUT_LATENCY_KEY, fetchImpl),
    ])
    const c = { latencyMs, audioOutputLatencyMs }
    cache(storage, c)
    return { ...c, source: 'backend' }
  } catch {
    return { ...readCachedCalibration(storage), source: 'cache' }
  }
}

/**
 * Saves both values to the backend first (source of truth), then caches what the backend
 * stored. Nothing is cached unless both saves succeed.
 */
export async function saveCalibration(
  storage: KV | undefined,
  latencyMs: number,
  audioOutputLatencyMs: number,
  fetchImpl: typeof fetch = fetch,
): Promise<{ latencyMs: number; audioOutputLatencyMs: number }> {
  const [l, o] = await Promise.all([
    putSetting<number>(LATENCY_KEY, Math.round(latencyMs), fetchImpl),
    putSetting<number>(OUTPUT_LATENCY_KEY, Math.round(audioOutputLatencyMs), fetchImpl),
  ])
  const stored = { latencyMs: l, audioOutputLatencyMs: o }
  cache(storage, stored)
  return stored
}

/**
 * Saves only latency_ms (the results screen's "Use this as my latency"), backend first, then
 * caches what the backend stored. The audio output latency is left as calibrated.
 */
export async function saveLatency(storage: KV | undefined, latencyMs: number, fetchImpl: typeof fetch = fetch): Promise<number> {
  const stored = await putSetting<number>(LATENCY_KEY, Math.round(latencyMs), fetchImpl)
  writeNumber(storage, LATENCY_STORAGE_KEY, stored)
  return stored
}

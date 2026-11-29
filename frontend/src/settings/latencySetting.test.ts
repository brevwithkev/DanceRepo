import { describe, expect, it } from 'vitest'
import {
  LATENCY_STORAGE_KEY,
  OUTPUT_LATENCY_STORAGE_KEY,
  loadCalibration,
  readCachedCalibration,
  readCachedLatency,
  saveCalibration,
  saveLatency,
} from './latencySetting'

function memoryStorage(init: Record<string, string> = {}) {
  const data = new Map(Object.entries(init))
  return {
    data,
    getItem: (k: string) => data.get(k) ?? null,
    setItem: (k: string, v: string) => void data.set(k, v),
  }
}

type Call = { url: string; init?: RequestInit }

function fakeFetch(respond: (call: Call) => Response) {
  const calls: Call[] = []
  const impl = (async (url: string, init?: RequestInit) => {
    const call = { url, init }
    calls.push(call)
    return respond(call)
  }) as unknown as typeof fetch
  return { impl, calls }
}

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status })
const keyOf = (url: string) => url.split('/').pop()!
const echoPut = (c: Call) => json({ key: keyOf(c.url), value: JSON.parse(String(c.init!.body)).value })

describe('saveCalibration', () => {
  it('PUTs latency_ms and audio_output_latency_ms (rounded) and caches what the backend stored', async () => {
    const storage = memoryStorage()
    const f = fakeFetch(echoPut)
    await expect(saveCalibration(storage, 212.6, 41.4, f.impl)).resolves.toEqual({
      latencyMs: 213,
      audioOutputLatencyMs: 41,
    })
    const puts = Object.fromEntries(f.calls.map((c) => [c.url, [c.init?.method, JSON.parse(String(c.init!.body))]]))
    expect(puts).toEqual({
      '/api/settings/latency_ms': ['PUT', { value: 213 }],
      '/api/settings/audio_output_latency_ms': ['PUT', { value: 41 }],
    })
    expect(storage.data.get(LATENCY_STORAGE_KEY)).toBe('213')
    expect(storage.data.get(OUTPUT_LATENCY_STORAGE_KEY)).toBe('41')
  })

  it('caches nothing when either save is rejected', async () => {
    const storage = memoryStorage()
    const f = fakeFetch((c) => (keyOf(c.url) === 'latency_ms' ? json({ detail: 'bad' }, 422) : echoPut(c)))
    await expect(saveCalibration(storage, 9999, 40, f.impl)).rejects.toThrow('HTTP 422')
    expect(storage.data.size).toBe(0)
  })
})

describe('loadCalibration', () => {
  it('prefers the backend and refreshes a stale cache', async () => {
    const storage = memoryStorage({ [LATENCY_STORAGE_KEY]: '50', [OUTPUT_LATENCY_STORAGE_KEY]: '5' })
    const values: Record<string, number> = { latency_ms: 180, audio_output_latency_ms: 42 }
    const f = fakeFetch((c) => json({ key: keyOf(c.url), value: values[keyOf(c.url)] }))
    await expect(loadCalibration(storage, f.impl)).resolves.toEqual({
      latencyMs: 180,
      audioOutputLatencyMs: 42,
      source: 'backend',
    })
    expect(f.calls.map((c) => c.url).sort()).toEqual(['/api/settings/audio_output_latency_ms', '/api/settings/latency_ms'])
    expect(readCachedCalibration(storage)).toEqual({ latencyMs: 180, audioOutputLatencyMs: 42 })
  })

  it('returns null for values the backend has never saved (404)', async () => {
    const f = fakeFetch(() => json({ detail: 'not set' }, 404))
    await expect(loadCalibration(memoryStorage(), f.impl)).resolves.toEqual({
      latencyMs: null,
      audioOutputLatencyMs: null,
      source: 'backend',
    })
  })

  it('falls back to the cache when the backend is down', async () => {
    const storage = memoryStorage({ [LATENCY_STORAGE_KEY]: '140', [OUTPUT_LATENCY_STORAGE_KEY]: '30' })
    const f = fakeFetch(() => new Response('', { status: 502 }))
    await expect(loadCalibration(storage, f.impl)).resolves.toEqual({
      latencyMs: 140,
      audioOutputLatencyMs: 30,
      source: 'cache',
    })
  })
})

describe('readCachedLatency', () => {
  it('ignores garbage and missing storage', () => {
    expect(readCachedLatency(memoryStorage({ [LATENCY_STORAGE_KEY]: 'abc' }))).toBeNull()
    expect(readCachedLatency(undefined)).toBeNull()
  })
})

describe('saveLatency', () => {
  it('PUTs only latency_ms (rounded) and caches it; the audio output latency is untouched', async () => {
    const storage = memoryStorage({ [OUTPUT_LATENCY_STORAGE_KEY]: '41' })
    const f = fakeFetch(echoPut)
    await expect(saveLatency(storage, 287.4, f.impl)).resolves.toBe(287)
    expect(f.calls.map((c) => [c.url, c.init?.method, JSON.parse(String(c.init!.body))])).toEqual([
      ['/api/settings/latency_ms', 'PUT', { value: 287 }],
    ])
    expect(storage.data.get(LATENCY_STORAGE_KEY)).toBe('287')
    expect(storage.data.get(OUTPUT_LATENCY_STORAGE_KEY)).toBe('41')
  })

  it('caches nothing when the backend rejects it', async () => {
    const storage = memoryStorage({ [LATENCY_STORAGE_KEY]: '200' })
    const f = fakeFetch(() => json({ detail: 'bad' }, 422))
    await expect(saveLatency(storage, 5000, f.impl)).rejects.toThrow()
    expect(storage.data.get(LATENCY_STORAGE_KEY)).toBe('200')
  })
})

import { describe, expect, it } from 'vitest'
import { apiUrl, fetchHealth } from './api'

describe('apiUrl', () => {
  it('prefixes paths with /api', () => {
    expect(apiUrl('health')).toBe('/api/health')
    expect(apiUrl('/songs/1/map')).toBe('/api/songs/1/map')
  })
})

describe('fetchHealth', () => {
  it('calls /api/health and returns the body', async () => {
    let called = ''
    const fakeFetch = (async (url: string) => {
      called = url
      return new Response(JSON.stringify({ ok: true }), { status: 200 })
    }) as unknown as typeof fetch
    await expect(fetchHealth(fakeFetch)).resolves.toEqual({ ok: true })
    expect(called).toBe('/api/health')
  })

  it('throws on a non-2xx response', async () => {
    const fakeFetch = (async () => new Response('', { status: 502 })) as unknown as typeof fetch
    await expect(fetchHealth(fakeFetch)).rejects.toThrow('HTTP 502')
  })
})

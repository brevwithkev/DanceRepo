import { describe, expect, it } from 'vitest'
import { apiUrl, fetchHealth, fetchSongMap, savePlay, songVideoUrl } from './api'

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

describe('fetchSongMap', () => {
  const map = { schema_version: 1, song_id: 's', frames: [], moves: [{ id: 0, start: 1, end: 2 }] }
  const fetchWith = (status: number, body: unknown) => {
    const urls: string[] = []
    const impl = (async (url: string) => {
      urls.push(url)
      return new Response(JSON.stringify(body), { status })
    }) as unknown as typeof fetch
    return { impl, urls }
  }

  it('GETs /api/songs/:id/map', async () => {
    const f = fetchWith(200, map)
    await expect(fetchSongMap('good-feeling', f.impl)).resolves.toEqual(map)
    expect(f.urls).toEqual(['/api/songs/good-feeling/map'])
    expect(songVideoUrl('good-feeling')).toBe('/api/songs/good-feeling/video')
  })

  it('rejects a missing map, an unknown schema_version and a map without moves', async () => {
    await expect(fetchSongMap('x', fetchWith(404, {}).impl)).rejects.toThrow(/No map/)
    await expect(fetchSongMap('x', fetchWith(200, { ...map, schema_version: 2 }).impl)).rejects.toThrow(/schema_version 2/)
    await expect(fetchSongMap('x', fetchWith(200, { ...map, moves: [] }).impl)).rejects.toThrow(/no frames or moves/)
  })
})

describe('savePlay', () => {
  it('POSTs the results JSON to /api/plays and returns the stored file name', async () => {
    const calls: [string, RequestInit | undefined][] = []
    const impl = (async (url: string, init?: RequestInit) => {
      calls.push([url, init])
      return new Response(JSON.stringify({ file: 'x-20261128-120000.json' }), { status: 201 })
    }) as unknown as typeof fetch
    await expect(savePlay({ song_id: 'x' }, impl)).resolves.toBe('x-20261128-120000.json')
    expect(calls[0][0]).toBe('/api/plays')
    expect(calls[0][1]?.method).toBe('POST')
    expect(JSON.parse(String(calls[0][1]?.body))).toEqual({ song_id: 'x' })
  })

  it('throws on an HTTP error', async () => {
    const impl = (async () => new Response('{}', { status: 422 })) as unknown as typeof fetch
    await expect(savePlay({ song_id: 'x' }, impl)).rejects.toThrow(/422/)
  })
})

// All backend routes live under /api. In dev, Vite proxies /api to http://localhost:8000.
export const API_BASE = '/api'

export function apiUrl(path: string): string {
  const clean = path.replace(/^\/+/, '')
  return `${API_BASE}/${clean}`
}

export type Health = { ok: boolean }

export async function fetchHealth(fetchImpl: typeof fetch = fetch): Promise<Health> {
  const res = await fetchImpl(apiUrl('health'))
  if (!res.ok) throw new Error(`health check failed: HTTP ${res.status}`)
  return (await res.json()) as Health
}

/** GET /api/settings/:key. Returns null if the setting has never been saved. */
export async function getSetting<T>(key: string, fetchImpl: typeof fetch = fetch): Promise<T | null> {
  const res = await fetchImpl(apiUrl(`settings/${key}`))
  if (res.status === 404) return null
  if (!res.ok) throw new Error(`GET setting ${key} failed: HTTP ${res.status}`)
  return ((await res.json()) as { value: T }).value
}

/** PUT /api/settings/:key. Returns the value as stored by the backend. */
export async function putSetting<T>(key: string, value: T, fetchImpl: typeof fetch = fetch): Promise<T> {
  const res = await fetchImpl(apiUrl(`settings/${key}`), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ value }),
  })
  if (!res.ok) throw new Error(`PUT setting ${key} failed: HTTP ${res.status}`)
  return ((await res.json()) as { value: T }).value
}

/** A song map as the mapper writes it (schema_version 1). Only the fields the frontend uses. */
export interface SongMap {
  schema_version: number
  song_id: string
  title: string
  artist: string | null
  duration_s: number
  mirrored: boolean
  frames: { t: number; world: number[][]; vis: number[] }[]
  moves: { id: number; start: number; end: number; excluded?: boolean }[]
}

export const SUPPORTED_MAP_SCHEMA = 1

export const songMapUrl = (songId: string) => apiUrl(`songs/${encodeURIComponent(songId)}/map`)
export const songVideoUrl = (songId: string) => apiUrl(`songs/${encodeURIComponent(songId)}/video`)

/** GET /api/songs/:id/map. Throws on HTTP errors and on a schema_version this code doesn't know. */
export async function fetchSongMap(songId: string, fetchImpl: typeof fetch = fetch): Promise<SongMap> {
  const res = await fetchImpl(songMapUrl(songId))
  if (res.status === 404) throw new Error(`No map for song "${songId}". Build it with mapper.build first.`)
  if (!res.ok) throw new Error(`GET map failed: HTTP ${res.status}`)
  const map = (await res.json()) as SongMap
  if (map.schema_version !== SUPPORTED_MAP_SCHEMA)
    throw new Error(`Map schema_version ${map.schema_version} is not supported (expected ${SUPPORTED_MAP_SCHEMA})`)
  if (!Array.isArray(map.frames) || !Array.isArray(map.moves) || map.moves.length === 0) throw new Error('Map has no frames or moves')
  return map
}

/** POST /api/plays: stores a play's results JSON in data/plays/. Returns the stored file name. */
export async function savePlay(save: { song_id: string }, fetchImpl: typeof fetch = fetch): Promise<string> {
  const res = await fetchImpl(apiUrl('plays'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(save),
  })
  if (!res.ok) throw new Error(`POST play failed: HTTP ${res.status}`)
  return ((await res.json()) as { file: string }).file
}

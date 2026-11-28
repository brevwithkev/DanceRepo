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

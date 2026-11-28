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

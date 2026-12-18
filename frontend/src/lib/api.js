export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

async function request(path, options = {}, { retries = 0, timeoutMs = 60000 } = {}) {
  for (let attempt = 0; ; attempt++) {
    const ctrl = new AbortController()
    const t = setTimeout(() => ctrl.abort(), timeoutMs)
    try {
      const res = await fetch(`${API_URL}${path}`, { ...options, signal: ctrl.signal })
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        const err = new Error(body.detail || `Request failed (${res.status})`)
        err.status = res.status
        err.errors = body.errors || []
        throw err
      }
      return body
    } catch (e) {
      if (e.status || attempt >= retries) throw e
      await new Promise((r) => setTimeout(r, 2500))
    } finally {
      clearTimeout(t)
    }
  }
}

// Free-tier backends sleep when idle; retry a few times while it wakes up.
export const getOptions = () => request('/options', {}, { retries: 4 })
export const getHealth = () => request('/health', {}, { timeoutMs: 8000 })
export const predict = (payload) =>
  request('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }, { retries: 1 })

let analyticsCache
export async function getAnalytics() {
  if (!analyticsCache) {
    analyticsCache = fetch('/analytics.json').then((r) => {
      if (!r.ok) throw new Error('Could not load analytics')
      return r.json()
    })
  }
  return analyticsCache
}

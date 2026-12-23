/**
 * The traces of the questions asked from this browser. The API lists traces only by id,
 * so nobody can read what other visitors asked.
 */
const KEY = 'laboral.traces'
const MAX = 50

export function myTraceIds(): string[] {
  try {
    const ids: unknown = JSON.parse(localStorage.getItem(KEY) ?? '[]')
    return Array.isArray(ids) ? ids.filter((id): id is string => typeof id === 'string') : []
  } catch {
    return []
  }
}

export function rememberTrace(id: string): void {
  const ids = [id, ...myTraceIds().filter((x) => x !== id)].slice(0, MAX)
  try {
    localStorage.setItem(KEY, JSON.stringify(ids))
  } catch {
    // storage full or blocked: the trace is still on the server, just not listed here
  }
}

export function forgetTraces(): void {
  try {
    localStorage.removeItem(KEY)
  } catch {
    // nothing to forget
  }
}

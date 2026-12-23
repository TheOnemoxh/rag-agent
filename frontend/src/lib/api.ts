import { createSseParser } from './sse'

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function errorFrom(res: Response): Promise<ApiError> {
  let message = res.statusText || `HTTP ${res.status}`
  try {
    const body = (await res.json()) as { detail?: unknown }
    if (typeof body.detail === 'string') message = body.detail
  } catch {
    // not JSON; keep the status text
  }
  return new ApiError(res.status, message)
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, { signal, headers: { Accept: 'application/json' } })
  if (!res.ok) throw await errorFrom(res)
  return (await res.json()) as T
}

export interface ChatEvent {
  type: string
  data: Record<string, unknown>
}

/** POST a question and yield the agent's events as the server streams them. */
export async function* streamChat(
  question: string,
  conversationId: string | null,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    signal,
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ question, conversation_id: conversationId }),
  })
  if (!res.ok || !res.body) throw await errorFrom(res)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  const parse = createSseParser()
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    for (const e of parse(decoder.decode(value, { stream: true }))) {
      let data: Record<string, unknown>
      try {
        data = JSON.parse(e.data) as Record<string, unknown>
      } catch {
        continue // a garbled event is skipped; the missing "done" is reported by the caller
      }
      yield { type: e.event, data }
    }
  }
}

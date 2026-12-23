import { useCallback, useRef, useState } from 'react'
import { ApiError, streamChat, type ChatEvent } from './api'
import { rememberTrace } from './myTraces'
import type { ArticleRef, RunStats, ToolStep, Turn } from './types'

function newTurn(question: string): Turn {
  return {
    question,
    answer: '',
    tools: [],
    sources: [],
    invalid: [],
    error: null,
    stats: null,
    streaming: true,
    budgetExhausted: false,
  }
}

/** Apply one streamed agent event to the turn being written. Pure, so it is easy to test. */
export function reduceTurn(turn: Turn, event: ChatEvent): Turn {
  const d = event.data
  switch (event.type) {
    case 'meta':
      return { ...turn, budgetExhausted: Boolean(d.budget_exhausted) }
    case 'step':
      // A new model step after tool calls starts a fresh paragraph.
      return turn.answer && !turn.answer.endsWith('\n\n') ? { ...turn, answer: `${turn.answer}\n\n` } : turn
    case 'token':
      return { ...turn, answer: turn.answer + String(d.text ?? '') }
    case 'tool_call': {
      const step: ToolStep = {
        id: String(d.id),
        name: String(d.name),
        arguments: (d.arguments as Record<string, unknown>) ?? {},
        done: false,
      }
      return { ...turn, tools: [...turn.tools, step] }
    }
    case 'tool_result':
      return {
        ...turn,
        tools: turn.tools.map((t) =>
          t.id === d.id
            ? { ...t, done: true, is_error: Boolean(d.is_error), data: d.data as Record<string, unknown> }
            : t,
        ),
      }
    case 'citations':
      return {
        ...turn,
        sources: (d.sources as ArticleRef[]) ?? [],
        invalid: (d.invalid as string[]) ?? [],
      }
    case 'error':
      return { ...turn, error: String(d.message ?? 'Error desconocido') }
    case 'done':
      return { ...turn, stats: d as unknown as RunStats, streaming: false }
    default:
      return turn
  }
}

/** What to tell the person when the request itself failed. */
export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    switch (err.status) {
      case 429:
        return 'Llegaste al límite de preguntas por ahora. Intenta de nuevo en un minuto.'
      case 409:
        return 'Esta conversación llegó a su máximo de preguntas. Empieza una nueva.'
      case 404:
        return 'La conversación anterior ya no existe. Empieza una nueva.'
      case 413:
        return 'La pregunta es demasiado larga. Resúmela un poco.'
      case 422:
        return 'Escribe una pregunta un poco más larga.'
      case 503:
        return 'El asistente está atendiendo otras preguntas. Intenta de nuevo en unos segundos.'
    }
  }
  return err instanceof TypeError || !(err instanceof Error)
    ? 'No se pudo conectar con el servidor.'
    : err.message
}

export function useChat() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const abort = useRef<AbortController | null>(null)

  const update = (fn: (t: Turn) => Turn) =>
    setTurns((all) => [...all.slice(0, -1), fn(all[all.length - 1])])

  const ask = useCallback(
    async (question: string) => {
      const controller = new AbortController()
      abort.current = controller
      setBusy(true)
      setTurns((all) => [...all, newTurn(question)])
      let sawDone = false
      try {
        for await (const event of streamChat(question, conversationId, controller.signal)) {
          if (event.type === 'meta') {
            setConversationId(String(event.data.conversation_id))
            rememberTrace(String(event.data.trace_id))
          }
          if (event.type === 'done') {
            sawDone = true
            // A new conversation whose first answer failed was never stored.
            if (event.data.status === 'error' && conversationId == null) setConversationId(null)
          }
          update((t) => reduceTurn(t, event))
        }
        if (!sawDone && !controller.signal.aborted) {
          update((t) => ({
            ...t,
            error: t.error ?? 'La respuesta se cortó antes de terminar. Intenta de nuevo.',
          }))
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          if (err instanceof ApiError && err.status === 404) setConversationId(null)
          update((t) => ({ ...t, error: errorMessage(err) }))
        }
      } finally {
        update((t) => ({ ...t, streaming: false }))
        setBusy(false)
        abort.current = null
      }
    },
    [conversationId],
  )

  const stop = useCallback(() => abort.current?.abort(), [])

  const reset = useCallback(() => {
    abort.current?.abort()
    setTurns([])
    setConversationId(null)
  }, [])

  return { turns, busy, ask, stop, reset }
}

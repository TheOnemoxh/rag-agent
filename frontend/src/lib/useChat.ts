import { useCallback, useRef, useState } from 'react'
import { ApiError, streamChat, type ChatEvent } from './api'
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
      try {
        for await (const event of streamChat(question, conversationId, controller.signal)) {
          if (event.type === 'meta') setConversationId(String(event.data.conversation_id))
          update((t) => reduceTurn(t, event))
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          const message =
            err instanceof ApiError && err.status === 429
              ? 'Llegaste al límite de preguntas por ahora. Intenta de nuevo en un minuto.'
              : err instanceof ApiError && err.status === 409
                ? 'Esta conversación llegó a su máximo de preguntas. Empieza una nueva.'
                : err instanceof Error
                  ? err.message
                  : 'No se pudo conectar con el servidor.'
          update((t) => ({ ...t, error: message }))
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

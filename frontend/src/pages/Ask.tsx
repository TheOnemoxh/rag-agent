import clsx from 'clsx'
import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { Link } from 'react-router'
import { Answer } from '../components/Answer'
import { ArticlePanel } from '../components/ArticlePanel'
import { ToolTrace } from '../components/ToolTrace'
import { formatMs, formatUsd } from '../lib/format'
import { useMeta } from '../lib/hooks'
import type { Turn } from '../lib/types'
import { useChat } from '../lib/useChat'

export const EXAMPLES = [
  '¿Cuánto puede durar el periodo de prueba en un contrato a término fijo de seis meses?',
  'Gano $2.000.000 y trabajé del 1 de febrero de 2025 al 15 de diciembre de 2026. ¿Cuánto me deben de liquidación?',
  'Me despidieron sin justa causa tras 3 años con contrato indefinido y salario de $3.500.000. ¿Cuánto es la indemnización?',
  '¿Cuántos días de vacaciones me corresponden por año trabajado?',
]

const LAWS: Record<string, string> = {
  CST: 'del Código Sustantivo del Trabajo',
  L2466_2025: 'de la Ley 2466 de 2025',
}

function TurnView({ turn, onOpen, last }: { turn: Turn; onOpen: (l: string) => void; last: boolean }) {
  const verified = useMemo(
    () => (turn.streaming ? null : new Set(turn.sources.map((s) => s.id))),
    [turn.streaming, turn.sources],
  )
  const ref = useRef<HTMLElement>(null)
  useEffect(() => {
    if (last) ref.current?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }, [last])

  return (
    <section ref={ref} className="scroll-mt-6 space-y-4 border-b border-rule pb-8 last:border-b-0">
      <h2 className="text-[17px] leading-snug font-semibold text-ink">{turn.question}</h2>
      {turn.budgetExhausted && (
        <p className="rounded-md bg-marker-soft px-3 py-2 text-sm text-ink">
          Se agotó el presupuesto diario del modelo. Esta respuesta muestra solo los artículos más relevantes, sin redacción.
        </p>
      )}
      <ToolTrace steps={turn.tools} onOpen={onOpen} />
      {(turn.answer || (turn.streaming && !turn.tools.length)) && (
        <Answer text={turn.answer} streaming={turn.streaming} verified={verified} onOpen={onOpen} />
      )}
      {turn.invalid.length > 0 && (
        <p className="text-sm text-warn">
          {turn.invalid.length === 1 ? 'Se descartó 1 cita' : `Se descartaron ${turn.invalid.length} citas`} que el modelo no
          consultó.
        </p>
      )}
      {turn.error && (
        <p role="alert" className="rounded-md border border-warn/30 bg-warn/5 px-3 py-2 text-sm text-warn">
          {turn.error}
        </p>
      )}
      {typeof turn.stats?.input_tokens === 'number' && (
        <p className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-faint">
          <span>{formatMs(turn.stats.latency_ms)}</span>
          <span>
            {turn.stats.input_tokens.toLocaleString('es-CO')} tokens de entrada,{' '}
            {turn.stats.output_tokens.toLocaleString('es-CO')} de salida
          </span>
          <span>{formatUsd(turn.stats.cost_usd)}</span>
          {turn.stats.trace_id && (
            <Link to={`/trazas?id=${turn.stats.trace_id}`} className="text-navy underline underline-offset-2">
              Ver traza
            </Link>
          )}
        </p>
      )}
    </section>
  )
}

export function Ask() {
  const meta = useMeta()
  const { turns, busy, ask, stop, reset } = useChat()
  const [draft, setDraft] = useState('')
  const [selected, setSelected] = useState<string | null>(null)
  const max = meta.data?.limits.max_question_chars ?? 1000
  const lastSources = turns.findLast((t) => !t.streaming)?.sources ?? []

  const submit = (question: string) => {
    const q = question.trim()
    if (q.length < 2 || q.length > max || busy) return
    setDraft('')
    void ask(q)
  }
  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    submit(draft)
  }
  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit(draft)
    }
  }

  const corpus = meta.data?.corpus ?? {}

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_22rem] xl:grid-cols-[minmax(0,1fr)_26rem]">
      <div className="flex min-h-[70vh] max-w-3xl flex-col">
        {turns.length === 0 ? (
          <div className="flex flex-1 flex-col justify-center gap-6 py-6">
            <div className="space-y-3">
              <h1 className="font-serif text-3xl leading-tight font-semibold text-navy sm:text-4xl">
                Pregunta lo que necesites saber sobre tu contrato de trabajo.
              </h1>
              <p className="max-w-2xl text-muted">
                Respuestas con la ley colombiana a la vista: cada afirmación cita el artículo exacto y las liquidaciones se
                calculan con las fórmulas del Código.
              </p>
            </div>
            <ul className="divide-y divide-rule border-y border-rule">
              {EXAMPLES.map((q) => (
                <li key={q}>
                  <button
                    type="button"
                    onClick={() => submit(q)}
                    className="w-full py-3 text-left font-serif text-[16px] text-ink transition-colors hover:text-navy"
                  >
                    {q}
                  </button>
                </li>
              ))}
            </ul>
            {Object.keys(corpus).length > 0 && (
              <p className="text-sm text-faint">
                Consulta{' '}
                {Object.entries(corpus)
                  .map(([code, n]) => `${n.toLocaleString('es-CO')} artículos ${LAWS[code] ?? code}`)
                  .join(', ')}
                .
              </p>
            )}
            <p className="text-sm text-faint">
              No escribas nombres, cédulas ni datos de tu empleador: las preguntas se guardan{' '}
              {meta.data?.limits.retention_days ?? 30} días para medir calidad y costo, y luego se borran.
            </p>
          </div>
        ) : (
          <div className="flex-1 space-y-8 pb-6">
            {turns.map((t, i) => (
              <TurnView key={i} turn={t} onOpen={setSelected} last={i === turns.length - 1} />
            ))}
          </div>
        )}

        <form onSubmit={onSubmit} className="sticky bottom-0 -mx-1 bg-paper/95 px-1 pt-2 pb-4 backdrop-blur">
          <label htmlFor="question" className="sr-only">
            Tu pregunta
          </label>
          <div className="rounded-lg border border-rule bg-sheet focus-within:border-navy">
            <textarea
              id="question"
              rows={2}
              value={draft}
              maxLength={max}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onKeyDown}
              placeholder={turns.length ? 'Haz otra pregunta sobre el mismo caso…' : 'Escribe tu pregunta…'}
              className="block w-full resize-none rounded-t-lg bg-transparent px-3.5 pt-3 text-[16px] outline-none placeholder:text-faint"
            />
            <div className="flex items-center justify-between gap-3 px-3 pb-2.5">
              <span className={clsx('text-xs', draft.length > max * 0.9 ? 'text-warn' : 'text-faint')}>
                {draft.length > 0 ? `${draft.length} / ${max}` : 'Enter para enviar, Shift+Enter para otra línea'}
              </span>
              <div className="flex gap-2">
                {turns.length > 0 && !busy && (
                  <button
                    type="button"
                    onClick={() => {
                      reset()
                      setSelected(null)
                    }}
                    className="rounded-md px-3 py-1.5 text-sm text-muted hover:bg-navy-soft hover:text-navy"
                  >
                    Nueva conversación
                  </button>
                )}
                {busy ? (
                  <button type="button" onClick={stop} className="rounded-md border border-rule px-3.5 py-1.5 text-sm font-medium">
                    Detener
                  </button>
                ) : (
                  <button
                    type="submit"
                    disabled={draft.trim().length < 2}
                    className="rounded-md bg-navy px-3.5 py-1.5 text-sm font-medium text-white disabled:opacity-40"
                  >
                    Preguntar
                  </button>
                )}
              </div>
            </div>
          </div>
        </form>
      </div>

      <aside
        className={clsx(
          'lg:sticky lg:top-6 lg:block lg:max-h-[calc(100vh-3rem)] lg:self-start lg:overflow-y-auto',
          'lg:rounded-none lg:border-0 lg:border-l lg:border-rule lg:bg-transparent lg:p-0 lg:pl-6 lg:shadow-none',
          selected
            ? 'fixed inset-x-0 bottom-0 z-20 max-h-[75vh] overflow-y-auto rounded-t-xl border-t border-rule bg-sheet p-5 shadow-[0_-8px_24px_rgb(23_32_43/0.12)]'
            : 'hidden',
        )}
      >
        <ArticlePanel selected={selected} sources={lastSources} onOpen={setSelected} />
      </aside>
    </div>
  )
}

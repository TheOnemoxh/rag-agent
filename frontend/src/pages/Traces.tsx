import clsx from 'clsx'
import { useMemo, useState } from 'react'
import { useSearchParams } from 'react-router'
import { Answer } from '../components/Answer'
import { ArticlePanel } from '../components/ArticlePanel'
import { articleName, formatDate, formatMs, formatUsd } from '../lib/format'
import { useTrace, useTraces } from '../lib/hooks'

const STATUS: Record<string, { label: string; tone: string }> = {
  ok: { label: 'Respondida', tone: 'text-ok' },
  error: { label: 'Error', tone: 'text-warn' },
  refused: { label: 'Declinada', tone: 'text-warn' },
  budget: { label: 'Sin modelo (presupuesto)', tone: 'text-muted' },
  truncated: { label: 'Cortada', tone: 'text-warn' },
  cancelled: { label: 'Cancelada', tone: 'text-muted' },
}

function TraceDetailView({ id }: { id: string }) {
  const trace = useTrace(id)
  const [article, setArticle] = useState<string | null>(null)
  const verified = useMemo(() => new Set(trace.data?.citations ?? []), [trace.data])
  if (trace.isPending) return <p className="text-sm text-muted">Cargando la traza…</p>
  if (trace.isError) return <p className="text-sm text-warn">No se encontró esta traza.</p>
  const t = trace.data
  return (
    <div className="space-y-4">
      <h2 className="text-lg font-semibold">{t.question}</h2>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
        <dt className="text-muted">Modelo</dt>
        <dd>
          {t.provider} {t.model}
        </dd>
        <dt className="text-muted">Latencia</dt>
        <dd className="tabular-nums">{formatMs(t.latency_ms)}</dd>
        <dt className="text-muted">Tokens</dt>
        <dd className="tabular-nums">
          {t.input_tokens.toLocaleString('es-CO')} / {t.output_tokens.toLocaleString('es-CO')}
        </dd>
        <dt className="text-muted">Costo</dt>
        <dd className="tabular-nums">{formatUsd(t.cost_usd)}</dd>
      </dl>
      <ol className="space-y-2 border-l-2 border-navy-soft pl-4 text-sm">
        {t.steps
          .filter((s) => s.type === 'tool')
          .map((s, i) => (
            <li key={i}>
              <p className={clsx('font-medium', s.is_error && 'text-warn')}>
                Paso {s.step}: {s.name} <span className="font-normal text-faint">{s.ms != null && formatMs(s.ms)}</span>
              </p>
              <pre className="mt-1 overflow-x-auto rounded bg-navy-soft/60 px-2 py-1 text-xs">{JSON.stringify(s.arguments)}</pre>
              {s.sources && s.sources.length > 0 && (
                <p className="mt-1 text-xs text-muted">Devolvió {s.sources.map(articleName).join(', ')}</p>
              )}
            </li>
          ))}
      </ol>
      {t.answer ? (
        <Answer text={t.answer} streaming={false} verified={verified} onOpen={setArticle} />
      ) : (
        <p className="text-sm text-muted">Sin respuesta.</p>
      )}
      {article && (
        <div className="border-t border-rule pt-4">
          <ArticlePanel selected={article} sources={[]} onOpen={setArticle} />
        </div>
      )}
    </div>
  )
}

export function Traces() {
  const traces = useTraces()
  const [params, setParams] = useSearchParams()
  const selected = params.get('id')

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_26rem]">
      <div className="space-y-4">
        <div>
          <h1 className="font-serif text-2xl font-semibold text-navy">Trazas</h1>
          <p className="text-sm text-muted">
            Las preguntas que hiciste desde este navegador, con sus pasos, herramientas, tokens y costo. Nadie más
            puede verlas.
          </p>
        </div>
        {traces.isPending && <p className="text-sm text-muted">Cargando…</p>}
        {traces.isError && <p className="text-sm text-warn">No se pudieron cargar las trazas.</p>}
        {traces.data?.traces.length === 0 && (
          <p className="text-sm text-muted">Todavía no has hecho preguntas desde este navegador. Haz la primera desde Preguntar.</p>
        )}
        {traces.data && traces.data.traces.length > 0 && (
          <div className="overflow-x-auto rounded-md border border-rule bg-sheet">
            <table className="w-full text-sm">
              <thead className="border-b border-rule text-left text-muted">
                <tr>
                  <th className="px-3 py-2 font-medium">Pregunta</th>
                  <th className="px-3 py-2 font-medium">Estado</th>
                  <th className="px-3 py-2 font-medium">Citas</th>
                  <th className="px-3 py-2 text-right font-medium">Latencia</th>
                  <th className="px-3 py-2 text-right font-medium">Costo</th>
                </tr>
              </thead>
              <tbody>
                {traces.data.traces.map((t) => (
                  <tr
                    key={t.id}
                    className={clsx('border-b border-rule last:border-0 hover:bg-navy-soft/50', selected === t.id && 'bg-navy-soft')}
                  >
                    <td className="max-w-md px-3 py-2">
                      <button type="button" onClick={() => setParams({ id: t.id })} className="line-clamp-2 text-left hover:text-navy">
                        {t.question}
                      </button>
                      <span className="text-xs text-faint">{formatDate(t.created_at)}</span>
                    </td>
                    <td className={clsx('px-3 py-2 whitespace-nowrap', STATUS[t.status]?.tone)}>{STATUS[t.status]?.label ?? t.status}</td>
                    <td className="px-3 py-2 tabular-nums">{t.citations.length}</td>
                    <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">{formatMs(t.latency_ms)}</td>
                    <td className="px-3 py-2 text-right whitespace-nowrap tabular-nums">{formatUsd(t.cost_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <aside className="lg:sticky lg:top-6 lg:self-start lg:border-l lg:border-rule lg:pl-6">
        {selected ? (
          <TraceDetailView key={selected} id={selected} />
        ) : (
          <p className="text-sm text-muted">Elige una pregunta para ver sus pasos.</p>
        )}
      </aside>
    </div>
  )
}

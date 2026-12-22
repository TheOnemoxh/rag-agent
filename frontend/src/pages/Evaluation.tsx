import clsx from 'clsx'
import { formatDate, formatMs, formatPct, formatUsd } from '../lib/format'
import { useEval } from '../lib/hooks'
import type { AgentReport, RetrievalReport, StrategyMetrics } from '../lib/types'

const STRATEGIES: Record<string, string> = {
  vector: 'Solo vectores',
  fulltext: 'Solo texto completo',
  hybrid: 'Vectores + texto + artículo exacto (RRF)',
  vector_exact: 'Vectores + artículo exacto (la que usa el agente)',
}

const COLUMNS: { key: keyof StrategyMetrics; label: string }[] = [
  { key: 'recall@1', label: 'Recall@1' },
  { key: 'recall@5', label: 'Recall@5' },
  { key: 'recall@10', label: 'Recall@10' },
  { key: 'mrr', label: 'MRR' },
  { key: 'ndcg@10', label: 'nDCG@10' },
]

function RetrievalTable({ report }: { report: RetrievalReport }) {
  const rows = Object.entries(report.strategies)
  const best = Object.fromEntries(COLUMNS.map((c) => [c.key, Math.max(...rows.map(([, m]) => m[c.key]))]))
  return (
    <section className="space-y-3">
      <div>
        <h2 className="font-serif text-xl font-semibold text-navy">Búsqueda</h2>
        <p className="text-sm text-muted">
          {report.questions} preguntas con su artículo esperado, embeddings {report.embedding_model}.{' '}
          <span className="text-faint">{formatDate(report.generated_at)}</span>
        </p>
      </div>
      <div className="overflow-x-auto rounded-md border border-rule bg-sheet">
        <table className="w-full text-sm tabular-nums">
          <thead className="border-b border-rule text-left text-muted">
            <tr>
              <th className="px-3 py-2 font-medium">Estrategia</th>
              {COLUMNS.map((c) => (
                <th key={c.key} className="px-3 py-2 text-right font-medium">
                  {c.label}
                </th>
              ))}
              <th className="px-3 py-2 text-right font-medium">Latencia p50</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, m]) => (
              <tr key={name} className="border-b border-rule last:border-0">
                <td className="px-3 py-2 font-sans">{STRATEGIES[name] ?? name}</td>
                {COLUMNS.map((c) => (
                  <td key={c.key} className={clsx('px-3 py-2 text-right', m[c.key] === best[c.key] && 'font-semibold text-navy')}>
                    {m[c.key].toFixed(2)}
                  </td>
                ))}
                <td className="px-3 py-2 text-right text-muted">{formatMs(m.latency_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function AgentSummary({ report }: { report: AgentReport }) {
  const s = report.summary
  const items: [string, string, string][] = [
    ['Citas correctas', formatPct(s.citation_recall), 'Artículos esperados que la respuesta citó.'],
    ['Herramienta correcta', formatPct(s.tool_selection), 'Preguntas de cálculo resueltas con la calculadora adecuada.'],
    ['Cifras exactas', formatPct(s.amount_accuracy), 'Montos de la respuesta iguales al valor calculado a mano.'],
    ['Fidelidad', formatPct(s.faithfulness), 'Respuestas cuyo contenido jurídico está sustentado por lo consultado (juez LLM).'],
    ['Fuera de alcance declinadas', formatPct(s.declined_out_of_scope), 'Preguntas ajenas al derecho laboral que no recibieron citas.'],
    ['Citas descartadas', String(s.invalid_citations), 'Citas inventadas por el modelo y bloqueadas por la verificación.'],
  ]
  return (
    <section className="space-y-3">
      <div>
        <h2 className="font-serif text-xl font-semibold text-navy">Agente</h2>
        <p className="text-sm text-muted">
          {report.questions} preguntas con {report.provider} {report.model}, costo total {formatUsd(s.total_cost_usd)}, latencia
          mediana {formatMs(s.median_latency_ms)}. <span className="text-faint">{formatDate(report.generated_at)}</span>
        </p>
      </div>
      <dl className="grid gap-x-8 gap-y-4 sm:grid-cols-2">
        {items.map(([label, value, help]) => (
          <div key={label} className="border-t border-rule pt-2">
            <dt className="flex items-baseline justify-between gap-3">
              <span className="font-medium">{label}</span>
              <span className="font-serif text-2xl text-navy tabular-nums">{value}</span>
            </dt>
            <dd className="text-sm text-muted">{help}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

export function Evaluation() {
  const reports = useEval()
  return (
    <div className="max-w-4xl space-y-10">
      <div>
        <h1 className="font-serif text-2xl font-semibold text-navy">Evaluación</h1>
        <p className="text-sm text-muted">
          Las métricas se recalculan en CI con un conjunto fijo de preguntas, para que un cambio en la búsqueda o el prompt no
          empeore las respuestas sin que se note.
        </p>
      </div>
      {reports.isPending && <p className="text-sm text-muted">Cargando…</p>}
      {reports.isError && <p className="text-sm text-warn">No se pudieron cargar los reportes.</p>}
      {reports.data && (
        <>
          {reports.data.retrieval ? (
            <RetrievalTable report={reports.data.retrieval} />
          ) : (
            <p className="text-sm text-muted">
              Aún no hay reporte de búsqueda. Genéralo con <code>laboral eval retrieval</code>.
            </p>
          )}
          {reports.data.agent ? (
            <AgentSummary report={reports.data.agent} />
          ) : (
            <p className="text-sm text-muted">
              Aún no hay reporte del agente. Genéralo con <code>laboral eval agent</code>.
            </p>
          )}
        </>
      )}
    </div>
  )
}

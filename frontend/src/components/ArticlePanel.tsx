import { useArticle } from '../lib/hooks'
import { articleName } from '../lib/format'
import type { ArticleRef } from '../lib/types'

interface Props {
  selected: string | null
  sources: ArticleRef[]
  onOpen: (label: string | null) => void
}

/** The side "file": the full text of the article being read, or the sources of the last answer. */
export function ArticlePanel({ selected, sources, onOpen }: Props) {
  const article = useArticle(selected)

  if (selected) {
    return (
      <article aria-label={articleName(selected)} className="flex flex-col gap-3">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="font-serif text-xl font-semibold text-navy">{articleName(selected)}</h2>
            {article.data?.title && <p className="text-[15px] font-medium">{article.data.title}</p>}
          </div>
          <button
            type="button"
            onClick={() => onOpen(null)}
            className="rounded px-2 py-1 text-sm text-muted hover:bg-navy-soft hover:text-navy"
            aria-label="Cerrar artículo"
          >
            Cerrar
          </button>
        </div>
        {article.isPending && <p className="text-sm text-muted">Cargando el texto…</p>}
        {article.isError && <p className="text-sm text-warn">No se encontró este artículo en el corpus.</p>}
        {article.data && (
          <>
            {article.data.path && <p className="text-xs leading-relaxed text-faint">{article.data.path}</p>}
            {article.data.status === 'derogado' && (
              <p className="rounded bg-warn/10 px-2 py-1 text-sm text-warn">Este artículo está derogado.</p>
            )}
            <div className="space-y-3 font-serif text-[16px] leading-relaxed whitespace-pre-line">{article.data.text}</div>
            {article.data.notes.length > 0 && (
              <details className="text-sm text-muted">
                <summary className="cursor-pointer text-navy">Notas de vigencia ({article.data.notes.length})</summary>
                <ul className="mt-2 space-y-2">
                  {article.data.notes.map((n) => (
                    <li key={n} className="whitespace-pre-line">
                      {n}
                    </li>
                  ))}
                </ul>
              </details>
            )}
            {article.data.url && (
              <a href={article.data.url} target="_blank" rel="noreferrer" className="text-sm text-navy underline underline-offset-2">
                Ver en la Secretaría del Senado
              </a>
            )}
          </>
        )}
      </article>
    )
  }

  if (sources.length) {
    return (
      <section aria-label="Fuentes de la respuesta" className="flex flex-col gap-3">
        <h2 className="font-serif text-lg font-semibold text-navy">Fuentes de la última respuesta</h2>
        <ul className="divide-y divide-rule">
          {sources.map((s) => (
            <li key={s.id}>
              <button type="button" onClick={() => onOpen(s.id)} className="group w-full py-2.5 text-left">
                <span className="cite text-sm font-medium">{articleName(s.id)}</span>
                <span className="mt-1 block text-sm text-muted group-hover:text-ink">{s.title ?? 'Sin título'}</span>
              </button>
            </li>
          ))}
        </ul>
      </section>
    )
  }

  return (
    <section className="flex flex-col gap-2 text-sm text-muted">
      <h2 className="font-serif text-lg font-semibold text-navy">Cómo se verifica cada respuesta</h2>
      <p>
        El asistente solo puede citar artículos que sus herramientas consultaron durante la respuesta. Cada cita marcada se
        abre aquí con el texto completo de la ley.
      </p>
      <p>Las cifras de liquidaciones salen de calculadoras con fórmulas fijas, nunca del modelo.</p>
    </section>
  )
}

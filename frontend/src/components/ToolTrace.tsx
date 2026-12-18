import clsx from 'clsx'
import type { ReactNode } from 'react'
import { articleName, formatCop, formatDays } from '../lib/format'
import type { LawHit, Settlement, Severance, ToolStep } from '../lib/types'

function describe(step: ToolStep): string {
  const a = step.arguments
  switch (step.name) {
    case 'search_law':
      return `Buscó en la ley: «${String(a.query ?? '')}»`
    case 'get_article':
      return `Leyó el ${articleName(`${String(a.law ?? 'CST')}-${String(a.number ?? '').replace(/[\s-]/g, '').toUpperCase()}`).replace(/^Art\./, 'art.')}`
    case 'calculate_settlement':
      return 'Calculó la liquidación'
    case 'calculate_severance':
      return 'Calculó la indemnización por despido sin justa causa'
    case 'count_business_days':
      return 'Contó días hábiles'
    case 'wage_parameters':
      return `Consultó el salario mínimo de ${String(a.year ?? '')}`
    default:
      return step.name
  }
}

function Leader({ label, value, strong }: { label: ReactNode; value: string; strong?: boolean }) {
  return (
    <div className={clsx('flex items-baseline gap-2', strong && 'font-semibold')}>
      <span className="shrink-0">{label}</span>
      <span className="leader h-[1em] flex-1" aria-hidden />
      <span className="shrink-0 tabular-nums">{value}</span>
    </div>
  )
}

function Basis({ labels, onOpen }: { labels: string[]; onOpen: (l: string) => void }) {
  return (
    <span className="text-xs text-faint">
      {labels.map((l, i) => (
        <span key={l}>
          {i > 0 && ', '}
          <button type="button" className="underline decoration-dotted underline-offset-2 hover:text-navy" onClick={() => onOpen(l)}>
            {articleName(l)}
          </button>
        </span>
      ))}
    </span>
  )
}

export function SettlementSlip({ data, onOpen }: { data: Settlement; onOpen: (l: string) => void }) {
  return (
    <div className="rounded-md border border-rule bg-sheet px-4 py-3 text-[15px]">
      <ul className="space-y-2.5">
        {data.items.map((item) => (
          <li key={item.concept}>
            <Leader label={item.concept} value={formatCop(item.amount)} />
            <div className="mt-0.5 flex flex-wrap justify-between gap-x-4 text-xs text-muted">
              <span className="tabular-nums">{item.formula}</span>
              <Basis labels={item.legal_basis} onOpen={onOpen} />
            </div>
          </li>
        ))}
      </ul>
      <div className="mt-3 border-t-[3px] border-double border-ink pt-2">
        <Leader label="Total a pagar" value={formatCop(data.total)} strong />
      </div>
      {data.assumptions.length > 0 && (
        <ul className="mt-3 list-disc space-y-0.5 pl-4 text-xs text-muted">
          {data.assumptions.map((a) => (
            <li key={a}>{a}</li>
          ))}
        </ul>
      )}
    </div>
  )
}

export function SeveranceSlip({ data, onOpen }: { data: Severance; onOpen: (l: string) => void }) {
  return (
    <div className="rounded-md border border-rule bg-sheet px-4 py-3 text-[15px]">
      <div className="space-y-1.5">
        <Leader label="Días de salario" value={formatDays(data.days_of_salary)} />
        <Leader label="Salario diario" value={formatCop(data.daily_salary)} />
      </div>
      <div className="mt-3 border-t-[3px] border-double border-ink pt-2">
        <Leader label="Indemnización" value={formatCop(data.amount)} strong />
      </div>
      <p className="mt-2 text-xs text-muted">
        {data.rule} <Basis labels={data.legal_basis} onOpen={onOpen} />
      </p>
    </div>
  )
}

function Hits({ hits, onOpen }: { hits: LawHit[]; onOpen: (l: string) => void }) {
  if (!hits.length) return <p className="text-sm text-muted">Sin resultados.</p>
  return (
    <ul className="flex flex-wrap gap-1.5">
      {hits.map((h) => (
        <li key={h.id}>
          <button
            type="button"
            onClick={() => onOpen(h.id)}
            title={h.title ?? undefined}
            className={clsx(
              'rounded border border-rule bg-sheet px-2 py-0.5 text-xs hover:border-navy hover:text-navy',
              h.status === 'derogado' && 'text-faint line-through',
            )}
          >
            {articleName(h.id)}
          </button>
        </li>
      ))}
    </ul>
  )
}

function Result({ step, onOpen }: { step: ToolStep; onOpen: (l: string) => void }) {
  const d = step.data ?? {}
  if (step.is_error) return <p className="text-sm text-warn">{String(d.error ?? 'La herramienta falló.')}</p>
  switch (step.name) {
    case 'search_law':
    case 'get_article':
      return <Hits hits={(d.results as LawHit[]) ?? []} onOpen={onOpen} />
    case 'calculate_settlement':
      return <SettlementSlip data={d as unknown as Settlement} onOpen={onOpen} />
    case 'calculate_severance':
      return <SeveranceSlip data={d as unknown as Severance} onOpen={onOpen} />
    case 'count_business_days':
      return (
        <p className="text-sm text-muted">
          {d.business_days != null ? `${String(d.business_days)} días hábiles` : `Fecha resultante: ${String(d.result_date)}`}
        </p>
      )
    case 'wage_parameters':
      return (
        <p className="text-sm text-muted">
          Salario mínimo {formatCop(String(d.minimum_wage))}, auxilio de transporte {formatCop(String(d.transport_allowance))}
          <span className="text-faint"> ({String(d.source)})</span>
        </p>
      )
    default:
      return null
  }
}

export function ToolTrace({ steps, onOpen }: { steps: ToolStep[]; onOpen: (l: string) => void }) {
  if (!steps.length) return null
  return (
    <ol className="space-y-3 border-l-2 border-navy-soft pl-4" aria-label="Pasos del agente">
      {steps.map((step) => (
        <li key={step.id} className="space-y-1.5">
          <p className={clsx('text-sm', step.done ? 'text-muted' : 'text-navy')}>
            {describe(step)}
            {!step.done && <span className="ml-1 animate-pulse">…</span>}
          </p>
          {step.done && <Result step={step} onOpen={onOpen} />}
        </li>
      ))}
    </ol>
  )
}

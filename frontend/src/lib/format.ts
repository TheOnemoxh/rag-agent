const cop = new Intl.NumberFormat('es-CO', {
  style: 'currency',
  currency: 'COP',
  maximumFractionDigits: 0,
})

export function formatCop(value: string | number): string {
  return cop.format(Math.round(Number(value)))
}

export function formatDays(value: string | number): string {
  const n = Number(value)
  const shown = Number.isInteger(n) ? String(n) : n.toFixed(2).replace('.', ',')
  return `${shown} ${n === 1 ? 'día' : 'días'}`
}

export function formatMs(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1).replace('.', ',')} s`
}

export function formatUsd(value: number): string {
  if (value === 0) return 'US$0'
  return value < 0.01 ? `US$${value.toFixed(4)}` : `US$${value.toFixed(2)}`
}

export function formatPct(value: number | null | undefined): string {
  return value == null ? 'sin datos' : `${Math.round(value * 100)} %`
}

export function formatDate(iso: string | null): string {
  if (!iso) return ''
  return new Date(iso).toLocaleString('es-CO', { dateStyle: 'medium', timeStyle: 'short' })
}

/** "CST-64" -> "Art. 64 CST"; the label is what the model cites, this is what people read. */
export function articleName(label: string): string {
  const match = /^([A-Z][A-Z0-9_]*)-(\d+[A-Z]?)$/.exec(label)
  if (!match) return label
  const law = match[1].replace(/^L(\d+)_(\d{4})$/, 'Ley $1 de $2')
  return `Art. ${match[2]} ${law}`
}

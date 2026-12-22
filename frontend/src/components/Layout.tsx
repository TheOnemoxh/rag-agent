import clsx from 'clsx'
import { NavLink, Outlet } from 'react-router'
import { useMeta } from '../lib/hooks'

const NAV = [
  { to: '/', label: 'Preguntar', end: true },
  { to: '/trazas', label: 'Trazas' },
  { to: '/evaluacion', label: 'Evaluación' },
]

const PROVIDERS: Record<string, string> = {
  gemini: 'Gemini',
  anthropic: 'Claude',
  offline: 'Modo sin modelo',
}

export function Mark() {
  return (
    <svg viewBox="0 0 28 28" className="size-7 shrink-0" aria-hidden>
      <path d="M4 7.5h7l2 2.5h11v12.5H4z" fill="var(--color-navy)" />
      <path d="M8 15.5h12M8 19h8" stroke="var(--color-marker)" strokeWidth="2.2" strokeLinecap="round" />
    </svg>
  )
}

export function Layout() {
  const meta = useMeta()
  const provider = meta.data ? (PROVIDERS[meta.data.provider] ?? meta.data.provider) : null

  return (
    <div className="flex min-h-full flex-col">
      <header className="border-b border-rule bg-sheet">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-8 gap-y-2 px-4 py-3 sm:px-6">
          <NavLink to="/" className="flex items-center gap-2.5">
            <Mark />
            <span className="font-serif text-xl font-semibold tracking-tight text-navy">Laboral CO</span>
          </NavLink>
          <nav aria-label="Principal" className="flex gap-1 text-[15px]">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  clsx(
                    'rounded-md px-3 py-1.5 transition-colors',
                    isActive ? 'bg-navy-soft font-medium text-navy' : 'text-muted hover:text-ink',
                  )
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
          {meta.data && (
            <p className="ml-auto text-sm text-muted" title={`Embeddings: ${meta.data.embedding_model}`}>
              {provider}
              {meta.data.provider !== 'offline' && <span className="text-faint"> {meta.data.model}</span>}
            </p>
          )}
        </div>
      </header>
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        <Outlet />
      </main>
      <footer className="border-t border-rule px-4 py-4 text-center text-xs text-faint sm:px-6">
        Información orientativa basada en el Código Sustantivo del Trabajo. No reemplaza la asesoría de un abogado.
      </footer>
    </div>
  )
}

import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import type { ToolStep } from '../lib/types'
import { Answer } from './Answer'
import { ToolTrace } from './ToolTrace'

describe('Answer', () => {
  it('turns verified citations into buttons and strikes the rest', async () => {
    const onOpen = vi.fn()
    render(
      <Answer
        text="El periodo de prueba no puede exceder dos meses [CST-78]. Ver también [CST-999]."
        streaming={false}
        verified={new Set(['CST-78'])}
        onOpen={onOpen}
      />,
    )
    await userEvent.click(screen.getByRole('button', { name: 'Art. 78 CST' }))
    expect(onOpen).toHaveBeenCalledWith('CST-78')
    const struck = screen.getByText('Art. 999 CST')
    expect(struck.tagName).toBe('S')
    expect(screen.queryByRole('button', { name: 'Art. 999 CST' })).toBeNull()
  })

  it('keeps external links as links', () => {
    render(<Answer text="[fuente](https://example.com)" streaming={false} verified={null} onOpen={() => {}} />)
    expect(screen.getByRole('link', { name: 'fuente' })).toHaveAttribute('href', 'https://example.com')
  })

  it('drops unsafe links', () => {
    render(<Answer text="[x](javascript:alert(1))" streaming={false} verified={null} onOpen={() => {}} />)
    expect(screen.getByText('x').getAttribute('href') ?? '').not.toContain('javascript')
  })
})

describe('ToolTrace', () => {
  it('shows a settlement as a payslip with its legal basis', async () => {
    const onOpen = vi.fn()
    const steps: ToolStep[] = [
      {
        id: '1',
        name: 'calculate_settlement',
        arguments: {},
        done: true,
        is_error: false,
        data: {
          items: [
            {
              concept: 'Cesantías',
              days: '360',
              base: '1623500',
              amount: '1623500',
              formula: '1.623.500 × 360 / 360',
              legal_basis: ['CST-249'],
            },
          ],
          total: '1623500',
          includes_transport_allowance: true,
          assumptions: ['Se incluye el auxilio de transporte.'],
        },
      },
    ]
    render(<ToolTrace steps={steps} onOpen={onOpen} />)
    expect(screen.getByText('Calculó la liquidación')).toBeInTheDocument()
    expect(screen.getByText('Total a pagar')).toBeInTheDocument()
    expect(screen.getByText('Se incluye el auxilio de transporte.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Art. 249 CST' }))
    expect(onOpen).toHaveBeenCalledWith('CST-249')
  })

  it('describes searches and lists what they found', () => {
    const steps: ToolStep[] = [
      { id: '1', name: 'search_law', arguments: { query: 'vacaciones' }, done: false },
      {
        id: '2',
        name: 'get_article',
        arguments: { number: '186', law: 'CST' },
        done: true,
        data: { results: [{ id: 'CST-186', title: 'Duración', path: '', status: 'vigente', url: null, text: '' }] },
      },
    ]
    render(<ToolTrace steps={steps} onOpen={() => {}} />)
    expect(screen.getByText(/Buscó en la ley: «vacaciones»/)).toBeInTheDocument()
    expect(screen.getByText('Leyó el art. 186 CST')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Art. 186 CST' })).toBeInTheDocument()
  })

  it('shows tool errors', () => {
    render(
      <ToolTrace
        steps={[{ id: '1', name: 'get_article', arguments: { number: '9999' }, done: true, is_error: true, data: { error: 'artículo no encontrado' } }]}
        onOpen={() => {}}
      />,
    )
    expect(screen.getByText('artículo no encontrado')).toBeInTheDocument()
  })
})

import { describe, expect, it } from 'vitest'
import { citationFromHref, linkCitations } from './citations'
import { articleName, formatCop, formatDays, formatMs, formatPct, formatUsd } from './format'
import { createSseParser } from './sse'
import type { Turn } from './types'
import { reduceTurn } from './useChat'

describe('createSseParser', () => {
  it('parses events split across chunks', () => {
    const parse = createSseParser()
    expect(parse('event: token\ndata: {"text":"Ho')).toEqual([])
    expect(parse('la"}\n\nevent: done\r\ndata: {}\r\n\r\n')).toEqual([
      { event: 'token', data: '{"text":"Hola"}' },
      { event: 'done', data: '{}' },
    ])
  })

  it('ignores comments and joins multi-line data', () => {
    const parse = createSseParser()
    expect(parse(': ping\n\ndata: a\ndata: b\n\n')).toEqual([{ event: 'message', data: 'a\nb' }])
  })
})

describe('citations', () => {
  it('links article markers but not code spans', () => {
    expect(linkCitations('Según [CST-64] y `[CST-1]`.')).toBe('Según [CST-64](#cite/CST-64) y `[CST-1]`.')
    expect(linkCitations('[CST-161A] [L52_1975-1]')).toBe(
      '[CST-161A](#cite/CST-161A) [L52_1975-1](#cite/L52_1975-1)',
    )
  })

  it('reads labels back from hrefs', () => {
    expect(citationFromHref('#cite/CST-64')).toBe('CST-64')
    expect(citationFromHref('https://example.com')).toBeNull()
    expect(citationFromHref(undefined)).toBeNull()
  })
})

describe('format', () => {
  it('names articles the way people read them', () => {
    expect(articleName('CST-64')).toBe('Art. 64 CST')
    expect(articleName('L52_1975-1')).toBe('Art. 1 Ley 52 de 1975')
    expect(articleName('nope')).toBe('nope')
  })

  it('formats pesos without decimals', () => {
    expect(formatCop('1423500.4').replace(/\s/g, ' ')).toMatch(/1\.423\.500/)
  })

  it('formats the rest', () => {
    expect(formatDays('30')).toBe('30 días')
    expect(formatDays('1')).toBe('1 día')
    expect(formatDays('12.5')).toBe('12,50 días')
    expect(formatMs(420)).toBe('420 ms')
    expect(formatMs(2350)).toBe('2,4 s')
    expect(formatUsd(0)).toBe('US$0')
    expect(formatUsd(0.0042)).toBe('US$0.0042')
    expect(formatUsd(1.5)).toBe('US$1.50')
    expect(formatPct(0.873)).toBe('87 %')
    expect(formatPct(null)).toBe('sin datos')
  })
})

describe('reduceTurn', () => {
  const start: Turn = {
    question: 'q',
    answer: '',
    tools: [],
    sources: [],
    invalid: [],
    error: null,
    stats: null,
    streaming: true,
    budgetExhausted: false,
  }

  it('builds a turn from the event stream', () => {
    const events = [
      { type: 'meta', data: { budget_exhausted: false } },
      { type: 'step', data: { n: 1 } },
      { type: 'tool_call', data: { id: 't1', name: 'search_law', arguments: { query: 'prueba' } } },
      { type: 'tool_result', data: { id: 't1', name: 'search_law', is_error: false, data: { results: [] } } },
      { type: 'step', data: { n: 2 } },
      { type: 'token', data: { text: 'Dos meses ' } },
      { type: 'token', data: { text: '[CST-78].' } },
      { type: 'citations', data: { sources: [{ id: 'CST-78' }], invalid: [] } },
      { type: 'done', data: { status: 'ok', latency_ms: 10 } },
    ]
    const turn = events.reduce(reduceTurn, start)
    expect(turn.answer).toBe('Dos meses [CST-78].')
    expect(turn.tools).toEqual([
      { id: 't1', name: 'search_law', arguments: { query: 'prueba' }, done: true, is_error: false, data: { results: [] } },
    ])
    expect(turn.sources.map((s) => s.id)).toEqual(['CST-78'])
    expect(turn.streaming).toBe(false)
    expect(turn.stats?.status).toBe('ok')
  })

  it('separates text written before and after a tool call', () => {
    const turn = [
      { type: 'token', data: { text: 'Voy a buscar.' } },
      { type: 'step', data: { n: 2 } },
      { type: 'token', data: { text: 'Listo.' } },
      { type: 'error', data: { message: 'falló' } },
    ].reduce(reduceTurn, start)
    expect(turn.answer).toBe('Voy a buscar.\n\nListo.')
    expect(turn.error).toBe('falló')
  })
})

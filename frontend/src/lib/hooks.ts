import { useQuery } from '@tanstack/react-query'
import { getJson } from './api'
import { myTraceIds } from './myTraces'
import type { Article, EvalReports, Meta, TraceDetail, TraceSummary } from './types'

export const useMeta = () =>
  useQuery({ queryKey: ['meta'], queryFn: ({ signal }) => getJson<Meta>('/api/meta', signal) })

export const useArticle = (label: string | null) =>
  useQuery({
    queryKey: ['article', label],
    enabled: label != null,
    staleTime: Infinity,
    queryFn: ({ signal }) =>
      getJson<Article>(`/api/articles/${encodeURIComponent(label ?? '')}`, signal),
  })

export const useTraces = () =>
  useQuery({
    queryKey: ['traces'],
    queryFn: ({ signal }) => {
      const ids = myTraceIds()
      if (ids.length === 0) return Promise.resolve({ traces: [] as TraceSummary[] })
      return getJson<{ traces: TraceSummary[] }>(`/api/traces?ids=${ids.join(',')}`, signal)
    },
  })

export const useTrace = (id: string | null) =>
  useQuery({
    queryKey: ['trace', id],
    enabled: id != null,
    queryFn: ({ signal }) => getJson<TraceDetail>(`/api/traces/${id ?? ''}`, signal),
  })

export const useEval = () =>
  useQuery({
    queryKey: ['eval'],
    queryFn: ({ signal }) => getJson<EvalReports>('/api/eval', signal),
  })

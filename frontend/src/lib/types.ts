export interface Meta {
  provider: string
  model: string
  embedding_model: string
  corpus: Record<string, number>
  tools: { name: string; description: string }[]
  limits: {
    max_question_chars: number
    max_turns_per_conversation: number
    per_minute: number
    per_day: number
    retention_days?: number
  }
  budget: { daily_tokens: number; used_today: number; exhausted: boolean }
}

export interface ArticleRef {
  id: string
  title: string | null
  path: string
  status: string
  url: string | null
}

export interface Article extends ArticleRef {
  number: string
  notes: string[]
  text: string
}

export interface LawHit extends ArticleRef {
  text: string
}

export interface LineItem {
  concept: string
  days: string
  base: string
  amount: string
  formula: string
  legal_basis: string[]
}

export interface Settlement {
  items: LineItem[]
  total: string
  includes_transport_allowance: boolean
  assumptions: string[]
}

export interface Severance {
  days_of_salary: string
  daily_salary: string
  amount: string
  rule: string
  legal_basis: string[]
}

export interface ToolStep {
  id: string
  name: string
  arguments: Record<string, unknown>
  done: boolean
  is_error?: boolean
  data?: Record<string, unknown>
}

export interface RunStats {
  status: string
  input_tokens: number
  output_tokens: number
  cost_usd: number
  latency_ms: number
  provider: string
  model: string
  trace_id?: string
}

export interface Turn {
  question: string
  answer: string
  tools: ToolStep[]
  sources: ArticleRef[]
  invalid: string[]
  error: string | null
  stats: RunStats | null
  streaming: boolean
  budgetExhausted: boolean
}

export interface TraceSummary {
  id: string
  created_at: string | null
  question: string
  provider: string
  model: string
  status: string
  citations: string[]
  tools: string[]
  input_tokens: number
  output_tokens: number
  cost_usd: number
  latency_ms: number
}

export interface TraceStep {
  type: string
  step: number
  name?: string
  arguments?: Record<string, unknown>
  is_error?: boolean
  sources?: string[]
  ms?: number
}

export interface TraceDetail extends TraceSummary {
  answer: string
  steps: TraceStep[]
}

export interface StrategyMetrics {
  'recall@1': number
  'recall@5': number
  'recall@10': number
  mrr: number
  'ndcg@10': number
  latency_ms: number
}

export interface RetrievalReport {
  generated_at: string
  embedding_model: string
  corpus: Record<string, number>
  questions: number
  strategies: Record<string, StrategyMetrics>
}

export interface AgentReport {
  generated_at: string
  provider: string
  model: string
  questions: number
  summary: {
    citation_recall: number | null
    tool_selection: number | null
    amount_accuracy: number | null
    declined_out_of_scope: number | null
    faithfulness: number | null
    invalid_citations: number
    errors: number
    total_cost_usd: number
    median_latency_ms: number
  }
}

export interface EvalReports {
  retrieval: RetrievalReport | null
  agent: AgentReport | null
}

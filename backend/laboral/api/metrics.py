"""Prometheus metrics exposed at /metrics."""

from prometheus_client import Counter, Histogram

QUESTIONS = Counter("laboral_questions_total", "Questions answered", ["status", "provider"])
TOOL_CALLS = Counter("laboral_tool_calls_total", "Tool calls made by the agent", ["tool", "error"])
TOKENS = Counter("laboral_tokens_total", "Model tokens used", ["direction"])
LATENCY = Histogram(
    "laboral_answer_seconds",
    "Time to answer a question",
    buckets=(0.5, 1, 2, 4, 8, 15, 30, 60),
)
RATE_LIMITED = Counter("laboral_rate_limited_total", "Requests rejected by rate limits")

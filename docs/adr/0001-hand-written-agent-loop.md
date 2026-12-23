# 1. Hand-written agent loop instead of a framework

Date: 2026-12-17 · Status: accepted

## Context
The agent needs streaming of tokens and tool events to the browser, a strict citation check (only articles a tool returned may be cited), per-step traces with tokens and cost, and the same behaviour across Claude, Gemini and a no-model mode.

## Decision
A loop of about 200 lines in `laboral/agent.py` over a provider-neutral interface (`laboral/llm/base.py`). Each provider adapter turns its SDK's stream into the same events and keeps the raw turns so conversations replay exactly.

## Consequences
Every behaviour (step limit, last-step note, truncation, refusals, errors) is explicit and covered by tests with a scripted provider. Adding a provider means writing one adapter. Features a framework would give for free, such as parallel tool calls or memory, have to be written when needed.

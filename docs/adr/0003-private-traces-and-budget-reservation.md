# 3. Private traces and budget reservation

Date: 2026-12-23 · Status: accepted

## Context
The public demo stored every question and listed all of them at `/api/traces`, so any visitor could read what others asked. Cancelled answers were not stored, so their tokens did not count, and parallel answers could all pass the budget check before any of them spent tokens.

## Decision
- `/api/traces` lists only the ids a browser sends (it keeps them in `localStorage`), or everything with an admin token generated on the server. Questions are deleted after `LABORAL_RETENTION_DAYS`.
- Every answer stores its trace, also when the client disconnects or something fails.
- Each paid answer reserves `LABORAL_BUDGET_RESERVATION_TOKENS` before it starts, and at most `LABORAL_MAX_CONCURRENT_ANSWERS` run at once.

## Consequences
A visitor who clears their browser loses the list of their questions (they stay on the server until retention deletes them). The budget can stop answers slightly before the exact cap, which is the safe side.

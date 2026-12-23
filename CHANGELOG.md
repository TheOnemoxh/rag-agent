# Changelog

## Unreleased

### Security and privacy
- Traces are private: each browser sees its own questions; the full list needs an admin token. Questions are deleted after 30 days.
- Rate limits on read endpoints and in nginx; security headers kept in every nginx location; compose defaults to production.
- Corpus sources must be on the Senate's site (http: its https port does not answer from GitHub's runners) and redirects to other hosts are refused; the refresh workflow opens a pull request instead of pushing to `main`, so new law text is reviewed. Actions pinned by commit SHA; Dependabot and CodeQL enabled.

### Fixes
- Cancelled or failed answers count against the daily budget; parallel answers reserve tokens and are capped.
- Corpus: CST articles 40, 266 and 438-442 were missing; article 65 mixed its old and new wording; page navigation leaked into 11 articles; titles regained their accents.
- days360 with a start on the last day of February; Ley 50 de 1990 severance for contracts that started before 27 December 1992; integral salary below 13 minimum wages rejected.
- The stream reports a cut connection instead of leaving an answer half written.

### Added
- 2027 minimum wage (provisional), loaded from `backend/data/wages.yaml`.
- `/readyz`, migration with foreign-key indexes, `alembic check` in CI, corpus snapshot invariants test.

## 2026-12-22
- First public release: agent with six tools, hybrid search evaluation, streaming UI, Gemini demo with model fallback, README GIF recorded from the live site.

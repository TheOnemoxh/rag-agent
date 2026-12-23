# 2. Vectors plus exact article as the default search

Date: 2026-12-22 · Status: accepted

## Context
Hybrid search (vectors + Spanish full text, fused with RRF) is the usual default for RAG. People ask labour questions in colloquial Spanish full of stop words ("¿cuántos días me tocan?").

## Decision
Measure every strategy on a labelled dataset in CI and use the best one: Spanish embeddings (`jina-embeddings-v2-base-es`) plus a boost when the question names an article. Full-text search stays implemented as a baseline.

## Consequences
Recall@5 0.88 and recall@1 0.66, against 0.87 and 0.55 for the hybrid. CI fails if recall@5 of the default drops below 0.85, so a corpus or parser change that hurts search is caught before it ships.

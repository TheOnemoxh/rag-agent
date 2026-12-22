# syntax=docker/dockerfile:1.7
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    FASTEMBED_CACHE_PATH=/app/models
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra local-embeddings --no-install-project
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra local-embeddings
# Bake the embedding model into the image so the container never downloads at runtime.
RUN /app/.venv/bin/python -c "from laboral.config import get_settings as s; \
from fastembed import TextEmbedding; list(TextEmbedding(s().embedding_model).embed(['ok']))"

FROM python:3.13-slim AS runtime
RUN useradd --create-home --uid 10001 laboral
WORKDIR /app
COPY --from=builder --chown=laboral:laboral /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/models HF_HUB_OFFLINE=1
USER laboral
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1
CMD ["laboral", "api"]

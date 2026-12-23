"""Runtime configuration, read from ``LABORAL_*`` environment variables."""

from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR.parent / "data"

EmbeddingProvider = Literal["local", "gemini", "hashing"]
LLMProviderName = Literal["offline", "anthropic", "gemini"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LABORAL_", env_file=".env", extra="ignore")

    environment: Literal["development", "test", "production"] = "development"
    database_url: str = "postgresql+asyncpg://laboral:laboral@localhost:5432/laboral"

    # Retrieval
    embedding_provider: EmbeddingProvider = "local"
    embedding_model: str = "jinaai/jina-embeddings-v2-base-es"
    embedding_dim: int = 768
    corpus_dir: Path = DATA_DIR / "corpus"
    retrieval_top_k: int = Field(default=6, ge=1, le=20)
    rrf_k: int = 60

    # Language model
    llm_provider: LLMProviderName = "offline"
    anthropic_model: str = "claude-opus-5-5"
    anthropic_api_key: SecretStr | None = None
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    gemini_model: str = "gemini-3.8-flash"
    # Used in order when the main model is overloaded or out of free quota.
    gemini_fallback_models: list[str] = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_api_key: SecretStr | None = None
    max_output_tokens: int = 16000
    max_agent_steps: int = Field(default=6, ge=1, le=12)

    # Abuse and cost controls for the public demo
    max_question_chars: int = 1000
    max_turns_per_conversation: int = 10
    rate_limit_per_minute: int = 6
    rate_limit_per_day: int = 60
    # Search, article and trace reads: cheaper than a question but they run embeddings.
    read_limit_per_minute: int = 60
    read_limit_per_day: int = 5000
    daily_token_budget: int = 2_000_000
    # Tokens set aside when an answer starts, so concurrent answers cannot all pass the
    # budget check at once; the real usage replaces it when the answer ends.
    budget_reservation_tokens: int = 30_000
    # Answers a paid model may write at the same time; more get 503 with Retry-After.
    max_concurrent_answers: int = Field(default=4, ge=1, le=64)
    # Questions and answers are kept this long, then deleted (traces and conversations).
    retention_days: int = Field(default=30, ge=1)
    # Lists every trace at GET /api/traces when sent as "Authorization: Bearer <token>".
    # Without it, a visitor can read only the traces whose ids their browser kept.
    admin_token: SecretStr | None = None
    # "Today" for the agent and the calculators.
    timezone: str = "America/Bogota"
    # Reverse proxies in front of the API that append to X-Forwarded-For (0 = trust none).
    # The client address is read that many entries from the right, so a forged header
    # sent by the client cannot change it.
    forwarded_hops: int = Field(default=0, ge=0, le=5)
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080"]

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def local_today(settings: Settings | None = None) -> date:
    """Today's date where the users are (America/Bogota by default), not the server's UTC."""
    tz = ZoneInfo((settings or get_settings()).timezone)
    return datetime.now(tz).date()

"""Model providers and their prices."""

from __future__ import annotations

from decimal import Decimal

from laboral.config import Settings
from laboral.llm.base import LLMProvider, Usage

# USD per million tokens (input, output). Gemini's free tier costs nothing within limits.
PRICES: dict[str, tuple[Decimal, Decimal]] = {
    "claude-opus-5-5": (Decimal("4"), Decimal("20")),
    "claude-sonnet-5-5": (Decimal("2"), Decimal("10")),
    "claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50")),
}


def cost_usd(model: str, usage: Usage) -> Decimal:
    prices = PRICES.get(model)
    if prices is None:
        return Decimal(0)
    per_input, per_output = prices
    return (usage.input_tokens * per_input + usage.output_tokens * per_output) / Decimal(1_000_000)


def build_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "anthropic":
        from laboral.llm.anthropic_provider import AnthropicProvider

        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        return AnthropicProvider(
            settings.anthropic_model,
            api_key=key,
            effort=settings.anthropic_effort,
            max_tokens=settings.max_output_tokens,
        )
    if settings.llm_provider == "gemini":
        from laboral.llm.gemini_provider import GeminiProvider

        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
        return GeminiProvider(
            settings.gemini_model,
            api_key=key,
            fallback_models=settings.gemini_fallback_models,
        )
    from laboral.llm.offline import OfflineProvider

    return OfflineProvider()

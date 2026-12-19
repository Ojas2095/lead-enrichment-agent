"""Build the right LLM client from Settings."""

from __future__ import annotations

import asyncio

from ..config import Settings
from .anthropic_client import AnthropicClient
from .base import LLMClient, LLMError, T, Usage
from .openai_compat import OpenAICompatClient


class ConcurrencyLimitedLLM:
    """Caps in-flight LLM calls so concurrent domains don't trip tokens-per-minute limits."""

    def __init__(self, inner: LLMClient, limit: int) -> None:
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self._sem = asyncio.Semaphore(max(1, limit))

    async def structured(
        self, system: str, user: str, schema: type[T], name: str
    ) -> tuple[T, Usage]:
        async with self._sem:
            return await self.inner.structured(system, user, schema, name)


def build_llm(settings: Settings) -> LLMClient:
    return ConcurrencyLimitedLLM(_build(settings), settings.llm_concurrency)


def _build(settings: Settings) -> LLMClient:
    if not settings.api_key:
        raise LLMError(
            f"No API key for provider '{settings.provider}'. Set it in .env "
            "(see .env.example) or run with --no-llm."
        )
    if settings.provider == "anthropic":
        return AnthropicClient(model=settings.model, api_key=settings.api_key)
    return OpenAICompatClient(
        provider=settings.provider,
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        mode=settings.structured_mode,
    )

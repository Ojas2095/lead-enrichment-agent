"""Per-model token prices (USD per 1M tokens) for cost logging.

Prices change; these are list prices at the time of writing. Override with
``LLM_PRICE_INPUT_PER_M`` / ``LLM_PRICE_OUTPUT_PER_M`` for anything not listed.
Local models (Ollama) cost $0.
"""

from __future__ import annotations

PRICES_PER_M: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    # Google Gemini (paid-tier list prices; the free tier costs $0)
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    # Groq
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    # Together
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.88, 0.88),
    # Anthropic
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
}


def estimate_cost(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    override: tuple[float | None, float | None] = (None, None),
) -> float | None:
    """Return USD cost, 0.0 for local models, or None if the price is unknown."""
    if provider == "ollama":
        return 0.0
    in_price, out_price = override
    if in_price is None or out_price is None:
        known = PRICES_PER_M.get(model)
        if known is None:
            return None
        in_price = known[0] if in_price is None else in_price
        out_price = known[1] if out_price is None else out_price
    return round((prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000, 6)

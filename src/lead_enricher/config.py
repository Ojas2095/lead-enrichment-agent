"""Runtime configuration, loaded from environment variables / `.env` and CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Literal

from dotenv import load_dotenv

RenderMode = Literal["auto", "always", "never"]
StructuredMode = Literal["json_schema", "tool", "json_object", "plain"]
SearchProviderName = Literal["tavily", "serpapi", "duckduckgo", "none"]

# A realistic desktop browser UA. Many sites serve degraded pages to unknown clients.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass(frozen=True)
class ProviderDefaults:
    model: str
    key_env: str | None
    base_url: str | None
    mode: StructuredMode


# Defaults per provider. Every value can be overridden via env or CLI.
PROVIDERS: dict[str, ProviderDefaults] = {
    # Groq's OpenAI-compatible endpoint. JSON mode + Pydantic validation is the most
    # portable option across the models Groq hosts.
    "groq": ProviderDefaults(
        "llama-3.3-70b-versatile", "GROQ_API_KEY", "https://api.groq.com/openai/v1", "json_object"
    ),
    "openai": ProviderDefaults("gpt-4o-mini", "OPENAI_API_KEY", None, "json_schema"),
    # Google Gemini through its OpenAI-compatible endpoint (free key at aistudio.google.com).
    "gemini": ProviderDefaults(
        "gemini-2.5-flash",
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "json_object",
    ),
    "together": ProviderDefaults(
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "TOGETHER_API_KEY",
        "https://api.together.xyz/v1",
        "json_object",
    ),
    "ollama": ProviderDefaults("llama3.1:8b", None, "http://localhost:11434/v1", "json_schema"),
    "anthropic": ProviderDefaults("claude-haiku-4-5", "ANTHROPIC_API_KEY", None, "tool"),
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw not in (None, "") else default
    except ValueError:
        return default


def _env_float(name: str, default: float | None) -> float | None:
    raw = os.getenv(name)
    try:
        return float(raw) if raw not in (None, "") else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # LLM
    provider: str = "groq"
    model: str = PROVIDERS["groq"].model
    api_key: str | None = None
    base_url: str | None = None
    structured_mode: StructuredMode = "json_object"
    use_llm: bool = True
    llm_concurrency: int = 2
    price_input_per_m: float | None = None
    price_output_per_m: float | None = None

    # Crawler
    max_pages: int = 8
    render_mode: RenderMode = "auto"
    concurrency: int = 3
    per_domain_concurrency: int = 3
    request_timeout: float = 20.0
    browser_timeout: float = 30.0
    domain_timeout: float = 420.0  # includes time spent waiting for rate-limited LLM calls
    respect_robots: bool = True
    min_delay_per_host: float = 0.4
    user_agent: str = DEFAULT_USER_AGENT
    browser_executable: str | None = None  # optional custom Chrome/Chromium binary
    max_context_tokens: int = 7000
    max_page_chars: int = 9000

    # Agent loop
    agent_steps: int = 2

    # Search
    search_provider: SearchProviderName = "duckduckgo"
    tavily_api_key: str | None = None
    serpapi_api_key: str | None = None
    max_search_lookups: int = 5

    # Debug artefacts
    save_pages_dir: str | None = None

    extra: dict[str, str] = field(default_factory=dict)

    def with_overrides(self, **kwargs: object) -> Settings:
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **clean)  # type: ignore[arg-type]


def _api_key(provider: str, pdef: ProviderDefaults) -> str | None:
    if pdef.key_env is None:
        return "ollama"  # local server, no key
    key = os.getenv(pdef.key_env)
    if not key and provider == "gemini":
        key = os.getenv("GOOGLE_API_KEY")  # the name Google's own SDKs use
    return key or None


def load_settings(env_file: str | None = ".env", **overrides: object) -> Settings:
    """Build Settings from `.env` + environment, then apply explicit overrides (CLI)."""
    if env_file:
        load_dotenv(env_file, override=False)

    provider = str(overrides.get("provider") or os.getenv("LLM_PROVIDER", "groq")).lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Choose from {sorted(PROVIDERS)}")
    pdef = PROVIDERS[provider]

    base_url = pdef.base_url
    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", base_url)
    base_url = os.getenv("LLM_BASE_URL", base_url) or base_url

    mode = os.getenv("LLM_STRUCTURED_MODE") or pdef.mode
    if mode not in ("json_schema", "tool", "json_object", "plain"):
        mode = pdef.mode

    search = (os.getenv("SEARCH_PROVIDER") or "duckduckgo").lower()
    if search not in ("tavily", "serpapi", "duckduckgo", "none"):
        search = "none"

    render = (os.getenv("RENDER_MODE") or "auto").lower()
    if render not in ("auto", "always", "never"):
        render = "auto"

    settings = Settings(
        provider=provider,
        model=os.getenv("LLM_MODEL") or pdef.model,
        api_key=_api_key(provider, pdef),
        base_url=base_url,
        structured_mode=mode,  # type: ignore[arg-type]
        # Groq's free tier has a low tokens-per-minute cap, so default to one call at a time.
        llm_concurrency=_env_int(
            "LLM_CONCURRENCY", {"groq": 1, "gemini": 2}.get(provider, 3)
        ),
        price_input_per_m=_env_float("LLM_PRICE_INPUT_PER_M", None),
        price_output_per_m=_env_float("LLM_PRICE_OUTPUT_PER_M", None),
        max_pages=_env_int("MAX_PAGES", 8),
        render_mode=render,  # type: ignore[arg-type]
        concurrency=_env_int("CONCURRENCY", 3),
        request_timeout=float(_env_int("REQUEST_TIMEOUT", 20)),
        domain_timeout=float(_env_int("DOMAIN_TIMEOUT", 420)),
        respect_robots=_env_bool("RESPECT_ROBOTS", True),
        agent_steps=_env_int("AGENT_STEPS", 2),
        max_context_tokens=_env_int("MAX_CONTEXT_TOKENS", 7000),
        browser_executable=os.getenv("BROWSER_EXECUTABLE") or None,
        search_provider=search,  # type: ignore[arg-type]
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        serpapi_api_key=os.getenv("SERPAPI_API_KEY") or None,
    )
    overrides.pop("provider", None)
    if overrides.get("model") is None:
        overrides.pop("model", None)
    return settings.with_overrides(**overrides)

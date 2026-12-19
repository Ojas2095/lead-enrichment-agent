"""Runtime configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

DEFAULT_DOMAINS: tuple[str, ...] = ("postman.com", "supabase.com", "vapi.ai")
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
ProviderName = Literal["auto", "gemini", "openai", "anthropic"]


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    """Typed configuration for crawling, preprocessing, LLM, and search."""

    llm_provider: ProviderName = "auto"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-haiku-4-5-20251001"
    tavily_api_key: str | None = None
    serpapi_api_key: str | None = None

    max_pages_per_domain: int = 6
    max_agent_steps: int = 5
    page_timeout_seconds: float = 25.0
    domain_concurrency: int = 2
    max_page_tokens: int = 2200
    max_domain_tokens: int = 7500
    enable_agentic_nav: bool = False
    use_search: bool = False

    out_json: Path = Path("outputs/output.json")
    out_csv: Path = Path("outputs/output.csv")
    verbose: bool = False
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "Settings":
        """Load configuration from `.env` (if present) and process environment."""
        if env_path is not None:
            load_dotenv(env_path, override=False)
        else:
            load_dotenv(override=False)

        raw_provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        provider: ProviderName = (
            raw_provider if raw_provider in {"auto", "gemini", "openai", "anthropic"} else "auto"
        )

        return cls(
            llm_provider=provider,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
            llm_base_url=os.getenv("LLM_BASE_URL") or None,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            anthropic_model=(
                os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001").strip()
                or "claude-haiku-4-5-20251001"
            ),
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            serpapi_api_key=os.getenv("SERPAPI_API_KEY") or None,
            max_pages_per_domain=_env_int("MAX_PAGES_PER_DOMAIN", 6),
            max_agent_steps=_env_int("MAX_AGENT_STEPS", 5),
            page_timeout_seconds=_env_float("PAGE_TIMEOUT_SECONDS", 25.0, minimum=3.0),
            domain_concurrency=_env_int("DOMAIN_CONCURRENCY", 2),
            max_page_tokens=_env_int("MAX_PAGE_TOKENS", 2200, minimum=250),
            max_domain_tokens=_env_int("MAX_DOMAIN_TOKENS", 7500, minimum=500),
            enable_agentic_nav=_env_bool("ENABLE_AGENTIC_NAV", False),
        )

    def resolve_provider(self) -> tuple[Literal["gemini", "openai", "anthropic"], str] | None:
        """Resolve active LLM provider and model, or return None if unconfigured."""
        if self.llm_provider == "gemini":
            if self.gemini_api_key:
                return ("gemini", self.gemini_model)
            return None
        if self.llm_provider == "anthropic":
            if self.anthropic_api_key:
                return ("anthropic", self.anthropic_model)
            return None
        if self.llm_provider == "openai":
            if self.openai_api_key or self.llm_base_url:
                return ("openai", self.llm_model)
            return None

        # auto mode: prefer Gemini if explicitly configured, then OpenAI/compatible, then Anthropic
        if self.gemini_api_key:
            return ("gemini", self.gemini_model)
        if self.openai_api_key or self.llm_base_url:
            return ("openai", self.llm_model)
        if self.anthropic_api_key:
            return ("anthropic", self.anthropic_model)
        return None

"""Pydantic schemas.

Two layers on purpose:

* ``CompanyExtraction`` / ``LeaderLLM`` - the *contract with the LLM*. Kept small and strict
  (``extra="forbid"``) so it converts cleanly into a strict JSON Schema for structured outputs.
* ``EnrichmentResult`` - the *pipeline output*: the grounded extraction plus crawl metadata,
  token usage, cost and errors. This is what lands in output.json / output.csv.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EMAIL_RE = re.compile(r"^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,24}$")
LINKEDIN_RE = re.compile(
    r"^https?://([a-z]{2,3}\.)?linkedin\.com/(in|company|pub)/[^/?#\s]+/?$", re.IGNORECASE
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def normalize_linkedin(url: str | None) -> str | None:
    """Return a canonical https://www.linkedin.com/... URL, or None if not a LinkedIn profile."""
    if not url:
        return None
    url = url.strip().split("?")[0].split("#")[0]
    if url.startswith("//"):
        url = "https:" + url
    if not url.lower().startswith("http"):
        url = "https://" + url
    url = re.sub(r"^https?://([a-z]{2,3}\.)?linkedin\.com", "https://www.linkedin.com", url,
                 flags=re.IGNORECASE)
    url = url.rstrip("/")
    return url if LINKEDIN_RE.match(url + "/") else None


def limit_sentences(text: str, n: int = 2) -> str:
    text = " ".join(text.split())
    parts = _SENTENCE_SPLIT.split(text)
    return " ".join(parts[:n]).strip()


# --------------------------------------------------------------------------------------------
# LLM contract
# --------------------------------------------------------------------------------------------


class LeaderLLM(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Full name exactly as written on the website.")
    role: str | None = Field(
        description="Job title / role as written on the website (e.g. 'Co-founder & CEO'). "
        "null if not stated."
    )
    linkedin_url: str | None = Field(
        description="LinkedIn profile URL for this person ONLY if it appears in the provided "
        "LINKEDIN list. Otherwise null. Never guess."
    )

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        return " ".join(v.split())

    @field_validator("linkedin_url")
    @classmethod
    def _valid_linkedin(cls, v: str | None) -> str | None:
        return normalize_linkedin(v)


class CompanyExtraction(BaseModel):
    # Every field is required (strict-mode friendly); optional values are nullable.

    model_config = ConfigDict(extra="forbid")

    company_name: str | None = Field(description="The company's name, or null if unclear.")
    company_overview: str = Field(
        description="Exactly two sentences: what the company does and its core product/value."
    )
    target_audience: str = Field(
        description="Who the product is built for (ICP), specific, e.g. 'Backend developers and "
        "platform teams at startups building APIs'."
    )
    contact_emails: list[str] = Field(
        description="Public/generic contact emails that literally appear in the content "
        "(e.g. contact@, sales@, support@). Empty list if none."
    )
    leadership: list[LeaderLLM] = Field(
        description="Founders, executives and named leaders explicitly identified on the site. "
        "Empty list if none are named. Do not include investors or customers."
    )
    confidence_score: float = Field(
        description="0.0-1.0: how complete and well-supported the extracted data is."
    )
    confidence_rationale: str = Field(
        description="One short sentence explaining the confidence score."
    )

    @field_validator("company_overview")
    @classmethod
    def _two_sentences(cls, v: str) -> str:
        return limit_sentences(v, 2)

    @field_validator("contact_emails")
    @classmethod
    def _clean_emails(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for e in v:
            e = e.strip().lower().removeprefix("mailto:")
            if EMAIL_RE.match(e) and e not in out:
                out.append(e)
        return out

    @field_validator("confidence_score")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class LinkSelection(BaseModel):
    """Used by the agent loop: the LLM picks which pages to visit next."""

    model_config = ConfigDict(extra="forbid")

    urls: list[str] = Field(description="Up to 3 URLs, copied exactly from the candidate list.")
    reason: str = Field(description="One sentence on why these pages should fill the gaps.")


# --------------------------------------------------------------------------------------------
# Pipeline output
# --------------------------------------------------------------------------------------------


class Leader(BaseModel):
    name: str
    role: str | None = None
    linkedin_url: str | None = None
    linkedin_source: Literal["website", "search"] | None = None
    source: Literal["website", "search"] = "website"  # where the person was found


class PageRecord(BaseModel):
    url: str
    status: int | None = None
    ok: bool = False
    via: Literal["http", "browser", "none"] = "none"
    category: str = "other"
    raw_chars: int = 0
    clean_chars: int = 0
    error: str | None = None


class UsageStats(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = 0.0


class CrawlStats(BaseModel):
    pages_attempted: int = 0
    pages_ok: int = 0
    pages_rendered_with_browser: int = 0
    raw_html_tokens_est: int = 0
    llm_context_tokens_est: int = 0
    token_reduction_pct: float = 0.0


class AgentStep(BaseModel):
    step: int
    gaps: list[str]
    chosen_urls: list[str]
    reason: str
    decided_by: Literal["llm", "heuristic"]


class EnrichmentResult(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"]
    company_name: str | None = None
    company_overview: str | None = None
    target_audience: str | None = None
    contact_emails: list[str] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)
    confidence_score: float = 0.0
    confidence_breakdown: dict[str, float] = Field(default_factory=dict)
    llm_confidence_rationale: str | None = None
    pages: list[PageRecord] = Field(default_factory=list)
    agent_trace: list[AgentStep] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    crawl: CrawlStats = Field(default_factory=CrawlStats)
    usage: UsageStats = Field(default_factory=UsageStats)
    provider: str | None = None
    model: str | None = None
    duration_seconds: float = 0.0
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

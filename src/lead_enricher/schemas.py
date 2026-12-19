"""Strict Pydantic v2 schemas, confidence rubric, and CSV flattening helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ContactCategory = Literal["sales", "support", "general", "security", "press", "legal", "other"]
LeadershipSource = Literal["website", "search_enrichment"]
EnrichmentStatus = Literal["success", "partial", "blocked", "failed"]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ContactPoint(BaseModel):
    """A public contact email discovered on the company's web presence."""

    email: str = Field(description="Public email address exactly as found on the site.")
    category: ContactCategory = Field(
        default="general",
        description="Inferred category of the email inbox.",
    )
    source_url: str | None = Field(
        default=None,
        description="URL where this email address was observed.",
    )

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if "@" not in cleaned or " " in cleaned:
            raise ValueError(f"Invalid email address: {value!r}")
        return cleaned


class LeadershipMember(BaseModel):
    """A key executive, founder, or leadership team member."""

    name: str = Field(description="Full name of the leader or founder.")
    role: str = Field(description="Role or title (e.g., CEO, Co-Founder, CTO).")
    linkedin_url: str | None = Field(
        default=None,
        description="Verified LinkedIn profile URL (linkedin.com/in/...) if discovered.",
    )
    source_url: str | None = Field(
        default=None,
        description="Source URL where this person was found.",
    )
    source: LeadershipSource = Field(
        default="website",
        description="Origin of this record: direct website crawl or external search enrichment.",
    )


class LLMLeadPayload(BaseModel):
    """Strict structured output requested from the LLM."""

    company_overview: str = Field(
        default="",
        description="Concise 2-sentence summary of what the company does based only on provided content.",
    )
    target_audience_icp: str = Field(
        default="",
        description="Specific description of the target audience / Ideal Customer Profile.",
    )
    contact_points: list[ContactPoint] = Field(
        default_factory=list,
        description="Public or generic contact emails present in the source data. Do not invent emails.",
    )
    key_leadership: list[LeadershipMember] = Field(
        default_factory=list,
        description="Leadership/founder names, titles, and LinkedIn profile URLs strictly from the source data.",
    )


class NavigationSelection(BaseModel):
    """Structured output for optional LLM-guided link selection."""

    selected_urls: list[str] = Field(
        default_factory=list,
        description="Ordered subset of candidate URLs most likely to fill missing lead data.",
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of why these URLs were prioritized.",
    )


class PageRecord(BaseModel):
    """Metadata about a single crawled page."""

    url: str
    page_type: str = "other"
    status_code: int | None = None
    fetch_method: Literal["playwright", "httpx"] = "playwright"
    raw_html_chars: int = 0
    clean_chars: int = 0
    blocked: bool = False
    error: str | None = None


class UsageStats(BaseModel):
    """Token optimization and LLM cost metrics for a single domain."""

    raw_html_chars: int = 0
    clean_chars: int = 0
    estimated_raw_tokens: int = 0
    sent_content_tokens: int = 0
    tokens_saved_pct: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    llm_calls: int = 0
    duration_seconds: float = 0.0


class CompanyEnrichment(BaseModel):
    """Final persisted enrichment record for a target domain."""

    domain: str
    status: EnrichmentStatus = "failed"
    company_overview: str = ""
    target_audience_icp: str = ""
    contact_points: list[ContactPoint] = Field(default_factory=list)
    key_leadership: list[LeadershipMember] = Field(default_factory=list)
    company_linkedin_url: str | None = None
    data_confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_breakdown: dict[str, float] = Field(default_factory=dict)
    pages_crawled: list[PageRecord] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    usage_stats: UsageStats = Field(default_factory=UsageStats)
    extracted_at: str = Field(default_factory=utc_now_iso)

    def to_csv_row(self) -> dict[str, str | int | float]:
        """Flatten this enrichment record into a spreadsheet-friendly CSV row."""
        emails = "; ".join(cp.email for cp in self.contact_points)
        leaders = "; ".join(
            f"{m.name} ({m.role})" + (f" [{m.source}]" if m.source != "website" else "")
            for m in self.key_leadership
        )
        linkedin_urls = "; ".join(
            m.linkedin_url for m in self.key_leadership if m.linkedin_url
        )
        crawled_urls = "; ".join(p.url for p in self.pages_crawled if p.status_code and p.status_code < 400)
        return {
            "domain": self.domain,
            "status": self.status,
            "company_overview": self.company_overview,
            "target_audience_icp": self.target_audience_icp,
            "contact_emails": emails,
            "key_leadership": leaders,
            "leadership_linkedin_urls": linkedin_urls,
            "company_linkedin_url": self.company_linkedin_url or "",
            "data_confidence_score": self.data_confidence_score,
            "pages_crawled_count": len(self.pages_crawled),
            "pages_crawled": crawled_urls,
            "tokens_saved_pct": self.usage_stats.tokens_saved_pct,
            "input_tokens": self.usage_stats.input_tokens,
            "output_tokens": self.usage_stats.output_tokens,
            "total_tokens": self.usage_stats.total_tokens,
            "estimated_cost_usd": self.usage_stats.estimated_cost_usd,
            "duration_seconds": self.usage_stats.duration_seconds,
            "errors": " | ".join(self.errors),
            "extracted_at": self.extracted_at,
        }


def compute_confidence_score(
    *,
    homepage_ok: bool,
    extra_pages_ok: int,
    company_overview: str,
    target_audience_icp: str,
    contact_points: list[ContactPoint],
    key_leadership: list[LeadershipMember],
    blocked_count: int = 0,
    failed_pages_count: int = 0,
) -> tuple[float, dict[str, float]]:
    """Compute a transparent, deterministic confidence score in [0.0, 1.0]."""
    breakdown: dict[str, float] = {}

    if homepage_ok:
        breakdown["homepage_fetched"] = 0.20

    if extra_pages_ok > 0:
        breakdown["additional_pages"] = round(min(3, extra_pages_ok) * 0.05, 2)

    overview = company_overview.strip()
    if len(overview) >= 40:
        breakdown["company_overview"] = 0.20
    elif overview:
        breakdown["company_overview"] = 0.10

    icp = target_audience_icp.strip()
    if len(icp) >= 20:
        breakdown["target_audience_icp"] = 0.15
    elif icp:
        breakdown["target_audience_icp"] = 0.08

    if contact_points:
        breakdown["contact_points"] = 0.15

    if key_leadership:
        breakdown["leadership_found"] = 0.10
        if any(m.linkedin_url for m in key_leadership):
            breakdown["leadership_linkedin"] = 0.05

    if blocked_count > 0:
        breakdown["penalty_blocked"] = round(-min(0.30, blocked_count * 0.25), 2)

    if failed_pages_count > 0:
        breakdown["penalty_failed_pages"] = round(-min(0.15, failed_pages_count * 0.05), 2)

    total = max(0.0, min(1.0, round(sum(breakdown.values()), 2)))
    return total, breakdown

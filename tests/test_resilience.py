"""Offline resilience tests: bot-block detection, 404s, timeouts, and LLM failure fallbacks."""

from unittest.mock import AsyncMock, patch

import pytest

from lead_enricher.agent import enrich_domain
from lead_enricher.browser import FetchResult, detect_bot_block
from lead_enricher.config import Settings
from lead_enricher.schemas import ContactPoint, LLMLeadPayload, LeadershipMember


class _FakeFetcher:
    def __init__(self, responses: dict[str, FetchResult]):
        self.responses = responses

    async def new_context(self):
        return None

    async def fetch(self, url: str, *, context=None, max_retries: int = 2) -> FetchResult:
        if url in self.responses:
            return self.responses[url]
        return FetchResult(
            url=url,
            final_url=url,
            status_code=404,
            html="",
            fetch_method="httpx",
            blocked=False,
            error="HTTP 404",
        )


class _FakeLLM:
    def __init__(self, payload: LLMLeadPayload | None = None, should_fail: bool = False):
        self.payload = payload
        self.should_fail = should_fail
        self.model = "gpt-4o-mini"
        self.provider = "openai"

    @property
    def is_configured(self) -> bool:
        return True

    async def extract_lead(self, domain, context_markdown, usage, max_retries=2):
        if self.should_fail:
            raise RuntimeError("Simulated LLM outage")
        usage.add(input_tokens=500, output_tokens=100, cost_usd=0.000135)
        assert self.payload is not None
        return self.payload


def test_detect_bot_block_markers():
    assert detect_bot_block(403, "<html><title>Just a moment...</title>cf-turnstile</html>") is not None
    assert detect_bot_block(429, "Too Many Requests") is not None
    assert detect_bot_block(200, "<html><body><h1>Welcome to Acme</h1><p>Normal page</p></body></html>") is None


@pytest.mark.asyncio
async def test_enrich_domain_handles_blocked_homepage_gracefully():
    fetcher = _FakeFetcher(
        {
            "https://blocked.test/": FetchResult(
                url="https://blocked.test/",
                final_url="https://blocked.test/",
                status_code=403,
                html="<html>Just a moment... cf-browser-verification</html>",
                blocked=True,
                error="anti-bot challenge detected (HTTP 403)",
            )
        }
    )
    settings = Settings(max_pages_per_domain=3, use_search=False)
    with patch("lead_enricher.agent.discover_sitemap_links", new=AsyncMock(return_value=[])):
        result = await enrich_domain("blocked.test", fetcher=fetcher, llm=_FakeLLM(), settings=settings)

    assert result.status == "blocked"
    assert result.data_confidence_score == 0.0
    assert any("anti-bot" in err for err in result.errors)


@pytest.mark.asyncio
async def test_enrich_domain_emits_deterministic_partial_on_llm_failure():
    home_html = """
    <html>
      <head><meta name="description" content="Acme provides reliable API monitoring tools." /></head>
      <body>
        <main><h1>Acme Monitor</h1><p>Track API uptime across regions.</p></main>
        <footer><a href="mailto:hello@acme.test">Email Us</a></footer>
      </body>
    </html>
    """
    fetcher = _FakeFetcher(
        {
            "https://acme.test/": FetchResult(
                url="https://acme.test/",
                final_url="https://acme.test/",
                status_code=200,
                html=home_html,
            )
        }
    )
    settings = Settings(max_pages_per_domain=2, use_search=False)
    with patch("lead_enricher.agent.discover_sitemap_links", new=AsyncMock(return_value=[])):
        result = await enrich_domain(
            "acme.test",
            fetcher=fetcher,
            llm=_FakeLLM(should_fail=True),
            settings=settings,
        )

    assert result.status == "partial"
    assert "API monitoring" in result.company_overview
    assert [c.email for c in result.contact_points] == ["hello@acme.test"]
    assert any("LLM extraction failed" in err for err in result.errors)


@pytest.mark.asyncio
async def test_enrich_domain_happy_path_filters_ungrounded_emails():
    home_html = """
    <html>
      <head><title>Acme</title></head>
      <body>
        <main>
          <h1>Acme Cloud</h1>
          <p>Developer platform for instant databases.</p>
          <a href="/about">About</a>
        </main>
        <footer><a href="mailto:sales@acme.test">Sales</a></footer>
      </body>
    </html>
    """
    about_html = """
    <html><body>
      <main>
        <h1>About Acme</h1>
        <p>Founded by Jane Doe, CEO.</p>
        <a href="https://linkedin.com/in/janedoe">Jane LinkedIn</a>
      </main>
    </body></html>
    """
    fetcher = _FakeFetcher(
        {
            "https://acme.test/": FetchResult(
                url="https://acme.test/",
                final_url="https://acme.test/",
                status_code=200,
                html=home_html,
            ),
            "https://acme.test/about": FetchResult(
                url="https://acme.test/about",
                final_url="https://acme.test/about",
                status_code=200,
                html=about_html,
            ),
        }
    )
    fake_payload = LLMLeadPayload(
        company_overview="Acme Cloud offers instant databases for developers. It removes infrastructure toil.",
        target_audience_icp="Backend developers and engineering teams.",
        contact_points=[
            ContactPoint(email="sales@acme.test", category="sales", source_url="https://acme.test/"),
            # Ungrounded hallucinated email must be filtered out
            ContactPoint(email="hallucinated@acme.test", category="other", source_url="https://acme.test/"),
        ],
        key_leadership=[
            LeadershipMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://linkedin.com/in/janedoe",
                source_url="https://acme.test/about",
                source="website",
            )
        ],
    )
    settings = Settings(max_pages_per_domain=3, use_search=False)
    with patch("lead_enricher.agent.discover_sitemap_links", new=AsyncMock(return_value=[])):
        result = await enrich_domain(
            "acme.test",
            fetcher=fetcher,
            llm=_FakeLLM(payload=fake_payload),
            settings=settings,
        )

    assert result.status == "success"
    emails = [c.email for c in result.contact_points]
    assert "sales@acme.test" in emails
    assert "hallucinated@acme.test" not in emails
    assert result.key_leadership[0].name == "Jane Doe"
    assert result.data_confidence_score >= 0.85
    assert result.usage_stats.total_tokens == 600

"""Offline unit tests for Pydantic schemas, CSV flattening, cost estimation, and confidence scoring."""

from pathlib import Path

from lead_enricher.exporters import write_csv, write_json
from lead_enricher.llm import estimate_cost_usd
from lead_enricher.schemas import (
    CompanyEnrichment,
    ContactPoint,
    LeadershipMember,
    UsageStats,
    compute_confidence_score,
)


def test_contact_point_normalizes_and_validates():
    cp = ContactPoint(email="  Sales@Acme.com ", category="sales", source_url="https://acme.com/contact")
    assert cp.email == "sales@acme.com"


def test_confidence_score_high_on_complete_record():
    score, breakdown = compute_confidence_score(
        homepage_ok=True,
        extra_pages_ok=3,
        company_overview="Acme builds serverless Postgres. Teams deploy in seconds with zero ops.",
        target_audience_icp="Backend developers and startups building scalable web apps.",
        contact_points=[ContactPoint(email="sales@acme.com", category="sales")],
        key_leadership=[
            LeadershipMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://linkedin.com/in/janedoe",
            )
        ],
    )
    assert score == 1.0
    assert breakdown["homepage_fetched"] == 0.20
    assert breakdown["leadership_linkedin"] == 0.05


def test_confidence_score_penalizes_blocked_and_empty():
    score, breakdown = compute_confidence_score(
        homepage_ok=False,
        extra_pages_ok=0,
        company_overview="",
        target_audience_icp="",
        contact_points=[],
        key_leadership=[],
        blocked_count=1,
    )
    assert score == 0.0
    assert breakdown["penalty_blocked"] == -0.25


def test_cost_estimation():
    cost = estimate_cost_usd("gpt-4o-mini", input_tokens=10_000, output_tokens=1_000)
    assert cost > 0
    gemini_cost = estimate_cost_usd("gemini-2.5-flash", input_tokens=10_000, output_tokens=1_000)
    assert gemini_cost > 0
    assert estimate_cost_usd("llama3.1:8b", input_tokens=10_000, output_tokens=1_000, base_url="http://localhost:11434/v1") == 0.0


def test_gemini_provider_resolution():
    from lead_enricher.config import Settings

    settings = Settings(llm_provider="auto", gemini_api_key="test-key", openai_api_key="other-key")
    assert settings.resolve_provider() == ("gemini", "gemini-2.5-flash")

    explicit = Settings(llm_provider="gemini", gemini_api_key="test-key", gemini_model="gemini-2.5-pro")
    assert explicit.resolve_provider() == ("gemini", "gemini-2.5-pro")


def test_exporters_write_json_and_csv(tmp_path: Path):
    record = CompanyEnrichment(
        domain="acme.com",
        status="success",
        company_overview="Acme builds developer tools. It simplifies API testing.",
        target_audience_icp="Software engineers and QA teams.",
        contact_points=[ContactPoint(email="hello@acme.com", category="general", source_url="https://acme.com/")],
        key_leadership=[
            LeadershipMember(
                name="Jane Doe",
                role="CEO",
                linkedin_url="https://linkedin.com/in/janedoe",
                source_url="https://acme.com/about",
            )
        ],
        data_confidence_score=0.95,
        usage_stats=UsageStats(tokens_saved_pct=88.5, input_tokens=1200, output_tokens=180, total_tokens=1380),
    )

    json_path = tmp_path / "out.json"
    csv_path = tmp_path / "out.csv"
    write_json([record], json_path, model="gpt-4o-mini", provider="openai")
    write_csv([record], csv_path)

    assert json_path.exists()
    assert csv_path.exists()
    assert '"domain": "acme.com"' in json_path.read_text(encoding="utf-8")
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "domain,status,company_overview" in csv_text
    assert "hello@acme.com" in csv_text
    assert "88.5" in csv_text

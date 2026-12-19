import json

from conftest import FakeLLM

from lead_enricher.cli import main
from lead_enricher.output import write_csv, write_json
from lead_enricher.pipeline import enrich_domains


async def test_full_run_never_crashes_and_grounds_output(mock_web, settings, tmp_path):
    llm = FakeLLM()
    targets = [mock_web[k] for k in ("acme", "blocked", "missing", "slow", "dead")]
    results = await enrich_domains(targets, settings.with_overrides(max_pages=2), llm)

    assert [r.status for r in results] == ["success", "failed", "failed", "failed", "failed"]
    acme = results[0]
    # First pass read home + about only; the agent loop had to go find the team page.
    assert acme.agent_trace and acme.agent_trace[0].gaps == ["leadership"]
    assert acme.agent_trace[0].decided_by == "llm"
    assert any(p.url.endswith("/company/team") for p in acme.pages)

    names = [p.name for p in acme.leadership]
    assert names == ["Jane Doe", "Rahul Verma", "Priya Nair"]   # "Elon Musk" was dropped
    jane, rahul, _ = acme.leadership
    assert jane.linkedin_url == "https://www.linkedin.com/in/jane-doe-acme"
    assert rahul.linkedin_url == "https://www.linkedin.com/in/rahulverma"  # matched from site
    assert "ceo@acme.test" not in acme.contact_emails
    assert "hello@acme.test" in acme.contact_emails  # footer email, found on every page
    assert acme.company_overview.count(".") == 2
    assert 0 < acme.confidence_score <= 1
    assert acme.usage.llm_calls == 3 and acme.usage.total_tokens > 0
    assert acme.crawl.token_reduction_pct > 50
    assert any("Elon Musk" in w for w in acme.warnings)

    for r in results[1:]:
        assert r.errors and r.errors[0].startswith("homepage unreachable")

    data = json.loads(write_json(results, tmp_path / "o.json").read_text())
    assert len(data) == 5 and data[0]["leadership"][0]["name"] == "Jane Doe"
    assert "Jane Doe (Co-founder & CEO)" in write_csv(results, tmp_path / "o.csv").read_text()


async def test_no_llm_mode_returns_deterministic_fields(mock_web, settings):
    [res] = await enrich_domains([mock_web["acme"]], settings, None)
    assert res.status == "partial"
    assert "sales@acme.test" in res.contact_emails
    assert res.crawl.pages_ok >= 4


def test_cli_end_to_end_without_llm(mock_web, tmp_path):
    out = tmp_path / "out.json"
    code = main([mock_web["acme"], mock_web["dead"], "--no-llm", "--render", "never",
                 "--search", "none", "-o", str(out), "--csv", "", "--env-file", ""])
    assert code == 0
    rows = json.loads(out.read_text())
    assert [r["status"] for r in rows] == ["partial", "failed"]


async def test_domain_timeout_keeps_best_result_so_far(mock_web, settings):
    """A rate-limited LLM queue can stall the agent loop; the first extraction must survive."""
    import asyncio

    class StallsAfterFirstCall(FakeLLM):
        async def structured(self, system, user, schema, name):  # type: ignore[override]
            if self.calls:
                await asyncio.sleep(60)
            # Hide the team page's leaders so the agent loop has a gap to chase.
            return await super().structured(system, user.replace("Jane Doe", "J. D."),
                                            schema, name)

    s = settings.with_overrides(domain_timeout=3, max_pages=2)
    [acme] = await enrich_domains([mock_web["acme"]], s, StallsAfterFirstCall())

    assert "timed out" in acme.errors[0]
    assert acme.status == "partial"
    assert acme.company_overview and acme.target_audience
    assert "hello@acme.test" in acme.contact_emails
    assert acme.confidence_score > 0

from lead_enricher.cleaner import LinkedInLink, PageSignals
from lead_enricher.extractor import ground
from lead_enricher.llm.schema import strict_json_schema
from lead_enricher.models import CompanyExtraction, LeaderLLM, normalize_linkedin


def _walk_objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _walk_objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_objects(v)


def test_strict_schema_is_openai_strict_compatible():
    schema = strict_json_schema(CompanyExtraction)
    objects = list(_walk_objects(schema))
    assert len(objects) >= 2  # root + LeaderLLM
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    assert "default" not in str(schema)


def test_validators_clean_llm_output():
    ex = CompanyExtraction(
        company_name=None,
        company_overview="One. Two. Three.",
        target_audience="Developers",
        contact_emails=["MAILTO:Sales@X.com", "not-an-email", "sales@x.com"],
        leadership=[LeaderLLM(name="  Ada   Lovelace ", role=None,
                              linkedin_url="linkedin.com/in/ada?trk=1")],
        confidence_score=1.7,
        confidence_rationale="",
    )
    assert ex.company_overview == "One. Two."
    assert ex.contact_emails == ["sales@x.com"]
    assert ex.confidence_score == 1.0
    assert ex.leadership[0].name == "Ada Lovelace"
    assert ex.leadership[0].linkedin_url == "https://www.linkedin.com/in/ada"
    assert normalize_linkedin("https://example.com/in/ada") is None


def test_grounding_drops_hallucinations_and_attaches_site_linkedin():
    signals = PageSignals(emails={"hello@acme.com", "jobs@acme.com"})
    url = "https://www.linkedin.com/in/jane-doe-acme"
    signals.linkedin[url] = LinkedInLink(url, "LinkedIn", "Jane Doe Co-founder & CEO", "person")
    ex = CompanyExtraction(
        company_name="Acme", company_overview="A. B.", target_audience="Devs",
        contact_emails=["hello@acme.com", "ceo@acme.com"],
        leadership=[LeaderLLM(name="Jane Doe", role="CEO", linkedin_url=None),
                    LeaderLLM(name="Made Up", role="CFO",
                              linkedin_url="https://www.linkedin.com/in/made-up")],
        confidence_score=0.9, confidence_rationale="",
    )
    rep = ground(ex, "Our team: Jane Doe, CEO.", signals, "acme.com")
    assert [p.name for p in rep.leaders] == ["Jane Doe"]
    assert rep.leaders[0].linkedin_url == url and rep.leaders[0].linkedin_source == "website"
    assert rep.dropped_leaders == ["Made Up"]
    assert rep.dropped_emails == ["ceo@acme.com"]
    assert set(rep.emails) == {"hello@acme.com", "jobs@acme.com"}

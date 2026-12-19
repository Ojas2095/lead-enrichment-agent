from lead_enricher.pipeline import enrich_domains
from lead_enricher.search import (
    DuckDuckGoBackend,
    SearchHit,
    discover_leaders,
    find_linkedin,
    parse_profile_title,
    verify_hit,
)


class FakeSearch:
    name = "fake"

    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    async def search(self, query):
        self.queries.append(query)
        return self.hits


def test_verify_hit_requires_matching_name_and_profile_url():
    good = SearchHit("https://in.linkedin.com/in/rahul-verma-12ab", "Rahul Verma - Acme | LinkedIn",
                     "CTO at Acme")
    expected = ("https://www.linkedin.com/in/rahul-verma-12ab", 3)
    assert verify_hit("Rahul Verma", "Acme", good) == expected
    wrong_person = SearchHit("https://www.linkedin.com/in/rahul-sharma", "Rahul Sharma", "")
    assert verify_hit("Rahul Verma", "Acme", wrong_person) == (None, 0)
    company_page = SearchHit("https://www.linkedin.com/company/acme", "Rahul Verma at Acme", "")
    assert verify_hit("Rahul Verma", "Acme", company_page) == (None, 0)


def test_parse_profile_title():
    assert parse_profile_title("Jane Doe - Co-founder & CEO - Acme | LinkedIn") == (
        "Jane Doe", "Co-founder & CEO - Acme")
    assert parse_profile_title("Top 10 API tools | LinkedIn") is None


async def test_find_linkedin_prefers_hit_mentioning_company():
    backend = FakeSearch([
        SearchHit("https://www.linkedin.com/in/janedoe", "Jane Doe - Designer", "Paris"),
        SearchHit("https://www.linkedin.com/in/jane-doe-acme", "Jane Doe - CEO - Acme", ""),
    ])
    assert await find_linkedin(backend, "Jane Doe", "Acme") == \
        "https://www.linkedin.com/in/jane-doe-acme"


async def test_discover_leaders_filters_non_leaders_and_other_companies():
    backend = FakeSearch([
        SearchHit("https://www.linkedin.com/in/pc",
                  "Paul Smith - Co-founder & CEO - Acme | LinkedIn", ""),
        SearchHit("https://www.linkedin.com/in/x", "Sam Lee - Engineer - Acme | LinkedIn", ""),
        SearchHit("https://www.linkedin.com/in/y", "Ann Bell - CEO - Globex | LinkedIn", ""),
        SearchHit("https://acme.com/team", "Acme team", "founder"),
    ])
    assert await discover_leaders(backend, "Acme") == [
        ("Paul Smith", "Co-founder & CEO", "https://www.linkedin.com/in/pc")]


def test_duckduckgo_result_parsing():
    import asyncio

    html = ('<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg='
            'https%3A%2F%2Fwww.linkedin.com%2Fin%2Fjane-doe&rut=x">Jane Doe - CEO - Acme</a>'
            '<a class="result__snippet">Jane leads Acme</a></div>')

    class Resp:
        text = html

        def raise_for_status(self):
            pass

    class Client:
        async def post(self, *a, **k):
            return Resp()

    hits = asyncio.run(DuckDuckGoBackend(Client()).search("q"))
    assert hits[0].url == "https://www.linkedin.com/in/jane-doe"
    assert "Jane leads Acme" in hits[0].snippet


async def test_pipeline_uses_search_for_missing_profiles(mock_web, settings):
    from conftest import FakeLLM

    from lead_enricher import pipeline

    backend = FakeSearch([SearchHit("https://www.linkedin.com/in/priya-nair-acme",
                                    "Priya Nair - VP of Sales - Acme | LinkedIn", "")])
    original = pipeline.DomainRun.__init__

    def patched(self, *a, **k):
        original(self, *a, **k)
        self.search = backend

    pipeline.DomainRun.__init__ = patched
    try:
        [res] = await enrich_domains([mock_web["acme"]], settings, FakeLLM())
    finally:
        pipeline.DomainRun.__init__ = original
    priya = next(p for p in res.leadership if p.name == "Priya Nair")
    assert priya.linkedin_url == "https://www.linkedin.com/in/priya-nair-acme"
    assert priya.linkedin_source == "search" and priya.source == "website"

from conftest import ACME

from lead_enricher.cleaner import (
    dedupe_across_pages,
    estimate_tokens,
    extract_signals,
    html_to_markdown,
)


def test_markdown_strips_boilerplate_and_keeps_content():
    md = html_to_markdown(ACME["/"])
    assert "API testing platform" in md
    assert "Title: Acme" in md
    for noise in ("Log in", "cookies", "<script", "svg", "All rights reserved", "color:red"):
        assert noise not in md


def test_markdown_is_much_smaller_than_html():
    html = ACME["/company/team"]
    md = html_to_markdown(html)
    assert estimate_tokens(md) < estimate_tokens(html) * 0.5
    assert "Jane Doe" in md and "Co-founder & CEO" in md


def test_signals_from_footer_mailto_obfuscation_and_linkedin():
    sig = extract_signals(ACME["/contact"], "http://x.test/contact")
    assert {"hello@acme.test", "support@acme.test", "sales@acme.test"} <= sig.emails
    assert not any("sentry" in e or "2x" in e for e in sig.emails)
    team = extract_signals(ACME["/company/team"], "http://x.test/company/team")
    url = "https://www.linkedin.com/in/jane-doe-acme"
    assert url in team.linkedin  # normalised: country subdomain + tracking query removed
    assert "Jane Doe" in team.linkedin[url].context
    assert team.linkedin["https://www.linkedin.com/company/acme-test"].kind == "company"


def test_cross_page_dedupe_removes_repeated_lines():
    line = "Trusted by over 10,000 developer teams worldwide"
    a, b = dedupe_across_pages([f"Intro\n{line}", f"Other\n{line}"])
    assert line in a and line not in b

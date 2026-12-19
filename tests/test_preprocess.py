"""Offline unit tests for pre-clean signal extraction, DOM cleanup, dedup, and token budgets."""

from lead_enricher.preprocess import (
    PreprocessedPage,
    assemble_domain_context,
    deduplicate_across_pages,
    estimate_tokens,
    preprocess_html,
    truncate_to_token_budget,
)

SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Acme Cloud — Developer Database</title>
  <meta name="description" content="Managed Postgres platform for modern web teams." />
  <style>.hero { color: red; font-size: 42px; }</style>
  <script>
    const fakeEmail = "ignore-script@acme.com";
    console.log("tracking payload " + "x".repeat(500));
  </script>
</head>
<body>
  <div class="cookie-consent-banner">Accept all cookies to continue browsing our site!</div>
  <nav>
    <a href="/features">Features</a>
    <a href="/pricing">Pricing</a>
  </nav>
  <main>
    <h1>Build faster with Acme Cloud</h1>
    <p>Acme Cloud provides instant serverless Postgres databases for engineering teams.</p>
    <svg><path d="M0 0 L100 100 Z"/></svg>
    <section>
      <h2>Leadership</h2>
      <div>Jane Doe, CEO &amp; Co-Founder - <a href="https://www.linkedin.com/in/janedoe?trk=123">LinkedIn</a></div>
    </section>
  </main>
  <footer>
    <a href="mailto:sales@acme.com?subject=Hello">Contact Sales</a>
    <a href="mailto:noreply@acme.com">No Reply</a>
    <a href="https://linkedin.com/company/acme-cloud/">Acme LinkedIn</a>
    <span>support@acme.com</span>
  </footer>
</body>
</html>
"""


def test_preprocess_extracts_footer_signals_and_strips_bloat():
    page = preprocess_html(SAMPLE_HTML, url="https://acme.com/", page_type="homepage")

    emails = {e.email for e in page.emails}
    assert "sales@acme.com" in emails
    assert "support@acme.com" in emails
    assert "noreply@acme.com" not in emails
    assert "ignore-script@acme.com" not in emails

    profiles = [p.url for p in page.linkedin_profiles]
    assert profiles == ["https://www.linkedin.com/in/janedoe"]
    assert "Jane Doe" in page.linkedin_profiles[0].context
    assert page.linkedin_company_urls == ["https://linkedin.com/company/acme-cloud"]

    assert page.title == "Acme Cloud — Developer Database"
    assert "Managed Postgres" in page.meta_description

    # Bloated/non-content elements must not leak into cleaned markdown
    md = page.clean_markdown
    assert "tracking payload" not in md
    assert "M0 0 L100 100" not in md
    assert "Accept all cookies" not in md
    assert ".hero" not in md
    assert "Build faster with Acme Cloud" in md


def test_deduplicate_across_pages_removes_repeated_boilerplate():
    shared_footer = "Copyright 2026 Acme Cloud Inc. All rights reserved worldwide."
    pages = [
        PreprocessedPage(
            url="https://acme.com/",
            page_type="homepage",
            clean_markdown=f"Homepage unique copy.\n{shared_footer}",
        ),
        PreprocessedPage(
            url="https://acme.com/about",
            page_type="about",
            clean_markdown=f"About page unique copy.\n{shared_footer}",
        ),
    ]
    deduplicate_across_pages(pages)
    assert shared_footer in pages[0].clean_markdown
    assert shared_footer not in pages[1].clean_markdown


def test_token_budget_truncation_and_context_assembly():
    long_text = "\n".join(f"Paragraph line {i}: serverless database platform details." for i in range(400))
    truncated = truncate_to_token_budget(long_text, max_tokens=150)
    assert estimate_tokens(truncated) <= 180
    assert "[...truncated for token budget...]" in truncated

    pages = [
        PreprocessedPage(url="https://acme.com/", page_type="homepage", clean_markdown="Home content."),
        PreprocessedPage(url="https://acme.com/team", page_type="team", clean_markdown="Team content."),
    ]
    ctx = assemble_domain_context(pages, max_domain_tokens=1000)
    assert "DETERMINISTIC SIGNALS" in ctx
    assert "PAGE [HOMEPAGE]" in ctx
    assert "PAGE [TEAM]" in ctx

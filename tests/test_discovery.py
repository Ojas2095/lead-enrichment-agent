"""Offline unit tests for domain normalization, link discovery, and sitemap parsing."""

from lead_enricher.discovery import (
    canonicalize_url,
    discover_links_from_html,
    is_same_site,
    normalize_domain,
    parse_sitemap_xml,
)


def test_normalize_domain_variants():
    assert normalize_domain("https://www.Postman.com/pricing/") == "postman.com"
    assert normalize_domain("http://supabase.com") == "supabase.com"
    assert normalize_domain("  vapi.ai/docs  ") == "vapi.ai"
    assert normalize_domain("www.example.io:443/about") == "example.io"
    assert normalize_domain("") == ""


def test_is_same_site():
    assert is_same_site("postman.com", "postman.com")
    assert is_same_site("www.postman.com", "postman.com")
    assert is_same_site("blog.postman.com", "postman.com")
    assert not is_same_site("notpostman.com", "postman.com")
    assert not is_same_site("linkedin.com", "postman.com")


def test_canonicalize_url_strips_tracking_and_rejects_noise():
    assert (
        canonicalize_url("/about/?utm_source=twitter&ref=abc#team", "https://acme.com/")
        == "https://acme.com/about"
    )
    assert canonicalize_url("mailto:sales@acme.com", "https://acme.com/") is None
    assert canonicalize_url("#pricing", "https://acme.com/") is None
    assert canonicalize_url("/deck.pdf", "https://acme.com/") is None
    assert canonicalize_url("javascript:void(0)", "https://acme.com/") is None


def test_discover_links_ranks_high_signal_pages_first():
    html = """
    <html><body>
      <a href="/login">Login</a>
      <a href="https://twitter.com/acme">Twitter</a>
      <a href="/blog/2024/01/some-post">Old Post</a>
      <a href="/pricing">Pricing</a>
      <a href="/about">About Us</a>
      <a href="/team">Meet the Team</a>
      <a href="/contact">Contact Sales</a>
      <a href="/assets/whitepaper.pdf">Whitepaper</a>
    </body></html>
    """
    links = discover_links_from_html(html, base_url="https://acme.com/", root_domain="acme.com")
    urls = [link.url for link in links]

    assert "https://acme.com/team" in urls
    assert "https://acme.com/about" in urls
    assert "https://acme.com/contact" in urls
    assert "https://acme.com/login" not in urls
    assert "https://twitter.com/acme" not in urls
    assert "https://acme.com/assets/whitepaper.pdf" not in urls
    # Team/about/contact must outrank blog/pricing
    assert urls.index("https://acme.com/team") < urls.index("https://acme.com/pricing")


def test_parse_sitemap_xml_extracts_high_signal_urls():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://acme.com/</loc></url>
      <url><loc>https://acme.com/about</loc></url>
      <url><loc>https://acme.com/contact</loc></url>
      <url><loc>https://acme.com/blog/2024/01/news</loc></url>
      <url><loc>https://other.com/about</loc></url>
    </urlset>
    """
    links = parse_sitemap_xml(xml, "acme.com")
    urls = [link.url for link in links]
    assert "https://acme.com/about" in urls
    assert "https://acme.com/contact" in urls
    assert "https://other.com/about" not in urls
    assert "https://acme.com/" not in urls

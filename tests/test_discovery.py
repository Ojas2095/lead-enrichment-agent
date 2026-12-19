from lead_enricher.discovery import (
    extract_links,
    normalize_url,
    parse_sitemap,
    plan_pages,
    rank_candidates,
    same_site,
    score_url,
)

BASE = "https://acme.com"


def test_same_site_handles_www_and_subdomains():
    assert same_site("https://www.acme.com/about", BASE)
    assert same_site("https://blog.acme.com/x", BASE)
    assert not same_site("https://acme.co/about", BASE)
    assert not same_site("mailto:a@acme.com", BASE)


def test_normalize_url_drops_fragments_queries_and_trailing_slash():
    assert normalize_url("https://Acme.com/about/?utm=1#team") == "https://acme.com/about"


def test_scoring_prefers_team_and_penalises_noise():
    assert score_url(f"{BASE}/company/leadership")[0] == "team"
    assert score_url(f"{BASE}/contact")[0] == "contact"
    assert score_url(f"{BASE}/about")[1] > score_url(f"{BASE}/de/about")[1]
    assert score_url(f"{BASE}/blog/2023/05/some-post")[1] <= 0


def test_extract_links_filters_assets_auth_and_external():
    html = """<a href="/about">About</a><a href="/login">Login</a><a href="/logo.png">x</a>
              <a href="https://twitter.com/acme">t</a><a href="#top">top</a>
              <a href="/about#mission">About again</a>"""
    links = extract_links(html, BASE + "/")
    assert links == [(BASE + "/about", "About")]


def test_plan_covers_each_key_category_before_filling():
    links = [(f"{BASE}/about", "About"), (f"{BASE}/team", "Team"), (f"{BASE}/contact", "Contact"),
             (f"{BASE}/pricing", "Pricing"), (f"{BASE}/careers", "Careers")]
    ranked = rank_candidates(links, [], BASE, exclude=set())
    plan = plan_pages(ranked, 4)
    assert {c.category for c in plan} == {"about", "team", "contact", "pricing"}


def test_guesses_only_used_when_nothing_better():
    ranked = rank_candidates([(f"{BASE}/company/about-us", "About")], [], BASE, exclude=set())
    plan = plan_pages(ranked, 3)
    assert plan[0].url == f"{BASE}/company/about-us"
    assert sum(1 for c in plan if c.category == "about") == 1


def test_sitemap_index_and_pages():
    xml = (f"<sitemapindex><sitemap><loc>{BASE}/sitemap-pages.xml</loc></sitemap></sitemapindex>"
           f"<urlset><url><loc>{BASE}/team/</loc></url><url><loc>https://other.com/x</loc></url>"
           "</urlset>")
    pages, children = parse_sitemap(xml, BASE)
    assert children == [f"{BASE}/sitemap-pages.xml"]
    assert pages == [f"{BASE}/team"]

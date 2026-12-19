"""Internal link discovery, canonicalization, URL scoring, and sitemap lookup."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urldefrag, urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup

SKIP_EXTENSIONS = frozenset(
    {
        ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
        ".zip", ".tar", ".gz", ".mp4", ".mp3", ".webm", ".woff", ".woff2",
        ".ttf", ".css", ".js", ".json", ".xml", ".csv",
    }
)

SKIP_QUERY_KEYS = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "ref", "fbclid", "gclid"}
)

# Paths that rarely add enrichment signal and waste crawl budget
LOW_VALUE_PATTERNS = re.compile(
    r"/(login|signin|sign-in|signup|sign-up|register|auth|oauth|dashboard|app|status|changelog|"
    r"blog/page|tag/|category/|author/|search|cart|checkout|download|events|webinars|press-kit|"
    r"docs/|api/|reference/|tutorials/|community/forum)",
    re.IGNORECASE,
)

# Priority keywords -> (page_type, base_score)
PATH_PRIORITY_RULES: tuple[tuple[re.Pattern[str], str, int], ...] = (
    (re.compile(r"/(team|leadership|founders|people|executives|management|board)\b", re.I), "team", 100),
    (re.compile(r"/(about|about-us|company|who-we-are|our-story|mission)\b", re.I), "about", 95),
    (re.compile(r"/(contact|contact-us|get-in-touch|talk-to-us|sales|demo)\b", re.I), "contact", 90),
    (re.compile(r"/(pricing|plans|enterprise)\b", re.I), "pricing", 75),
    (re.compile(r"/(security|trust|compliance|support|help)\b", re.I), "support", 70),
    (re.compile(r"/(careers|jobs|join-us)\b", re.I), "careers", 65),
    (re.compile(r"/(product|products|platform|features|solutions|overview)\b", re.I), "product", 60),
    (re.compile(r"/(legal|privacy|terms|imprint|impressum)\b", re.I), "legal", 55),
    (re.compile(r"/(press|newsroom|media)\b", re.I), "press", 50),
)

ANCHOR_HINTS: tuple[tuple[re.Pattern[str], str, int], ...] = (
    (re.compile(r"\b(team|leadership|founders?)\b", re.I), "team", 35),
    (re.compile(r"\b(about|company|our story)\b", re.I), "about", 30),
    (re.compile(r"\b(contact|sales|get in touch|support)\b", re.I), "contact", 30),
    (re.compile(r"\b(pricing|plans|enterprise)\b", re.I), "pricing", 15),
    (re.compile(r"\b(security|trust|careers|privacy|terms)\b", re.I), "support", 10),
)


@dataclass(slots=True, frozen=True)
class DiscoveredLink:
    """A canonicalized, scored internal URL candidate."""

    url: str
    page_type: str
    score: int
    anchor_text: str = ""


def normalize_domain(raw: str) -> str:
    """Normalize arbitrary user input (`https://www.Foo.com/bar`) to bare host (`foo.com`)."""
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    host = parsed.netloc or parsed.path.split("/", 1)[0]
    host = host.split(":", 1)[0].strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def is_same_site(url_host: str, root_domain: str) -> bool:
    """Return True if `url_host` matches `root_domain` or is one of its subdomains."""
    host = url_host.lower().split(":", 1)[0].strip(".")
    root = normalize_domain(root_domain)
    if not host or not root:
        return False
    return host == root or host.endswith(f".{root}")


def canonicalize_url(raw_url: str, base_url: str) -> str | None:
    """Resolve relative links, strip fragments/tracking params, and reject non-HTTP URLs."""
    if not raw_url:
        return None
    stripped = raw_url.strip()
    if stripped.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
        return None

    joined = urljoin(base_url, stripped)
    joined, _ = urldefrag(joined)
    parsed = urlparse(joined)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    path = parsed.path or "/"
    lower_path = path.lower()
    if any(lower_path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return None

    # Drop tracking query parameters
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in SKIP_QUERY_KEYS
    ]
    query = urlencode(query_pairs)

    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", query, ""))


def classify_and_score_url(url: str, anchor_text: str = "") -> tuple[str, int]:
    """Assign a page type and relevance score to an internal URL."""
    parsed = urlparse(url)
    path = parsed.path or "/"

    if path == "/":
        return ("homepage", 10)

    if LOW_VALUE_PATTERNS.search(path):
        return ("low_value", 0)

    # Penalize very deep paths (e.g. /blog/2024/01/post-slug)
    depth = len([seg for seg in path.split("/") if seg])
    score = max(0, 20 - max(0, depth - 2) * 8)
    page_type = "other"

    for pattern, p_type, base_score in PATH_PRIORITY_RULES:
        if pattern.search(path):
            page_type = p_type
            score = base_score - max(0, depth - 1) * 5
            break

    hint = anchor_text.strip()
    if hint:
        for pattern, p_type, bonus in ANCHOR_HINTS:
            if pattern.search(hint):
                if page_type == "other":
                    page_type = p_type
                score += bonus
                break

    if parsed.query:
        score -= 10

    return (page_type, max(0, score))


def discover_links_from_html(
    html: str,
    base_url: str,
    root_domain: str,
    exclude_urls: set[str] | None = None,
) -> list[DiscoveredLink]:
    """Extract, canonicalize, filter, and rank same-site links from raw HTML."""
    soup = BeautifulSoup(html, "lxml")
    excluded = exclude_urls or set()
    best_by_url: dict[str, DiscoveredLink] = {}

    for tag in soup.find_all("a", href=True):
        canonical = canonicalize_url(str(tag["href"]), base_url)
        if not canonical or canonical in excluded:
            continue

        parsed = urlparse(canonical)
        if not is_same_site(parsed.netloc, root_domain):
            continue

        # Skip deep blog subdomains or documentation portals unless scored high
        if parsed.netloc.startswith(("docs.", "status.", "app.", "console.", "dashboard.")):
            continue

        anchor_text = " ".join(tag.get_text(" ", strip=True).split())[:80]
        page_type, score = classify_and_score_url(canonical, anchor_text)
        if score <= 0 or page_type == "homepage":
            continue

        candidate = DiscoveredLink(url=canonical, page_type=page_type, score=score, anchor_text=anchor_text)
        prev = best_by_url.get(canonical)
        if prev is None or candidate.score > prev.score:
            best_by_url[canonical] = candidate

    return sorted(best_by_url.values(), key=lambda item: (-item.score, len(item.url), item.url))


async def discover_sitemap_links(
    root_domain: str,
    *,
    timeout_seconds: float = 8.0,
    user_agent: str = "lead-enrichment-agent/0.1",
    max_urls: int = 20,
) -> list[DiscoveredLink]:
    """Fetch `/sitemap.xml` opportunistically to surface high-signal pages (about/team/contact)."""
    sitemap_url = f"https://{normalize_domain(root_domain)}/sitemap.xml"
    try:
        async with httpx.AsyncClient(
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        ) as client:
            resp = await client.get(sitemap_url)
            if resp.status_code != 200 or len(resp.content) > 2_000_000:
                return []
            xml_text = resp.text
    except Exception:
        return []

    return parse_sitemap_xml(xml_text, root_domain, max_urls=max_urls)


def parse_sitemap_xml(xml_text: str, root_domain: str, max_urls: int = 20) -> list[DiscoveredLink]:
    """Parse sitemap XML text and return ranked high-signal internal links."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    discovered: dict[str, DiscoveredLink] = {}
    for elem in root.iter():
        if elem.tag.endswith("loc") and elem.text:
            canonical = canonicalize_url(elem.text.strip(), f"https://{normalize_domain(root_domain)}/")
            if not canonical:
                continue
            parsed = urlparse(canonical)
            if not is_same_site(parsed.netloc, root_domain):
                continue
            page_type, score = classify_and_score_url(canonical)
            if score >= 50 and page_type != "homepage":
                prev = discovered.get(canonical)
                if prev is None or score > prev.score:
                    discovered[canonical] = DiscoveredLink(url=canonical, page_type=page_type, score=score)

    ranked = sorted(discovered.values(), key=lambda item: (-item.score, len(item.url), item.url))
    return ranked[:max_urls]

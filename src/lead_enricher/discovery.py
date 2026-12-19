"""Subpage discovery: find the pages most likely to hold company, team, contact and pricing info.

Candidates come from three sources, then get scored and de-duplicated:

1. Links on the homepage (anchor text + URL path keywords).
2. ``sitemap.xml`` (catches pages linked only from JS menus).
3. Conventional paths (/about, /team, /company, /contact, /pricing) as a last resort -
   a 404 there is expected and handled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup

# category -> (weight, URL/anchor keywords)
CATEGORIES: dict[str, tuple[int, tuple[str, ...]]] = {
    "team": (12, ("team", "leadership", "founders", "people", "management", "our-team",
                  "who-we-are", "meet-the")),
    "about": (10, ("about", "about-us", "our-story", "story", "mission", "company")),
    "contact": (9, ("contact", "contact-us", "support", "get-in-touch", "sales", "talk-to")),
    "pricing": (7, ("pricing", "plans", "price")),
    "press": (3, ("press", "newsroom", "media-kit", "news")),
    "careers": (2, ("careers", "jobs")),
}
CATEGORY_PRIORITY = ["home", "about", "team", "contact", "pricing", "press", "careers", "other"]

FALLBACK_PATHS = ["/about", "/about-us", "/company", "/team", "/contact", "/pricing"]

_SKIP_PATH = re.compile(
    r"/(login|log-in|signin|sign-in|signup|sign-up|register|logout|cart|checkout|account|"
    r"legal|privacy|terms|cookie|gdpr|dpa|security\.txt|status|cdn-cgi|wp-admin|feed|rss|"
    r"docs?|api-reference|changelog|tag|tags|category|author)(/|$)",
    re.IGNORECASE,
)
_SKIP_EXT = re.compile(
    r"\.(png|jpe?g|gif|svg|webp|ico|pdf|zip|gz|mp4|mov|webm|mp3|css|js|json|xml|txt|woff2?)$",
    re.IGNORECASE,
)
_LOCALE_PREFIX = re.compile(r"^/(?!en(?:-[a-z]{2})?/)[a-z]{2}(?:-[a-z]{2})?/", re.IGNORECASE)
_DATED_POST = re.compile(r"/20\d\d/|/blog/.+", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    url: str
    anchor: str
    score: int
    category: str
    source: str  # "home" | "sitemap" | "guess" | "page"


def registrable_host(host: str) -> str:
    host = host.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def same_site(url: str, base_url: str) -> bool:
    a, b = urlsplit(url), urlsplit(base_url)
    if a.scheme not in ("http", "https"):
        return False
    ha, hb = registrable_host(a.netloc), registrable_host(b.netloc)
    if a.port != b.port and (a.port or b.port) and ha in ("localhost", "127.0.0.1"):
        return False
    return ha == hb or ha.endswith("." + hb)


def normalize_url(url: str) -> str:
    url, _ = urldefrag(url)
    parts = urlsplit(url)
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if len(path) > 1:
        path = path.rstrip("/")
    # Drop tracking-style query strings; content pages rarely need them.
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))


def categorize(url: str, anchor: str = "") -> tuple[str, int]:
    path = urlsplit(url).path.lower()
    text = anchor.lower()
    if path in ("", "/"):
        return "home", 0
    best_cat, best_score = "other", 0
    segments = [s for s in path.split("/") if s]
    for cat, (weight, keywords) in CATEGORIES.items():
        score = 0
        for kw in keywords:
            if any(seg == kw or seg.startswith(kw + "-") or seg.endswith("-" + kw)
                   for seg in segments):
                score = max(score, weight + 2)
            elif kw in path:
                score = max(score, weight)
            if re.search(rf"\b{re.escape(kw.replace('-', ' '))}\b", text):
                score = max(score, weight + 1)
        if score > best_score:
            best_cat, best_score = cat, score
    return best_cat, best_score


def score_url(url: str, anchor: str = "") -> tuple[str, int]:
    category, score = categorize(url, anchor)
    path = urlsplit(url).path
    if score == 0:
        return category, 0
    depth = len([s for s in path.split("/") if s])
    score -= max(0, depth - 2) * 2          # deep pages are usually articles
    if _LOCALE_PREFIX.match(path):
        score -= 6                          # /de/about duplicates /about
    if _DATED_POST.search(path) and category not in ("team", "about"):
        score -= 6
    return category, score


def extract_links(html: str, page_url: str) -> list[tuple[str, str]]:
    """Return (absolute_url, anchor_text) for every same-site, crawlable link on the page."""
    soup = BeautifulSoup(html, "lxml")
    base_tag = soup.find("base", href=True)
    base = urljoin(page_url, str(base_tag["href"])) if base_tag else page_url
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#", "data:")):
            continue
        absolute = normalize_url(urljoin(base, href))
        if not same_site(absolute, page_url):
            continue
        path = urlsplit(absolute).path
        if _SKIP_EXT.search(path) or _SKIP_PATH.search(path):
            continue
        if absolute in seen:
            continue
        seen.add(absolute)
        anchor = " ".join(a.get_text(" ", strip=True).split())[:80]
        if not anchor:
            anchor = str(a.get("aria-label") or a.get("title") or "")[:80]
        out.append((absolute, anchor))
    return out


def parse_sitemap(xml: str, base_url: str, limit: int = 2000) -> tuple[list[str], list[str]]:
    """Return (page_urls, child_sitemap_urls) from a sitemap or sitemap index."""
    locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml, flags=re.IGNORECASE)[:limit]
    pages, children = [], []
    for loc in locs:
        loc = loc.replace("&amp;", "&")
        if not same_site(loc, base_url):
            continue
        if loc.lower().endswith(".xml") or "sitemap" in loc.lower().rsplit("/", 1)[-1]:
            children.append(loc)
        else:
            pages.append(normalize_url(loc))
    return pages, children


def rank_candidates(
    home_links: list[tuple[str, str]],
    sitemap_urls: list[str],
    base_url: str,
    exclude: set[str],
) -> list[Candidate]:
    pool: dict[str, Candidate] = {}

    def add(url: str, anchor: str, source: str, bonus: int) -> None:
        url = normalize_url(url)
        if url in exclude:
            return
        category, score = score_url(url, anchor)
        if score <= 0:
            return
        cand = Candidate(url, anchor, score + bonus, category, source)
        if url not in pool or pool[url].score < cand.score:
            pool[url] = cand

    for url, anchor in home_links:
        add(url, anchor, "home", 2)            # linked from homepage = likely canonical
    for url in sitemap_urls:
        add(url, "", "sitemap", 0)
    root = f"{urlsplit(base_url).scheme}://{urlsplit(base_url).netloc}"
    for path in FALLBACK_PATHS:
        add(root + path, "", "guess", -3)       # only wins if nothing better exists
    return sorted(pool.values(), key=lambda c: (-c.score, len(c.url)))


def plan_pages(candidates: list[Candidate], budget: int) -> list[Candidate]:
    """Pick up to `budget` pages: best page per key category first, then fill by score."""
    if budget <= 0:
        return []
    chosen: list[Candidate] = []
    guessed_categories: set[str] = set()
    for cat in ("about", "team", "contact", "pricing"):
        best = next((c for c in candidates if c.category == cat), None)
        if best and len(chosen) < budget:
            chosen.append(best)
            if best.source == "guess":
                guessed_categories.add(cat)
    for cand in candidates:
        if len(chosen) >= budget:
            break
        if cand in chosen:
            continue
        # Don't spend budget on more blind guesses for a category we already cover.
        if cand.source == "guess" and any(c.category == cand.category for c in chosen):
            continue
        chosen.append(cand)
    return chosen


def page_category(url: str) -> str:
    return categorize(url)[0]

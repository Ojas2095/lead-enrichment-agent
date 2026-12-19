"""Bonus: find LinkedIn profiles for leaders the website didn't link to.

Providers: Tavily (API key), SerpAPI (API key), or DuckDuckGo's HTML endpoint (no key,
best-effort). Every hit is verified before use: it must be a linkedin.com/in/ profile whose
URL slug or result title contains the person's first and last name. Unverified hits are
discarded, so a wrong person is far less likely than no answer.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import parse_qs, unquote, urlsplit

import httpx
from bs4 import BeautifulSoup

from .config import Settings
from .extractor import _fold, _name_tokens
from .models import normalize_linkedin

log = logging.getLogger(__name__)


@dataclass
class SearchHit:
    url: str
    title: str
    snippet: str


class SearchBackend(Protocol):
    name: str

    async def search(self, query: str) -> list[SearchHit]: ...


class TavilyBackend:
    name = "tavily"

    def __init__(self, client: httpx.AsyncClient, api_key: str) -> None:
        self.client, self.api_key = client, api_key

    async def search(self, query: str) -> list[SearchHit]:
        resp = await self.client.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"query": query, "max_results": 5, "include_domains": ["linkedin.com"]},
            timeout=20,
        )
        resp.raise_for_status()
        return [SearchHit(r.get("url", ""), r.get("title", ""), r.get("content", ""))
                for r in resp.json().get("results", [])]


class SerpApiBackend:
    name = "serpapi"

    def __init__(self, client: httpx.AsyncClient, api_key: str) -> None:
        self.client, self.api_key = client, api_key

    async def search(self, query: str) -> list[SearchHit]:
        resp = await self.client.get(
            "https://serpapi.com/search.json",
            params={"engine": "google", "q": query, "num": 5, "api_key": self.api_key},
            timeout=20,
        )
        resp.raise_for_status()
        return [SearchHit(r.get("link", ""), r.get("title", ""), r.get("snippet", ""))
                for r in resp.json().get("organic_results", [])]


class DuckDuckGoBackend:
    name = "duckduckgo"

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def search(self, query: str) -> list[SearchHit]:
        resp = await self.client.post(
            "https://html.duckduckgo.com/html/", data={"q": query}, timeout=20
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        hits = []
        for a in soup.select("a.result__a")[:8]:
            href = str(a.get("href", ""))
            if "uddg=" in href:  # DDG wraps results in a redirect
                href = unquote(parse_qs(urlsplit(href).query).get("uddg", [""])[0])
            snippet_tag = a.find_parent(class_="result")
            snippet = snippet_tag.get_text(" ", strip=True) if snippet_tag else ""
            hits.append(SearchHit(href, a.get_text(" ", strip=True), snippet))
        return hits


def build_backend(settings: Settings, client: httpx.AsyncClient) -> SearchBackend | None:
    if settings.search_provider == "tavily" and settings.tavily_api_key:
        return TavilyBackend(client, settings.tavily_api_key)
    if settings.search_provider == "serpapi" and settings.serpapi_api_key:
        return SerpApiBackend(client, settings.serpapi_api_key)
    if settings.search_provider == "duckduckgo":
        return DuckDuckGoBackend(client)
    return None


def verify_hit(name: str, company: str, hit: SearchHit) -> tuple[str | None, int]:
    """Return (profile_url, score) if the hit plausibly is this person's profile."""
    url = normalize_linkedin(hit.url)
    if not url or "/in/" not in url:
        return None, 0
    tokens = _name_tokens(name)
    if len(tokens) < 2:
        return None, 0
    first, last = tokens[0], tokens[-1]
    slug = _fold(url.rsplit("/", 1)[-1].replace("-", " "))
    title = _fold(hit.title)
    name_ok = (first in slug and last in slug) or (
        re.search(rf"\b{re.escape(first)}\b", title) and re.search(rf"\b{re.escape(last)}\b", title)
    )
    if not name_ok:
        return None, 0
    score = 1
    blob = _fold(f"{hit.title} {hit.snippet}")
    if company and _fold(company).strip() and _fold(company).split()[0] in blob:
        score += 2  # mentions the company: strong evidence it's the right person
    return url, score


async def find_linkedin(
    backend: SearchBackend, name: str, company: str, role: str | None = None
) -> str | None:
    queries = [f'"{name}" {company} site:linkedin.com/in']
    if role:
        queries.append(f'"{name}" {role} {company} linkedin')
    best: tuple[str | None, int] = (None, 0)
    for q in queries:
        try:
            hits = await backend.search(q)
        except Exception as exc:  # noqa: BLE001 - search is optional enrichment
            log.info("search failed (%s) for %s: %s", backend.name, name, exc)
            return best[0]
        for hit in hits:
            url, score = verify_hit(name, company, hit)
            if url and score > best[1]:
                best = (url, score)
        if best[1] >= 3:
            break
    return best[0]


_ROLE_RE = re.compile(
    r"\b(co-?\s?founder|founder|ceo|cto|coo|cfo|cpo|chief [a-z]+ officer|president)\b",
    re.IGNORECASE,
)
_TITLE_SUFFIX = re.compile(r"\s*[|·]\s*linkedin.*$", re.IGNORECASE)
_NAME_RE = re.compile(r"^[^\W\d_][^\W\d_.'\-]*(?:[ '\-][^\W\d_][^\W\d_.'\-]*){1,3}$")


def parse_profile_title(title: str) -> tuple[str, str] | None:
    """'Jane Doe - CEO - Acme | LinkedIn' -> ('Jane Doe', 'CEO - Acme')."""
    clean = _TITLE_SUFFIX.sub("", title).strip()
    parts = [p.strip() for p in re.split(r"\s+[-–—|]\s+", clean) if p.strip()]
    if not parts or not _NAME_RE.match(parts[0]):
        return None
    return parts[0], " - ".join(parts[1:])


async def discover_leaders(
    backend: SearchBackend, company: str, max_people: int = 4
) -> list[tuple[str, str, str]]:
    """When the website names nobody, look for founders/executives on LinkedIn via search.

    Returns (name, role, profile_url). A hit is accepted only if it is a /in/ profile whose
    title or snippet mentions the company AND a leadership role.
    """
    company_key = _fold(company).split()[0] if _fold(company).split() else ""
    if not company_key:
        return []
    found: dict[str, tuple[str, str, str]] = {}
    for query in (f"{company} founder CEO site:linkedin.com/in",
                  f'"{company}" co-founder linkedin'):
        try:
            hits = await backend.search(query)
        except Exception as exc:  # noqa: BLE001
            log.info("leader discovery search failed: %s", exc)
            break
        for hit in hits:
            url = normalize_linkedin(hit.url)
            parsed = parse_profile_title(hit.title)
            if not url or "/in/" not in url or not parsed:
                continue
            name, rest = parsed
            blob = f"{rest} {hit.snippet}"
            if not re.search(rf"\b{re.escape(company_key)}\b", _fold(blob)):
                continue
            role_match = _ROLE_RE.search(blob)
            if not role_match:
                continue
            role = next((p for p in rest.split(" - ") if _ROLE_RE.search(p)), role_match.group(0))
            key = " ".join(_name_tokens(name))
            if key and key not in found:
                found[key] = (name, role.strip(), url)
        if len(found) >= max_people:
            break
    return list(found.values())[:max_people]

"""Optional search enrichment (Tavily / SerpAPI) for missing founder LinkedIn URLs."""

from __future__ import annotations

import logging
import re

import httpx

from lead_enricher.config import Settings
from lead_enricher.schemas import LeadershipMember

logger = logging.getLogger(__name__)

LINKEDIN_IN_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+/?",
    re.IGNORECASE,
)


def _clean_linkedin_url(url: str) -> str:
    return url.split("?", 1)[0].split("#", 1)[0].rstrip("/")


def _parse_person_from_title(title: str) -> tuple[str, str]:
    """Best-effort parse of LinkedIn result title: 'Jane Doe - CEO at Acme | LinkedIn'."""
    cleaned = re.sub(r"\s*\|\s*LinkedIn.*$", "", title, flags=re.IGNORECASE).strip()
    parts = [p.strip() for p in re.split(r"\s+[–—-]\s+", cleaned, maxsplit=1)]
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts[0][:80], parts[1][:100]
    return cleaned[:80], "Founder / Executive"


async def _search_tavily(query: str, api_key: str, timeout_seconds: float = 12.0) -> list[dict]:
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 5,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("results", [])


async def _search_serpapi(query: str, api_key: str, timeout_seconds: float = 12.0) -> list[dict]:
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        resp = await client.get(
            "https://serpapi.com/search.json",
            params={"engine": "google", "q": query, "num": 5, "api_key": api_key},
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "content": item.get("snippet", ""),
            }
            for item in data.get("organic_results", [])
        ]


async def _run_search(query: str, settings: Settings) -> list[dict]:
    if settings.tavily_api_key:
        return await _search_tavily(query, settings.tavily_api_key)
    if settings.serpapi_api_key:
        return await _search_serpapi(query, settings.serpapi_api_key)
    return []


async def enrich_missing_leadership_linkedin(
    domain: str,
    leadership: list[LeadershipMember],
    settings: Settings,
) -> tuple[list[LeadershipMember], list[str]]:
    """Fill missing LinkedIn URLs or discover founders via Tavily/SerpAPI when configured."""
    if not settings.use_search:
        return leadership, []
    if not (settings.tavily_api_key or settings.serpapi_api_key):
        logger.info(
            "[%s] --use-search requested, but neither TAVILY_API_KEY nor SERPAPI_API_KEY is set; skipping.",
            domain,
        )
        return leadership, []

    warnings: list[str] = []
    company_hint = domain.split(".", 1)[0]
    updated = [member.model_copy() for member in leadership]

    try:
        # Case 1: enrich existing named leaders lacking LinkedIn URLs
        if updated:
            for member in updated:
                if member.linkedin_url:
                    continue
                query = f'"{member.name}" "{company_hint}" site:linkedin.com/in'
                results = await _run_search(query, settings)
                for item in results:
                    url = item.get("url", "")
                    if match := LINKEDIN_IN_REGEX.search(url):
                        member.linkedin_url = _clean_linkedin_url(match.group(0))
                        member.source = "search_enrichment"
                        break
            return updated, warnings

        # Case 2: no leaders found directly on website -> discover founders/CEO
        query = f'"{domain}" OR "{company_hint}" founder OR CEO site:linkedin.com/in'
        results = await _run_search(query, settings)
        seen_urls: set[str] = set()
        for item in results:
            url = item.get("url", "")
            match = LINKEDIN_IN_REGEX.search(url)
            if not match:
                continue
            li_url = _clean_linkedin_url(match.group(0))
            if li_url.lower() in seen_urls:
                continue
            seen_urls.add(li_url.lower())
            name, role = _parse_person_from_title(item.get("title", ""))
            if name:
                updated.append(
                    LeadershipMember(
                        name=name,
                        role=role,
                        linkedin_url=li_url,
                        source_url=li_url,
                        source="search_enrichment",
                    )
                )
            if len(updated) >= 3:
                break
    except Exception as exc:
        msg = f"Search enrichment warning: {exc}"
        logger.warning("[%s] %s", domain, msg)
        warnings.append(msg)

    return updated, warnings

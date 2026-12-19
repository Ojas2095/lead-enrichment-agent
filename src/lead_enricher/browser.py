"""Async Playwright headless browser fetcher with asset blocking, bot-block detection, and httpx fallback."""

from __future__ import annotations

import asyncio
import logging
import random
import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

BLOCKED_RESOURCE_TYPES = frozenset({"image", "media", "font"})
BLOCKED_HOST_SUBSTRINGS = (
    "google-analytics.com",
    "googletagmanager.com",
    "doubleclick.net",
    "segment.io",
    "segment.com",
    "hotjar.com",
    "mixpanel.com",
    "amplitude.com",
    "clarity.ms",
    "connect.facebook.net",
    "snap.licdn.com",
    "bat.bing.com",
    "sentry.io",
)

# Markers indicating a WAF/CAPTCHA/anti-bot interstitial (detected, never bypassed)
BOT_CHALLENGE_PATTERNS = re.compile(
    r"(cf-browser-verification|cf-turnstile|just a moment\.\.\.|"
    r"checking your browser before accessing|attention required!\s*\|\s*cloudflare|"
    r"verify you are human|are you a robot|enable javascript and cookies to continue|"
    r"datadome|px-captcha|access to this page has been denied|bot detection)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class FetchResult:
    """Result of fetching a single URL."""

    url: str
    final_url: str
    status_code: int | None
    html: str
    fetch_method: Literal["playwright", "httpx"] = "playwright"
    blocked: bool = False
    error: str | None = None


def detect_bot_block(status_code: int | None, html: str) -> str | None:
    """Return a short reason if a response looks like an anti-bot or CAPTCHA challenge."""
    snippet = html[:12000] if html else ""
    has_marker = bool(BOT_CHALLENGE_PATTERNS.search(snippet))

    if status_code in {403, 429, 503} and has_marker:
        return f"anti-bot challenge detected (HTTP {status_code})"
    if has_marker and len(html) < 40_000:
        return "anti-bot challenge page detected"
    if status_code == 429:
        return "rate limited (HTTP 429)"
    if status_code == 403 and len(html) < 5_000:
        return "access denied (HTTP 403)"
    return None


class WebFetcher:
    """Manages a shared headless Chromium instance with isolated per-domain contexts."""

    def __init__(self, *, timeout_seconds: float = 25.0, user_agent: str) -> None:
        self.timeout_ms = int(timeout_seconds * 1000)
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self._playwright = None
        self._browser = None
        self._playwright_available = False

    async def __aenter__(self) -> "WebFetcher":
        try:
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
            self._playwright_available = True
        except Exception as exc:
            logger.warning(
                "Playwright Chromium unavailable (%s). Falling back to httpx for static fetches.",
                exc,
            )
            self._playwright_available = False
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None

    async def new_context(self):
        """Create an isolated browser context with lightweight asset/tracker blocking."""
        if not self._playwright_available or self._browser is None:
            return None
        context = await self._browser.new_context(
            user_agent=self.user_agent,
            viewport={"width": 1280, "height": 800},
            locale="en-US",
            ignore_https_errors=True,
        )

        async def _route_handler(route) -> None:
            request = route.request
            if request.resource_type in BLOCKED_RESOURCE_TYPES:
                await route.abort()
                return
            host = urlparse(request.url).netloc.lower()
            if any(tracker in host for tracker in BLOCKED_HOST_SUBSTRINGS):
                await route.abort()
                return
            await route.continue_()

        await context.route("**/*", _route_handler)
        return context

    async def fetch(
        self,
        url: str,
        *,
        context=None,
        max_retries: int = 2,
    ) -> FetchResult:
        """Fetch URL via Playwright (preferred) with safe httpx fallback on browser errors."""
        last_result: FetchResult | None = None

        for attempt in range(max_retries):
            if self._playwright_available and context is not None:
                result = await self._fetch_playwright(url, context)
            else:
                result = await self._fetch_httpx(url)

            last_result = result
            # Never retry anti-bot challenges or hard 4xx (except transient 429 handled cleanly)
            if result.blocked:
                return result
            if result.status_code is not None and result.status_code < 500 and not result.error:
                return result
            if result.status_code in {404, 410}:
                return result

            # On transient Playwright timeout/network error, try httpx once before retrying
            if result.fetch_method == "playwright" and result.error and not result.blocked:
                fallback = await self._fetch_httpx(url)
                if fallback.blocked:
                    return fallback
                if fallback.status_code is not None and fallback.status_code < 400 and len(fallback.html) > 200:
                    return fallback

            if attempt < max_retries - 1:
                delay = (1.0 * (2**attempt)) + random.uniform(0.1, 0.5)
                await asyncio.sleep(delay)

        assert last_result is not None
        return last_result

    async def _fetch_playwright(self, url: str, context) -> FetchResult:
        page = None
        try:
            page = await context.new_page()
            response = await page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            # Brief settle for client-side hydration without hanging on polling sockets
            try:
                await page.wait_for_load_state("networkidle", timeout=4500)
            except Exception:
                await asyncio.sleep(0.8)

            html = await page.content()
            final_url = page.url or url
            status_code = response.status if response is not None else None

            block_reason = detect_bot_block(status_code, html)
            if block_reason:
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status_code,
                    html=html,
                    fetch_method="playwright",
                    blocked=True,
                    error=block_reason,
                )

            error = f"HTTP {status_code}" if status_code and status_code >= 400 else None
            return FetchResult(
                url=url,
                final_url=final_url,
                status_code=status_code,
                html=html,
                fetch_method="playwright",
                blocked=False,
                error=error,
            )
        except Exception as exc:
            return FetchResult(
                url=url,
                final_url=url,
                status_code=None,
                html="",
                fetch_method="playwright",
                blocked=False,
                error=f"Playwright error: {exc}",
            )
        finally:
            if page is not None:
                try:
                    await page.close()
                except Exception:
                    pass

    async def _fetch_httpx(self, url: str) -> FetchResult:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                follow_redirects=True,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            ) as client:
                resp = await client.get(url)
                html = resp.text or ""
                block_reason = detect_bot_block(resp.status_code, html)
                if block_reason:
                    return FetchResult(
                        url=url,
                        final_url=str(resp.url),
                        status_code=resp.status_code,
                        html=html,
                        fetch_method="httpx",
                        blocked=True,
                        error=block_reason,
                    )
                error = f"HTTP {resp.status_code}" if resp.status_code >= 400 else None
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    html=html,
                    fetch_method="httpx",
                    blocked=False,
                    error=error,
                )
        except Exception as exc:
            return FetchResult(
                url=url,
                final_url=url,
                status_code=None,
                html="",
                fetch_method="httpx",
                blocked=False,
                error=f"HTTP error: {exc}",
            )

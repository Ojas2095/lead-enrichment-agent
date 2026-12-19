"""Content retrieval: a fast HTTP path with a headless-browser (Playwright) fallback.

Strategy (``render_mode="auto"``):

1. GET the page with httpx (cheap, ~100ms). Retries with exponential backoff + jitter on
   timeouts, connection errors, 429 and 5xx (honours ``Retry-After``). 404/410 are final.
2. If the response looks like a bot challenge (Cloudflare "Just a moment", captcha, 403/429
   with challenge markers) *or* like a JavaScript shell (little visible text, many scripts,
   empty ``#root``/``#__next``), re-fetch it in headless Chromium.
3. Every failure is returned as a ``FetchResult`` with ``ok=False`` and a reason - this layer
   never raises, so one bad page (or site) cannot crash the run.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from .config import Settings

log = logging.getLogger(__name__)

MAX_BYTES = 4_000_000
RETRY_STATUSES = {429, 500, 502, 503, 504, 520, 522, 524}
FINAL_STATUSES = {400, 401, 404, 405, 410, 451}

_CHALLENGE_MARKERS = re.compile(
    r"just a moment\.\.\.|cf-browser-verification|challenge-platform|cf_chl_|"
    r"attention required! \| cloudflare|captcha|are you a robot|access denied|"
    r"request unsuccessful\. incapsula|perimeterx|px-captcha|datadome|"
    r"please enable (javascript|cookies) to continue",
    re.IGNORECASE,
)
_SCRIPT_RE = re.compile(r"<script\b", re.IGNORECASE)
_TAG_RE = re.compile(r"<(script|style|noscript|svg)\b.*?</\1>", re.IGNORECASE | re.DOTALL)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_EMPTY_ROOT_RE = re.compile(
    r'<div[^>]+id=["\'](root|__next|app|__nuxt)["\'][^>]*>\s*</div>', re.IGNORECASE
)


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int | None
    html: str
    ok: bool
    via: str  # "http" | "browser" | "none"
    error: str | None = None
    blocked: bool = False


def visible_text_len(html: str) -> int:
    stripped = _TAG_RE.sub(" ", html)
    stripped = _ANY_TAG_RE.sub(" ", stripped)
    return len(" ".join(stripped.split()))


def looks_like_challenge(status: int | None, html: str) -> bool:
    head = html[:20_000]
    if status in (403, 429, 503) and (_CHALLENGE_MARKERS.search(head) or len(head) < 4000):
        return True
    # Some challenges come back as 200 with a tiny interstitial page.
    return bool(_CHALLENGE_MARKERS.search(head)) and visible_text_len(head) < 1500


def looks_like_js_shell(html: str) -> bool:
    text_len = visible_text_len(html)
    scripts = len(_SCRIPT_RE.findall(html))
    if _EMPTY_ROOT_RE.search(html) and text_len < 1500:
        return True
    return text_len < 600 and scripts >= 3


class HostThrottle:
    """Politeness: keep a minimum delay between requests to the same host."""

    def __init__(self, min_delay: float) -> None:
        self.min_delay = min_delay
        self._last: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def wait(self, host: str) -> None:
        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            wait_for = self._last.get(host, 0.0) + self.min_delay - now
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last[host] = time.monotonic()


class RobotsCache:
    """Fetches and caches robots.txt per origin. Unreachable robots.txt means 'allowed'."""

    def __init__(self, client: httpx.AsyncClient, user_agent: str) -> None:
        self.client = client
        self.user_agent = user_agent
        self._cache: dict[str, RobotFileParser | None] = {}

    async def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._cache:
            parser: RobotFileParser | None = None
            try:
                resp = await self.client.get(origin + "/robots.txt", timeout=8)
                if resp.status_code == 200 and "text" in resp.headers.get("content-type", "text"):
                    parser = RobotFileParser()
                    parser.parse(resp.text.splitlines())
            except Exception as exc:  # noqa: BLE001 - robots is best-effort
                log.debug("robots.txt unavailable for %s: %s", origin, exc)
            self._cache[origin] = parser
        parser = self._cache[origin]
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url) or parser.can_fetch("*", url)


class BrowserPool:
    """Lazily-started shared headless Chromium. Falls back gracefully if unavailable."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pw: Any = None
        self._browser: Any = None
        self._lock = asyncio.Lock()
        self._sem = asyncio.Semaphore(max(1, settings.concurrency))
        self.unavailable_reason: str | None = None

    async def _ensure(self) -> bool:
        if self._browser is not None:
            return True
        if self.unavailable_reason:
            return False
        async with self._lock:
            if self._browser is not None:
                return True
            try:
                from playwright.async_api import async_playwright

                self._pw = await async_playwright().start()
                self._browser = await self._pw.chromium.launch(
                    headless=True,
                    executable_path=self.settings.browser_executable,
                    args=["--disable-blink-features=AutomationControlled", "--no-sandbox",
                          "--disable-dev-shm-usage", "--disable-gpu"],
                )
                return True
            except Exception as exc:  # noqa: BLE001
                self.unavailable_reason = (
                    f"headless browser unavailable ({type(exc).__name__}: {exc}). "
                    "Run `playwright install chromium`."
                )
                log.warning(self.unavailable_reason)
                return False

    async def render(self, url: str) -> FetchResult:
        if not await self._ensure():
            return FetchResult(url, url, None, "", False, "none", self.unavailable_reason)
        async with self._sem:
            context = None
            try:
                context = await self._browser.new_context(
                    user_agent=self.settings.user_agent,
                    viewport={"width": 1366, "height": 900},
                    locale="en-US",
                    java_script_enabled=True,
                )

                async def _block_heavy(route: Any) -> None:
                    if route.request.resource_type in {"image", "media", "font"}:
                        await route.abort()
                    else:
                        await route.continue_()

                await context.route("**/*", _block_heavy)
                page = await context.new_page()
                timeout_ms = int(self.settings.browser_timeout * 1000)
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
                # Let client-side rendering settle, but never wait forever.
                with contextlib.suppress(Exception):
                    await page.wait_for_load_state("networkidle", timeout=6000)
                # Trigger lazy-loaded sections (team grids are often below the fold).
                await page.evaluate(
                    "window.scrollTo(0, document.body ? document.body.scrollHeight : 0)"
                )
                await page.wait_for_timeout(800)
                html = await page.content()
                status = resp.status if resp is not None else None
                blocked = looks_like_challenge(status, html)
                ok = status is not None and status < 400 and not blocked
                err = None if ok else ("bot challenge" if blocked else f"HTTP {status}")
                return FetchResult(url, page.url, status, html, ok, "browser", err, blocked)
            except Exception as exc:  # noqa: BLE001
                return FetchResult(url, url, None, "", False, "browser",
                                   f"browser error: {type(exc).__name__}: {str(exc)[:160]}")
            finally:
                if context is not None:
                    with contextlib.suppress(Exception):
                        await context.close()

    async def close(self) -> None:
        try:
            if self._browser is not None:
                await self._browser.close()
            if self._pw is not None:
                await self._pw.stop()
        except Exception:  # noqa: BLE001
            pass


class Fetcher:
    """Async context manager combining HTTP fetching, robots, throttling and browser fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(settings.request_timeout, connect=10.0),
            headers={
                "User-Agent": settings.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        self.throttle = HostThrottle(settings.min_delay_per_host)
        self.robots = RobotsCache(self.client, settings.user_agent)
        self.browser = BrowserPool(settings)

    async def __aenter__(self) -> Fetcher:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self.client.aclose()
        await self.browser.close()

    async def get_text(self, url: str, timeout: float = 10.0) -> str | None:
        """Small helper for robots/sitemaps: returns body text or None."""
        try:
            await self.throttle.wait(urlsplit(url).netloc)
            resp = await self.client.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp.text[:MAX_BYTES]
        except Exception as exc:  # noqa: BLE001
            log.debug("get_text failed for %s: %s", url, exc)
        return None

    async def _http_get(self, url: str, attempts: int = 3) -> FetchResult:
        last_error = "unknown error"
        for attempt in range(1, attempts + 1):
            try:
                await self.throttle.wait(urlsplit(url).netloc)
                resp = await self.client.get(url)
                status = resp.status_code
                ctype = resp.headers.get("content-type", "")
                body = resp.text[:MAX_BYTES] if ("html" in ctype or not ctype) else ""
                final_url = str(resp.url)

                if status in FINAL_STATUSES:
                    blocked = looks_like_challenge(status, body)
                    return FetchResult(url, final_url, status, body, False, "http",
                                       "bot challenge" if blocked else f"HTTP {status}", blocked)
                if status in RETRY_STATUSES:
                    blocked = looks_like_challenge(status, body)
                    if blocked:  # retrying a challenge over HTTP won't help; go to the browser
                        return FetchResult(url, final_url, status, body, False, "http",
                                           "bot challenge", True)
                    last_error = f"HTTP {status}"
                    if attempt < attempts:
                        await asyncio.sleep(self._backoff(attempt, resp.headers.get("retry-after")))
                        continue
                    return FetchResult(url, final_url, status, body, False, "http", last_error)
                if status >= 400:
                    blocked = looks_like_challenge(status, body)
                    return FetchResult(url, final_url, status, body, False, "http",
                                       "bot challenge" if blocked else f"HTTP {status}", blocked)
                if not body:
                    return FetchResult(url, final_url, status, "", False, "http",
                                       f"non-HTML content ({ctype or 'unknown'})")
                blocked = looks_like_challenge(status, body)
                return FetchResult(url, final_url, status, body, not blocked, "http",
                                   "bot challenge" if blocked else None, blocked)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {str(exc)[:120] or 'timeout'}"
                if attempt < attempts:
                    await asyncio.sleep(self._backoff(attempt, None))
                    continue
            except Exception as exc:  # noqa: BLE001 - never propagate
                return FetchResult(url, url, None, "", False, "http",
                                   f"{type(exc).__name__}: {str(exc)[:160]}")
        return FetchResult(url, url, None, "", False, "http", last_error)

    @staticmethod
    def _backoff(attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), 15.0)
            except ValueError:
                pass
        return min(0.75 * (2 ** (attempt - 1)) + random.uniform(0, 0.5), 10.0)

    async def fetch(self, url: str, check_robots: bool = True) -> FetchResult:
        if check_robots and self.settings.respect_robots and not await self.robots.allowed(url):
            return FetchResult(url, url, None, "", False, "none", "disallowed by robots.txt")

        mode = self.settings.render_mode
        if mode == "always":
            result = await self.browser.render(url)
            if result.ok or self.browser.unavailable_reason is None:
                return result
            return await self._http_get(url)  # browser missing: degrade to HTTP

        result = await self._http_get(url)
        if mode == "never":
            return result

        needs_browser = result.blocked or (result.ok and looks_like_js_shell(result.html))
        # Network-level failures (DNS, refused) won't be fixed by a browser either.
        if result.status is None and not result.blocked:
            return result
        if not needs_browser:
            return result

        rendered = await self.browser.render(result.final_url or url)
        if rendered.ok:
            return rendered
        if result.ok:  # JS shell but rendering failed: the static HTML is still something
            return result
        if rendered.error and result.error and rendered.via == "browser":
            result.error = f"{result.error}; browser retry: {rendered.error}"
        return result

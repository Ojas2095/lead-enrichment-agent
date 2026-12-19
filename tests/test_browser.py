"""Headless-browser path. Skipped when no Chromium is installed (`playwright install chromium`)."""

import os

import pytest
from conftest import BROWSER_AVAILABLE, FakeLLM

from lead_enricher.fetcher import Fetcher
from lead_enricher.pipeline import enrich_domains

needs_browser = pytest.mark.skipif(not BROWSER_AVAILABLE, reason="no headless Chromium")


def _browser_settings(settings):
    return settings.with_overrides(render_mode="auto", request_timeout=5.0,
                                   browser_executable=os.getenv("BROWSER_EXECUTABLE"))


@needs_browser
async def test_js_shell_is_rendered_in_browser(mock_web, settings):
    async with Fetcher(_browser_settings(settings)) as f:
        res = await f.fetch(mock_web["spa"] + "/")
    assert res.ok and res.via == "browser"
    assert "serverless GPU cloud" in res.html


@needs_browser
async def test_pipeline_on_spa_and_blocked_site(mock_web, settings):
    results = await enrich_domains([mock_web["spa"], mock_web["blocked"]],
                                   _browser_settings(settings), FakeLLM())
    spa, blocked = results
    assert spa.pages[0].via == "browser" and spa.status in ("success", "partial")
    assert "hi@nimbus.test" in spa.contact_emails
    assert blocked.status == "failed"
    assert "bot challenge" in blocked.errors[0]


async def test_missing_browser_degrades_gracefully(mock_web, settings):
    s = settings.with_overrides(render_mode="auto", browser_executable="/nonexistent/chrome")
    async with Fetcher(s) as f:
        res = await f.fetch(mock_web["spa"] + "/")
    # Falls back to the raw HTML instead of failing.
    assert res.ok and res.via == "http"
    assert f.browser.unavailable_reason

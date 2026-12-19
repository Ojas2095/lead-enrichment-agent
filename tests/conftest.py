"""Test fixtures: a local multi-site mock web and a deterministic fake LLM.

No network or API keys needed: `pytest` runs the full pipeline against sites served from
127.0.0.1 that reproduce real-world failure modes (bot challenge, 404, timeout, dead host).
"""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lead_enricher.config import Settings
from lead_enricher.llm.base import T, Usage
from lead_enricher.models import CompanyExtraction, LeaderLLM, LinkSelection

NAV = """
<header class="site-header"><nav>
  <a href="/">Home</a><a href="/about">About us</a><a href="/company/team">Our Team</a>
  <a href="/contact">Contact</a><a href="/pricing">Pricing</a><a href="/blog/2024/launch">Blog</a>
  <a href="/login">Log in</a><a href="/docs/api">Docs</a>
</nav></header>
<div class="cookie-consent">We use cookies. Accept all cookies to continue.</div>
"""
FOOTER = """
<footer><p>Questions? <a href="mailto:hello@acme.test">Email us</a></p>
<a href="https://www.linkedin.com/company/acme-test/">LinkedIn</a>
<p>&copy; 2026 Acme Inc. All rights reserved.</p></footer>
<script>window.__DATA__ = {"tracking": "abc@sentry.io"}</script>
"""


def page(title: str, body: str) -> str:
    return (f"<html><head><title>{title}</title><meta name='description' content='{title}'>"
            f"<style>.x{{color:red}}</style></head><body>{NAV}<main>{body}</main>"
            f"<svg><path d='M0 0'/></svg>{FOOTER}</body></html>")


ACME = {
    "/": page("Acme - API testing for developers", """
        <h1>Ship reliable APIs faster</h1>
        <p>Acme is an API testing platform that lets engineering teams design, test and monitor
        APIs in one workspace. Over 10,000 developer teams rely on Acme every day.</p>
        <p>Built for backend developers, QA engineers and platform teams at fast-growing
        software companies.</p>"""),
    "/about": page("About Acme", """
        <h1>About Acme</h1><p>Acme was founded in 2019 to make API testing painless. Our
        mission is to help every developer ship APIs with confidence, from startups to large
        enterprises.</p><p>We are a remote-first company headquartered in Bengaluru.</p>"""),
    "/company/team": page("Acme Team", """
        <h1>Leadership</h1>
        <div class="card"><h3>Jane Doe</h3><p>Co-founder &amp; CEO</p>
          <a href="https://in.linkedin.com/in/jane-doe-acme?trk=public">LinkedIn</a></div>
        <div class="card"><h3>Rahul Verma</h3><p>Co-founder &amp; CTO</p>
          <a href="https://www.linkedin.com/in/rahulverma/">LinkedIn</a></div>
        <div class="card"><h3>Priya Nair</h3><p>VP of Sales</p></div>"""),
    "/contact": page("Contact Acme", """
        <h1>Contact</h1><p>Sales: sales [at] acme [dot] test</p>
        <p>Support: <a href="mailto:support@acme.test?subject=Help">support@acme.test</a></p>
        <img src="logo@2x.png">"""),
    "/pricing": page("Acme Pricing", """
        <h1>Pricing</h1><p>Free for individual developers. Team plan $12/user/month for
        startups. Enterprise plan with SSO for large engineering organisations.</p>"""),
    "/robots.txt": "User-agent: *\nDisallow: /private\n",
    "/sitemap.xml": "<urlset><url><loc>{base}/careers</loc></url>"
                    "<url><loc>{base}/about</loc></url></urlset>",
}

# A client-side-rendered site: the HTML is an empty shell until JavaScript runs.
SPA = {
    "/": """<html><head><title>Nimbus</title><script src="/a.js"></script>
<script src="/b.js"></script></head><body><div id="__next"></div><script>
document.getElementById('__next').innerHTML =
  '<main><h1>Nimbus is a serverless GPU cloud for machine learning engineers.</h1>' +
  '<p>Nimbus lets ML teams at AI startups train and serve models without managing ' +
  'infrastructure.</p><a href="/about">About</a><p>Contact: hi@nimbus.test</p>' +
  '<h2>Founders</h2><p>Maya Lin, Co-founder and CEO</p></main>';
</script></body></html>""",
    "/a.js": "", "/b.js": "",
}

BLOCKED_BODY = ("<html><head><title>Just a moment...</title></head><body>"
                "<div id='cf-browser-verification'>Checking your browser</div></body></html>")


class _Handler(BaseHTTPRequestHandler):
    routes: dict[str, str] = {}
    mode = "normal"
    base = ""

    def log_message(self, *args: object) -> None:  # silence
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.mode == "blocked":
            return self._send(403, BLOCKED_BODY)
        if self.mode == "slow":
            time.sleep(3)
            return self._send(200, "<html><body>late</body></html>")
        if self.mode == "missing":
            return self._send(404, "<html><body>Not Found</body></html>")
        path = self.path.split("?")[0].rstrip("/") or "/"
        body = self.routes.get(path)
        if body is None:
            return self._send(404, "<html><body>Not Found</body></html>")
        ctype = "text/plain" if path.endswith(".txt") else (
            "application/xml" if path.endswith(".xml") else "text/html; charset=utf-8")
        return self._send(200, body.replace("{base}", self.base), ctype)

    def _send(self, status: int, body: str, ctype: str = "text/html; charset=utf-8") -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(data)


def _serve(routes: dict[str, str], mode: str) -> tuple[ThreadingHTTPServer, str]:
    handler = type("H", (_Handler,), {"routes": routes, "mode": mode})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    handler.base = base
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, base


@pytest.fixture(scope="session")
def mock_web() -> Iterator[dict[str, str]]:
    servers = {}
    sites = {}
    for name, routes, mode in [("acme", ACME, "normal"), ("spa", SPA, "normal"),
                               ("blocked", {}, "blocked"),
                               ("missing", {}, "missing"), ("slow", {}, "slow")]:
        server, base = _serve(routes, mode)
        servers[name], sites[name] = server, base
    sites["dead"] = "http://127.0.0.1:9"  # discard port: connection refused
    yield sites
    for s in servers.values():
        s.shutdown()


def _browser_available() -> bool:
    import asyncio
    import os

    async def probe() -> bool:
        try:
            from playwright.async_api import async_playwright

            async with async_playwright() as pw:
                b = await pw.chromium.launch(executable_path=os.getenv("BROWSER_EXECUTABLE"),
                                             args=["--no-sandbox"])
                await b.close()
            return True
        except Exception:
            return False

    return asyncio.run(probe())


BROWSER_AVAILABLE = _browser_available()


@pytest.fixture
def settings() -> Settings:
    return Settings(
        provider="fake", model="fake-model", render_mode="never", request_timeout=1.0,
        domain_timeout=30, min_delay_per_host=0.0, max_pages=5, agent_steps=2,
        search_provider="none", concurrency=5,
    )


class FakeLLM:
    """Deterministic stand-in for a real model. Deliberately hallucinates one person and one
    email so tests can prove the grounding layer removes them."""

    provider = "fake"
    model = "fake-model"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def structured(self, system: str, user: str, schema: type[T], name: str
                         ) -> tuple[T, Usage]:
        self.calls.append(name)
        usage = Usage()
        usage.add(len(user) // 4, 120)
        if schema is LinkSelection:
            urls = re.findall(r"^- (\S+) \|", user, flags=re.MULTILINE)
            return LinkSelection(urls=urls[:1], reason="team pages list leaders"), usage  # type: ignore[return-value]
        leaders = [LeaderLLM(name="Elon Musk", role="Advisor", linkedin_url=None)]
        if "Jane Doe" in user:
            leaders += [
                LeaderLLM(name="Jane Doe", role="Co-founder & CEO",
                          linkedin_url="https://www.linkedin.com/in/jane-doe-acme"),
                LeaderLLM(name="Rahul Verma", role="Co-founder & CTO", linkedin_url=None),
                LeaderLLM(name="Priya Nair", role="VP of Sales", linkedin_url=None),
            ]
        result = CompanyExtraction(
            company_name="Acme",
            company_overview="Acme is an API testing platform. It lets teams design, test and "
                             "monitor APIs in one workspace. This third sentence is dropped.",
            target_audience="Backend developers, QA engineers and platform teams at software "
                            "companies",
            contact_emails=["hello@acme.test", "ceo@acme.test"],
            leadership=leaders,
            confidence_score=0.8,
            confidence_rationale="Most fields are present.",
        )
        return result, usage  # type: ignore[return-value]

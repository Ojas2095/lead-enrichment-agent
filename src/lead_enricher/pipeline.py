"""Orchestration: one domain end to end, and many domains concurrently.

Per domain (an observe -> act loop):

    resolve homepage -> discover & rank subpages -> fetch (HTTP, browser fallback)
      -> clean to markdown + collect signals -> build token-budgeted context
      -> LLM structured extraction -> gap check
      -> [agent step] LLM picks next pages to fill gaps -> fetch -> re-extract   (<= N steps)
      -> grounding (drop hallucinations) -> LinkedIn search for missing profiles
      -> confidence score, token + cost accounting

``enrich_domain`` never raises: every failure ends up in ``result.errors`` / ``warnings``
and a ``failed``/``partial`` status, so one bad site can't take the batch down.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from .cleaner import PageSignals, estimate_tokens, extract_signals, html_to_markdown
from .config import Settings
from .discovery import (
    Candidate,
    extract_links,
    parse_sitemap,
    plan_pages,
    rank_candidates,
    registrable_host,
)
from .extractor import (
    CrawledPage,
    build_context,
    choose_next_pages,
    extract_profile,
    ground,
)
from .fetcher import Fetcher, FetchResult
from .llm.base import LLMClient, LLMError, Usage
from .llm.pricing import estimate_cost
from .models import AgentStep, CompanyExtraction, EnrichmentResult, Leader, PageRecord
from .scoring import compute_confidence
from .search import SearchBackend, discover_leaders, find_linkedin

log = logging.getLogger(__name__)

ProgressFn = Callable[[str, str], None]

GAP_TO_CATEGORIES = {
    "leadership": ("team", "about", "press"),
    "contact_emails": ("contact", "about", "press"),
    "target_audience": ("pricing", "about"),
    "company_overview": ("about",),
}
_LEADER_ROLE = re.compile(
    r"\b(founder|co-?founder|ceo|cto|coo|cfo|cpo|chief|president|head|vp|vice president|"
    r"director|partner)\b",
    re.IGNORECASE,
)


def normalize_target(target: str) -> tuple[str, str]:
    """'postman.com' -> ('https://postman.com', 'postman.com'). URLs are kept as given."""
    t = target.strip().rstrip("/")
    if not re.match(r"^https?://", t, re.IGNORECASE):
        t = "https://" + t
    parts = urlsplit(t)
    display = registrable_host(parts.netloc) if not parts.port else parts.netloc
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}", display


def find_gaps(ex: CompanyExtraction | None, leaders: int, emails: int) -> list[str]:
    if ex is None:
        return ["company_overview", "target_audience", "leadership", "contact_emails"]
    gaps = []
    if leaders == 0:
        gaps.append("leadership")
    if emails == 0:
        gaps.append("contact_emails")
    if len(ex.target_audience.strip()) < 15:
        gaps.append("target_audience")
    if len(ex.company_overview.strip()) < 40:
        gaps.append("company_overview")
    return gaps


class DomainRun:
    """State for one domain's enrichment run."""

    def __init__(
        self,
        target: str,
        settings: Settings,
        fetcher: Fetcher,
        llm: LLMClient | None,
        search: SearchBackend | None,
        progress: ProgressFn | None = None,
    ) -> None:
        self.base_url, self.domain = normalize_target(target)
        self.settings = settings
        self.fetcher = fetcher
        self.llm = llm
        self.search = search
        self.progress = progress or (lambda d, m: None)
        self.pages: list[CrawledPage] = []
        self.visited: set[str] = set()
        self.discovered: dict[str, str] = {}  # url -> anchor, from every page we read
        self.signals = PageSignals()
        self.usage = Usage()
        self.raw_chars = 0
        self.result = EnrichmentResult(
            domain=self.domain, status="failed",
            provider=settings.provider if llm else None, model=settings.model if llm else None,
        )

    # ---- fetching ---------------------------------------------------------------------

    def _record(self, res: FetchResult, category: str) -> PageRecord:
        return PageRecord(url=res.final_url or res.url, status=res.status, ok=res.ok,
                          via=res.via, category=category, raw_chars=len(res.html),  # type: ignore[arg-type]
                          error=res.error)

    def _ingest(self, res: FetchResult, category: str) -> CrawledPage | None:
        record = self._record(res, category)
        self.result.pages.append(record)
        self.visited.add(res.url)
        self.visited.add(res.final_url)
        if not res.ok:
            self.result.warnings.append(f"{res.url}: {res.error}")
            return None
        self.raw_chars += len(res.html)
        try:
            markdown = html_to_markdown(res.html)
            signals = extract_signals(res.html, res.final_url)
            for url, anchor in extract_links(res.html, res.final_url):
                self.discovered.setdefault(url, anchor)
        except Exception as exc:  # noqa: BLE001 - malformed HTML must not kill the run
            self.result.warnings.append(f"{res.url}: parse error {type(exc).__name__}")
            return None
        record.clean_chars = len(markdown)
        self.signals.merge(signals)
        page = CrawledPage(res.final_url, category, markdown, record, signals)
        self.pages.append(page)
        self._save(page)
        return page

    def _save(self, page: CrawledPage) -> None:
        if not self.settings.save_pages_dir:
            return
        try:
            folder = Path(self.settings.save_pages_dir) / re.sub(r"[^a-z0-9.-]", "_", self.domain)
            folder.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-z0-9]+", "_", urlsplit(page.url).path.lower()).strip("_") or "home"
            (folder / f"{slug}.md").write_text(page.markdown, encoding="utf-8")
        except OSError as exc:
            log.debug("could not save page: %s", exc)

    async def _fetch_many(self, cands: list[Candidate]) -> None:
        sem = asyncio.Semaphore(self.settings.per_domain_concurrency)

        async def one(c: Candidate) -> None:
            if c.url in self.visited:
                return
            self.visited.add(c.url)
            async with sem:
                res = await self.fetcher.fetch(c.url)
            if res.final_url in {p.url for p in self.pages}:
                return  # redirected to a page we already have (e.g. /about -> /company)
            self._ingest(res, c.category)

        await asyncio.gather(*(one(c) for c in cands))

    async def _resolve_home(self) -> CrawledPage | None:
        parts = urlsplit(self.base_url)
        hosts = [parts.netloc]
        if not parts.netloc.startswith("www.") and not parts.port:
            hosts.append("www." + parts.netloc)
        attempts = [f"{parts.scheme}://{h}/" for h in hosts]
        if parts.scheme == "https":
            attempts.append(f"http://{parts.netloc}/")
        last: FetchResult | None = None
        for url in attempts:
            self.progress(self.domain, f"fetching homepage {url}")
            res = await self.fetcher.fetch(url, check_robots=False)
            last = res
            if res.ok:
                self.base_url = f"{urlsplit(res.final_url).scheme}://{urlsplit(res.final_url).netloc}"
                return self._ingest(res, "home")
            if res.status is not None and not res.blocked:
                break  # the server answered (e.g. 404/500); other hostnames won't help
        if last is not None:
            self.result.pages.append(self._record(last, "home"))
            self.result.errors.append(f"homepage unreachable: {last.error}")
        return None

    async def _sitemap_urls(self) -> list[str]:
        text = await self.fetcher.get_text(self.base_url + "/sitemap.xml")
        if not text or "<loc>" not in text.lower():
            return []
        pages, children = parse_sitemap(text, self.base_url)
        preferred = sorted(children, key=lambda u: not re.search(r"page|main|company|site", u))
        for child in preferred[:2]:
            sub = await self.fetcher.get_text(child)
            if sub:
                pages.extend(parse_sitemap(sub, self.base_url)[0])
        return pages

    # ---- LLM --------------------------------------------------------------------------

    def _context(self) -> str:
        return build_context(self.domain, self.pages, self.signals,
                             self.settings.max_context_tokens, self.settings.max_page_chars)

    async def _extract(self) -> CompanyExtraction | None:
        if self.llm is None:
            return None
        ctx = self._context()
        self.result.crawl.llm_context_tokens_est = estimate_tokens(ctx)
        self.progress(self.domain, f"LLM extraction (~{estimate_tokens(ctx)} tokens of context)")
        try:
            extraction, usage = await extract_profile(self.llm, self.domain, ctx)
            self.usage += usage
            return extraction
        except LLMError as exc:
            self.result.errors.append(f"LLM extraction failed: {exc}")
            return None

    async def _agent_step(self, step: int, gaps: list[str]) -> bool:
        """Pick and fetch more pages to fill gaps. Returns True if new content was read."""
        candidates = [(u, a) for u, a in self.discovered.items() if u not in self.visited]
        ranked = rank_candidates(candidates, [], self.base_url, self.visited)
        wanted = {c for g in gaps for c in GAP_TO_CATEGORIES.get(g, ())}
        shortlist = [c for c in ranked if c.category in wanted][:25] or ranked[:25]
        if not shortlist:
            return False

        chosen: list[str] = []
        reason, decided_by = "", "heuristic"
        if self.llm is not None:
            try:
                sel, usage = await choose_next_pages(
                    self.llm, self.domain, gaps, [(c.url, c.anchor) for c in shortlist]
                )
                self.usage += usage
                allowed = {c.url for c in shortlist}
                chosen = [u for u in sel.urls if u in allowed][:3]
                reason, decided_by = sel.reason, "llm"
            except LLMError as exc:
                self.result.warnings.append(f"agent navigation fell back to heuristic: {exc}")
        if not chosen:
            chosen = [c.url for c in shortlist[:2]]
            reason = reason or f"highest-ranked unvisited pages for {', '.join(gaps)}"
            decided_by = "heuristic"

        self.result.agent_trace.append(AgentStep(step=step, gaps=gaps, chosen_urls=chosen,
                                                 reason=reason, decided_by=decided_by))  # type: ignore[arg-type]
        self.progress(self.domain, f"agent step {step}: missing {gaps} -> {len(chosen)} page(s)")
        before = len(self.pages)
        by_url = {c.url: c for c in shortlist}
        await self._fetch_many([by_url[u] for u in chosen])
        return len(self.pages) > before

    # ---- main -------------------------------------------------------------------------

    async def run(self) -> EnrichmentResult:
        t0 = time.monotonic()
        try:
            await asyncio.wait_for(self._run(), timeout=self.settings.domain_timeout)
        except asyncio.TimeoutError:
            self.result.errors.append(f"domain timed out after {self.settings.domain_timeout}s")
            self._keep_partial()
        except Exception as exc:  # noqa: BLE001 - last line of defence
            log.exception("unexpected error for %s", self.domain)
            self.result.errors.append(f"unexpected error: {type(exc).__name__}: {exc}")
            self._keep_partial()
        self._finalize_stats()
        self.result.duration_seconds = round(time.monotonic() - t0, 2)
        return self.result

    async def _run(self) -> None:
        home = await self._resolve_home()
        if home is None:
            self.result.status = "failed"
            return

        self.progress(self.domain, "discovering subpages")
        sitemap = await self._sitemap_urls()
        home_links = [(u, a) for u, a in self.discovered.items()]
        ranked = rank_candidates(home_links, sitemap, self.base_url, self.visited)
        plan = plan_pages(ranked, self.settings.max_pages - 1)
        self.progress(self.domain, f"fetching {len(plan)} subpages: "
                      + ", ".join(urlsplit(c.url).path for c in plan))
        await self._fetch_many(plan)

        extraction = await self._extract()
        report = None
        if extraction is not None:
            report = self._ground(extraction)
            self._apply(extraction, report)  # best-so-far survives a later timeout
            for step in range(1, self.settings.agent_steps + 1):
                gaps = find_gaps(extraction, len(report.leaders), len(report.emails))
                if not gaps or len(self.pages) >= self.settings.max_pages + 4:
                    break
                if not await self._agent_step(step, gaps):
                    break
                new = await self._extract()
                if new is None:
                    break
                extraction, report = new, self._ground(new)
                self._apply(extraction, report)
        elif self.llm is not None:
            # LLM failed: still return deterministic signals rather than nothing.
            self.result.contact_emails = sorted(self.signals.emails)[:15]

        if extraction is None or report is None:
            if self.llm is None:
                self.result.contact_emails = sorted(self.signals.emails)[:15]
                self.result.warnings.append("LLM disabled: only deterministic fields extracted")
            self.result.status = "partial"
            return

        r = self.result
        await self._search_linkedin(report)
        self._apply(extraction, report)
        if report.dropped_leaders:
            r.warnings.append("grounding dropped unverified people: "
                              + ", ".join(report.dropped_leaders))
        if report.dropped_emails:
            r.warnings.append("grounding dropped emails not on the site: "
                              + ", ".join(report.dropped_emails))

    def _apply(self, extraction: CompanyExtraction, report) -> None:  # type: ignore[no-untyped-def]
        """Copy a grounded extraction into the result (called after every extraction)."""
        r = self.result
        r.company_name = extraction.company_name
        r.company_overview = extraction.company_overview
        r.target_audience = extraction.target_audience
        r.contact_emails = list(report.emails)
        r.leadership = list(report.leaders)
        r.llm_confidence_rationale = extraction.confidence_rationale
        r.confidence_score, r.confidence_breakdown = compute_confidence(
            extraction, report, r.pages)
        core = bool(r.company_overview and r.target_audience)
        r.status = "success" if core and (r.leadership or r.contact_emails) else "partial"

    def _keep_partial(self) -> None:
        """After a timeout/crash: keep whatever was extracted, or at least the found emails."""
        r = self.result
        if not r.contact_emails and self.signals.emails:
            r.contact_emails = sorted(self.signals.emails)[:15]
        r.status = "partial" if (r.company_overview or r.contact_emails) else "failed"

    def _ground(self, extraction: CompanyExtraction):  # type: ignore[no-untyped-def]
        corpus = "\n".join(p.markdown for p in self.pages)
        corpus += "\n" + "\n".join(f"{lnk.anchor} {lnk.context}"
                                   for lnk in self.signals.linkedin.values())
        host = registrable_host(urlsplit(self.base_url).netloc)
        return ground(extraction, corpus, self.signals, host)

    async def _search_linkedin(self, report) -> None:  # type: ignore[no-untyped-def]
        if self.search is None:
            return
        company = (self.result.company_name or self.domain.split(".")[0])
        if not report.leaders:
            # Agent fallback: the site names nobody, so ask the search engine who leads it.
            self.progress(self.domain, "no leaders on the site; searching for founders")
            for name, role, url in await discover_leaders(self.search, company):
                report.leaders.append(Leader(name=name, role=role, linkedin_url=url,
                                             linkedin_source="search", source="search"))
            if report.leaders:
                self.result.warnings.append(
                    "leadership came from web search (not stated on the website)")
            return
        missing = [p for p in report.leaders if not p.linkedin_url]
        missing.sort(key=lambda p: not _LEADER_ROLE.search(p.role or ""))
        missing = missing[: self.settings.max_search_lookups]
        if not missing:
            return
        self.progress(self.domain, f"searching LinkedIn for {len(missing)} leader(s)")
        hits = await asyncio.gather(
            *(find_linkedin(self.search, p.name, company, p.role) for p in missing),
            return_exceptions=True,
        )
        for person, hit in zip(missing, hits, strict=False):
            if isinstance(hit, str):
                person.linkedin_url = hit
                person.linkedin_source = "search"

    def _finalize_stats(self) -> None:
        r = self.result
        r.crawl.pages_attempted = len(r.pages)
        r.crawl.pages_ok = sum(1 for p in r.pages if p.ok)
        r.crawl.pages_rendered_with_browser = sum(1 for p in r.pages if p.ok and p.via == "browser")
        r.crawl.raw_html_tokens_est = estimate_tokens("x" * self.raw_chars)
        if r.crawl.raw_html_tokens_est and r.crawl.llm_context_tokens_est:
            r.crawl.token_reduction_pct = round(
                100 * (1 - r.crawl.llm_context_tokens_est / r.crawl.raw_html_tokens_est), 1)
        r.usage.llm_calls = self.usage.calls
        r.usage.prompt_tokens = self.usage.prompt_tokens
        r.usage.completion_tokens = self.usage.completion_tokens
        r.usage.total_tokens = self.usage.total_tokens
        r.usage.estimated_cost_usd = estimate_cost(
            self.settings.provider, self.settings.model, self.usage.prompt_tokens,
            self.usage.completion_tokens,
            (self.settings.price_input_per_m, self.settings.price_output_per_m),
        ) if self.llm else 0.0


async def enrich_domains(
    targets: list[str],
    settings: Settings,
    llm: LLMClient | None,
    progress: ProgressFn | None = None,
    fetcher: Fetcher | None = None,
) -> list[EnrichmentResult]:
    """Run all targets concurrently (bounded); results come back in input order."""
    own_fetcher = fetcher is None
    fetcher = fetcher or Fetcher(settings)
    from .search import build_backend

    search = build_backend(settings, fetcher.client)
    sem = asyncio.Semaphore(max(1, settings.concurrency))

    async def one(t: str) -> EnrichmentResult:
        async with sem:
            run = DomainRun(t, settings, fetcher, llm, search, progress)
            res = await run.run()
            if progress:
                progress(res.domain, f"done: {res.status}")
            return res

    try:
        results = await asyncio.gather(*(one(t) for t in targets), return_exceptions=True)
    finally:
        if own_fetcher:
            await fetcher.close()
    out: list[EnrichmentResult] = []
    for t, res in zip(targets, results, strict=False):
        if isinstance(res, EnrichmentResult):
            out.append(res)
        else:  # should be impossible, but never lose a row
            out.append(EnrichmentResult(domain=normalize_target(t)[1], status="failed",
                                        errors=[f"crashed: {res!r}"]))
    return out

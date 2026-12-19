"""Bounded multi-step autonomous enrichment pipeline per company domain."""

from __future__ import annotations

import logging
import time
from urllib.parse import urlparse

from lead_enricher.browser import WebFetcher
from lead_enricher.config import Settings
from lead_enricher.discovery import (
    DiscoveredLink,
    discover_links_from_html,
    discover_sitemap_links,
    normalize_domain,
)
from lead_enricher.llm import LLMCallUsage, LLMExtractor
from lead_enricher.preprocess import (
    PreprocessedPage,
    assemble_domain_context,
    estimate_tokens,
    preprocess_html,
)
from lead_enricher.schemas import (
    CompanyEnrichment,
    ContactCategory,
    ContactPoint,
    PageRecord,
    UsageStats,
    compute_confidence_score,
)
from lead_enricher.search import enrich_missing_leadership_linkedin

logger = logging.getLogger(__name__)


def _infer_email_category(email: str) -> ContactCategory:
    local = email.split("@", 1)[0].lower()
    if any(k in local for k in ("sales", "biz", "partners", "enterprise", "revenue")):
        return "sales"
    if any(k in local for k in ("support", "help", "care", "customer", "success")):
        return "support"
    if any(k in local for k in ("security", "abuse", "trust", "vuln")):
        return "security"
    if any(k in local for k in ("press", "media", "pr", "comms")):
        return "press"
    if any(k in local for k in ("legal", "privacy", "dpo", "compliance")):
        return "legal"
    if any(k in local for k in ("hello", "hi", "info", "contact", "team", "founders")):
        return "general"
    return "other"


def _missing_signals(pages: list[PreprocessedPage]) -> list[str]:
    missing: list[str] = []
    has_email = any(p.emails for p in pages)
    has_leadership_page = any(p.page_type in {"team", "about"} for p in pages)
    has_profile_link = any(p.linkedin_profiles for p in pages)
    if not has_leadership_page or not has_profile_link:
        missing.append("leadership/team names and LinkedIn profiles")
    if not has_email:
        missing.append("public contact emails")
    if not any(p.page_type == "pricing" for p in pages):
        missing.append("target audience / ICP clarity")
    return missing


def _heuristic_pick_next(
    candidates: list[DiscoveredLink],
    visited_types: set[str],
    missing: list[str],
    limit: int,
) -> list[DiscoveredLink]:
    """Deterministically prioritize links that fill missing signals without wasting steps."""
    boost_team = any("leadership" in m for m in missing)
    boost_contact = any("email" in m for m in missing)
    boost_pricing = any("ICP" in m for m in missing)

    def _effective_score(link: DiscoveredLink) -> int:
        score = link.score
        if boost_team and link.page_type in {"team", "about"}:
            score += 40
        if boost_contact and link.page_type in {"contact", "support", "legal", "security"}:
            score += 35
        if boost_pricing and link.page_type in {"pricing", "product"}:
            score += 20
        # Slight penalty for repeating a page type we already crawled
        if link.page_type in visited_types:
            score -= 25
        return score

    ranked = sorted(candidates, key=lambda item: (-_effective_score(item), len(item.url)))
    return ranked[:limit]


async def enrich_domain(
    raw_domain: str,
    *,
    fetcher: WebFetcher,
    llm: LLMExtractor,
    settings: Settings,
) -> CompanyEnrichment:
    """Run the full autonomous crawl -> preprocess -> LLM extract -> enrich pipeline for one domain."""
    started = time.perf_counter()
    domain = normalize_domain(raw_domain)
    errors: list[str] = []
    page_records: list[PageRecord] = []
    preprocessed_pages: list[PreprocessedPage] = []
    usage = LLMCallUsage()
    context = None

    if not domain:
        return CompanyEnrichment(
            domain=raw_domain,
            status="failed",
            errors=["Empty or invalid domain input."],
        )

    homepage_url = f"https://{domain}/"
    logger.info("[%s] Starting enrichment (max_pages=%d)", domain, settings.max_pages_per_domain)

    try:
        context = await fetcher.new_context()

        # --- Step 1: Fetch Homepage ---
        home_result = await fetcher.fetch(homepage_url, context=context)
        home_record = PageRecord(
            url=home_result.final_url,
            page_type="homepage",
            status_code=home_result.status_code,
            fetch_method=home_result.fetch_method,
            raw_html_chars=len(home_result.html),
            blocked=home_result.blocked,
            error=home_result.error,
        )
        page_records.append(home_record)

        if home_result.blocked:
            errors.append(home_result.error or "Homepage blocked by anti-bot challenge.")
            # Optional search enrichment may still identify company leadership without bypassing WAF
            leaders, search_warnings = await enrich_missing_leadership_linkedin(domain, [], settings)
            errors.extend(search_warnings)
            score, breakdown = compute_confidence_score(
                homepage_ok=False,
                extra_pages_ok=0,
                company_overview="",
                target_audience_icp="",
                contact_points=[],
                key_leadership=leaders,
                blocked_count=1,
            )
            return CompanyEnrichment(
                domain=domain,
                status="partial" if leaders else "blocked",
                key_leadership=leaders,
                data_confidence_score=score,
                confidence_breakdown=breakdown,
                pages_crawled=page_records,
                errors=errors,
                usage_stats=UsageStats(
                    raw_html_chars=len(home_result.html),
                    duration_seconds=round(time.perf_counter() - started, 2),
                ),
            )

        if home_result.error or not home_result.html.strip():
            errors.append(home_result.error or "Homepage returned empty HTML.")
            duration = round(time.perf_counter() - started, 2)
            return CompanyEnrichment(
                domain=domain,
                status="failed",
                pages_crawled=page_records,
                errors=errors,
                usage_stats=UsageStats(duration_seconds=duration),
            )

        home_clean = preprocess_html(
            home_result.html,
            url=home_result.final_url,
            page_type="homepage",
            max_page_tokens=settings.max_page_tokens,
            model=llm.model,
        )
        home_record.clean_chars = len(home_clean.clean_markdown)
        preprocessed_pages.append(home_clean)

        # --- Step 2: Discover Internal Links + Optional Sitemap ---
        visited_urls: set[str] = {homepage_url.rstrip("/"), home_result.final_url.rstrip("/")}
        visited_urls.add(homepage_url)
        visited_urls.add(home_result.final_url)

        candidate_map: dict[str, DiscoveredLink] = {}
        for link in discover_links_from_html(
            home_result.html,
            base_url=home_result.final_url,
            root_domain=domain,
            exclude_urls=visited_urls,
        ):
            candidate_map[link.url] = link

        sitemap_links = await discover_sitemap_links(domain, user_agent=settings.user_agent)
        for link in sitemap_links:
            if link.url not in visited_urls and link.url not in candidate_map:
                candidate_map[link.url] = link

        # --- Step 3: Bounded Agentic Navigation Loop ---
        steps = 0
        while (
            len(preprocessed_pages) < settings.max_pages_per_domain
            and steps < settings.max_agent_steps
            and candidate_map
        ):
            steps += 1
            remaining_pages = settings.max_pages_per_domain - len(preprocessed_pages)
            missing = _missing_signals(preprocessed_pages)
            candidates = list(candidate_map.values())
            visited_types = {p.page_type for p in preprocessed_pages}
            batch_limit = min(2, remaining_pages)

            selected: list[DiscoveredLink] = []
            if settings.enable_agentic_nav and llm.is_configured:
                try:
                    picked_urls = await llm.select_next_urls(
                        domain=domain,
                        candidates=candidates,
                        missing_signals=missing,
                        max_pick=batch_limit,
                        usage=usage,
                    )
                    selected = [candidate_map[u] for u in picked_urls if u in candidate_map]
                except Exception as exc:
                    logger.debug("[%s] Agentic nav fallback to heuristic: %s", domain, exc)

            if not selected:
                selected = _heuristic_pick_next(candidates, visited_types, missing, limit=batch_limit)

            if not selected:
                break

            for target in selected:
                candidate_map.pop(target.url, None)
                if target.url in visited_urls or len(preprocessed_pages) >= settings.max_pages_per_domain:
                    continue
                visited_urls.add(target.url)

                result = await fetcher.fetch(target.url, context=context)
                visited_urls.add(result.final_url)
                rec = PageRecord(
                    url=result.final_url,
                    page_type=target.page_type,
                    status_code=result.status_code,
                    fetch_method=result.fetch_method,
                    raw_html_chars=len(result.html),
                    blocked=result.blocked,
                    error=result.error,
                )
                page_records.append(rec)

                if result.blocked:
                    errors.append(f"Blocked on {target.url}: {result.error}")
                    continue
                if result.error or not result.html.strip():
                    errors.append(f"Failed {target.url}: {result.error or 'empty body'}")
                    continue

                cleaned = preprocess_html(
                    result.html,
                    url=result.final_url,
                    page_type=target.page_type,
                    max_page_tokens=settings.max_page_tokens,
                    model=llm.model,
                )
                rec.clean_chars = len(cleaned.clean_markdown)
                preprocessed_pages.append(cleaned)

                # Feed newly discovered high-signal subpages back into candidate pool
                if len(preprocessed_pages) < settings.max_pages_per_domain:
                    for new_link in discover_links_from_html(
                        result.html,
                        base_url=result.final_url,
                        root_domain=domain,
                        exclude_urls=visited_urls,
                    ):
                        # Only add high-signal paths from subpages to avoid link drift
                        if new_link.score >= 70 and new_link.url not in candidate_map:
                            candidate_map[new_link.url] = new_link

        # --- Step 4: Context Optimization & Token Accounting ---
        context_markdown = assemble_domain_context(
            preprocessed_pages,
            max_domain_tokens=settings.max_domain_tokens,
            model=llm.model,
        )
        raw_html_chars = sum(p.raw_html_chars for p in preprocessed_pages)
        clean_chars = sum(len(p.clean_markdown) for p in preprocessed_pages)
        est_raw_tokens = max(1, raw_html_chars // 4) if raw_html_chars else 0
        sent_tokens = estimate_tokens(context_markdown, model=llm.model)
        tokens_saved_pct = (
            round(max(0.0, (1.0 - (sent_tokens / est_raw_tokens)) * 100.0), 1)
            if est_raw_tokens > 0
            else 0.0
        )

        # Deterministic fallbacks gathered before DOM stripping
        deterministic_emails: dict[str, ContactPoint] = {}
        company_linkedin_url: str | None = None
        for p in preprocessed_pages:
            for artifact in p.emails:
                if artifact.email not in deterministic_emails:
                    deterministic_emails[artifact.email] = ContactPoint(
                        email=artifact.email,
                        category=_infer_email_category(artifact.email),
                        source_url=artifact.source_url,
                    )
            if not company_linkedin_url and p.linkedin_company_urls:
                company_linkedin_url = p.linkedin_company_urls[0]

        # --- Step 5: Strict Structured LLM Extraction ---
        overview = ""
        icp = ""
        contacts = list(deterministic_emails.values())
        leaders = []

        if llm.is_configured:
            try:
                payload = await llm.extract_lead(domain, context_markdown, usage=usage)
                overview = payload.company_overview.strip()
                icp = payload.target_audience_icp.strip()

                # Merge LLM contacts with deterministic emails (deduplicated, grounded)
                merged_emails: dict[str, ContactPoint] = dict(deterministic_emails)
                for cp in payload.contact_points:
                    if cp.email not in merged_emails:
                        # Only accept LLM emails that actually appeared in the preprocessed context
                        if cp.email in context_markdown.lower():
                            merged_emails[cp.email] = cp
                contacts = list(merged_emails.values())
                leaders = payload.key_leadership
            except Exception as exc:
                msg = f"LLM extraction failed; emitted deterministic partial data: {exc}"
                logger.warning("[%s] %s", domain, msg)
                errors.append(msg)
                overview = home_clean.meta_description.strip()
        else:
            errors.append(
                "No LLM API key configured (GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY); deterministic signals only."
            )
            overview = home_clean.meta_description.strip()

        # --- Step 6: Optional Bonus Search Enrichment for Missing LinkedIn URLs ---
        leaders, search_warnings = await enrich_missing_leadership_linkedin(domain, leaders, settings)
        errors.extend(search_warnings)

        # --- Step 7: Transparent Confidence Score & Final Status ---
        blocked_count = sum(1 for r in page_records if r.blocked)
        failed_pages_count = sum(
            1 for r in page_records if (not r.blocked) and r.error and urlparse(r.url).path != "/"
        )
        extra_pages_ok = max(0, len(preprocessed_pages) - 1)

        score, breakdown = compute_confidence_score(
            homepage_ok=True,
            extra_pages_ok=extra_pages_ok,
            company_overview=overview,
            target_audience_icp=icp,
            contact_points=contacts,
            key_leadership=leaders,
            blocked_count=blocked_count,
            failed_pages_count=failed_pages_count,
        )

        if overview and icp and not errors:
            status = "success"
        elif overview and icp:
            status = "partial"
        else:
            status = "partial"

        stats = UsageStats(
            raw_html_chars=raw_html_chars,
            clean_chars=clean_chars,
            estimated_raw_tokens=est_raw_tokens,
            sent_content_tokens=sent_tokens,
            tokens_saved_pct=tokens_saved_pct,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
            estimated_cost_usd=usage.estimated_cost_usd,
            llm_calls=usage.llm_calls,
            duration_seconds=round(time.perf_counter() - started, 2),
        )

        return CompanyEnrichment(
            domain=domain,
            status=status,
            company_overview=overview,
            target_audience_icp=icp,
            contact_points=contacts,
            key_leadership=leaders,
            company_linkedin_url=company_linkedin_url,
            data_confidence_score=score,
            confidence_breakdown=breakdown,
            pages_crawled=page_records,
            errors=errors,
            usage_stats=stats,
        )

    except Exception as exc:
        logger.exception("[%s] Unexpected enrichment failure", domain)
        errors.append(f"Unexpected error: {exc}")
        return CompanyEnrichment(
            domain=domain,
            status="failed",
            pages_crawled=page_records,
            errors=errors,
            usage_stats=UsageStats(duration_seconds=round(time.perf_counter() - started, 2)),
        )
    finally:
        if context is not None:
            try:
                await context.close()
            except Exception:
                pass

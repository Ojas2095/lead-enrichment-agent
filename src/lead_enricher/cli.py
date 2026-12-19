"""Command-line interface for the Autonomous Lead Enrichment Agent."""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from lead_enricher.agent import enrich_domain
from lead_enricher.browser import WebFetcher
from lead_enricher.config import DEFAULT_DOMAINS, Settings
from lead_enricher.discovery import normalize_domain
from lead_enricher.exporters import write_csv, write_json
from lead_enricher.llm import LLMExtractor
from lead_enricher.schemas import CompanyEnrichment


def _load_domains_from_file(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Domain input file not found: {path}")
    domains: list[str] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if not row:
                    continue
                first = row[0].strip()
                if first and first.lower() not in {"domain", "url", "website", "company"}:
                    domains.append(first)
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.split("#", 1)[0].strip()
            if stripped:
                domains.append(stripped)
    return domains


def collect_domains(raw_domains: Sequence[str], input_file: Path | None) -> list[str]:
    """Combine CLI/file domains, fall back to defaults, normalize, and deduplicate."""
    candidates: list[str] = list(raw_domains)
    if input_file is not None:
        candidates.extend(_load_domains_from_file(input_file))
    if not candidates:
        candidates = list(DEFAULT_DOMAINS)

    seen: set[str] = set()
    normalized: list[str] = []
    for raw in candidates:
        host = normalize_domain(raw)
        if host and host not in seen:
            seen.add(host)
            normalized.append(host)
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lead-enricher",
        description="Autonomous Lead Enrichment Agent (Playwright + Token Optimization + Structured LLM).",
    )
    parser.add_argument(
        "domains",
        nargs="*",
        help="Target company domains (defaults to: postman.com supabase.com vapi.ai).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional .txt or .csv file containing target domains.",
    )
    parser.add_argument("--max-pages", type=int, default=None, help="Maximum pages crawled per domain.")
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum agent navigation steps per domain.")
    parser.add_argument("--timeout", type=float, default=None, help="Per-page navigation timeout in seconds.")
    parser.add_argument("--concurrency", type=int, default=None, help="Max concurrent domains.")
    parser.add_argument(
        "--agentic-nav",
        action="store_true",
        help="Use LLM-guided URL selection inside the bounded navigation loop.",
    )
    parser.add_argument(
        "--use-search",
        action="store_true",
        help="Enrich missing founder LinkedIn URLs via Tavily or SerpAPI if configured.",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON file path.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Output CSV file path.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=False, show_path=False)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _render_summary_table(results: Sequence[CompanyEnrichment], console: Console) -> None:
    table = Table(title="Lead Enrichment Summary", show_lines=False)
    table.add_column("Domain", style="bold cyan")
    table.add_column("Status")
    table.add_column("Pages", justify="right")
    table.add_column("Emails", justify="right")
    table.add_column("Leaders", justify="right")
    table.add_column("Tokens Saved", justify="right")
    table.add_column("LLM Tokens", justify="right")
    table.add_column("Est. Cost", justify="right")
    table.add_column("Confidence", justify="right")

    total_tokens = 0
    total_cost = 0.0
    for item in results:
        status_style = {
            "success": "green",
            "partial": "yellow",
            "blocked": "magenta",
            "failed": "red",
        }.get(item.status, "white")
        st = item.usage_stats
        total_tokens += st.total_tokens
        total_cost += st.estimated_cost_usd
        table.add_row(
            item.domain,
            f"[{status_style}]{item.status}[/{status_style}]",
            str(len(item.pages_crawled)),
            str(len(item.contact_points)),
            str(len(item.key_leadership)),
            f"{st.tokens_saved_pct:.1f}%",
            f"{st.total_tokens:,}",
            f"${st.estimated_cost_usd:.5f}",
            f"{item.data_confidence_score:.2f}",
        )

    console.print()
    console.print(table)
    console.print(
        f"[bold]Batch totals:[/bold] {len(results)} domain(s) | "
        f"{total_tokens:,} tokens | est. ${total_cost:.5f} USD"
    )


async def _run_batch(domains: Sequence[str], settings: Settings, console: Console) -> list[CompanyEnrichment]:
    llm = LLMExtractor(settings)
    if not llm.is_configured:
        console.print(
            "[yellow]Warning:[/yellow] No LLM API key detected in environment/.env. "
            "Running in deterministic-only mode (crawl + signals + meta description)."
        )
    else:
        console.print(f"[dim]LLM provider: {llm.provider} | model: {llm.model}[/dim]")

    semaphore = asyncio.Semaphore(settings.domain_concurrency)
    results_by_index: dict[int, CompanyEnrichment] = {}

    async with WebFetcher(
        timeout_seconds=settings.page_timeout_seconds,
        user_agent=settings.user_agent,
    ) as fetcher:

        async def _worker(idx: int, domain: str) -> None:
            async with semaphore:
                result = await enrich_domain(domain, fetcher=fetcher, llm=llm, settings=settings)
                results_by_index[idx] = result
                # Save incremental progress atomically after every completed domain
                partial = [results_by_index[i] for i in sorted(results_by_index)]
                write_json(partial, settings.out_json, model=llm.model, provider=llm.provider)
                write_csv(partial, settings.out_csv)

        await asyncio.gather(*(_worker(idx, dom) for idx, dom in enumerate(domains)))

    return [results_by_index[i] for i in range(len(domains))]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = Settings.from_env(args.env_file)
    if args.max_pages is not None:
        settings.max_pages_per_domain = max(1, args.max_pages)
    if args.max_steps is not None:
        settings.max_agent_steps = max(1, args.max_steps)
    if args.timeout is not None:
        settings.page_timeout_seconds = max(3.0, args.timeout)
    if args.concurrency is not None:
        settings.domain_concurrency = max(1, args.concurrency)
    if args.agentic_nav:
        settings.enable_agentic_nav = True
    if args.use_search:
        settings.use_search = True
    if args.out_json is not None:
        settings.out_json = args.out_json
    if args.out_csv is not None:
        settings.out_csv = args.out_csv
    settings.verbose = bool(args.verbose)

    _configure_logging(settings.verbose)
    console = Console()

    domains = collect_domains(args.domains, args.input)
    if not domains:
        console.print("[red]No valid domains provided.[/red]")
        return 1

    console.print(f"[bold]Enriching {len(domains)} domain(s):[/bold] {', '.join(domains)}")
    results = asyncio.run(_run_batch(domains, settings, console))
    _render_summary_table(results, console)
    console.print(f"[green]Saved JSON:[/green] {settings.out_json}")
    console.print(f"[green]Saved CSV:[/green]  {settings.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line entry point.

Examples:
    python -m lead_enricher postman.com supabase.com vapi.ai
    python -m lead_enricher --file domains.txt --provider openai --output out/output.json
    python -m lead_enricher vapi.ai --no-llm --save-pages runs/pages     # crawl + clean only
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from . import __version__
from .config import PROVIDERS, load_settings
from .llm import LLMError, build_llm
from .models import EnrichmentResult
from .output import write_csv, write_json
from .pipeline import enrich_domains

console = Console(record=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="lead-enricher",
        description="Crawl company websites and extract structured lead intelligence with an LLM.",
    )
    p.add_argument("domains", nargs="*", help="Domains or URLs, e.g. postman.com")
    p.add_argument("-f", "--file", help="Text file with one domain per line")
    p.add_argument("-o", "--output", default="output/output.json", help="JSON output path")
    p.add_argument("--csv", default="output/output.csv", help="CSV output path ('' to skip)")
    p.add_argument("--provider", choices=sorted(PROVIDERS), help="LLM provider (default: .env)")
    p.add_argument("--model", help="Model name (default: provider's default)")
    p.add_argument("--no-llm", action="store_true", help="Crawl and clean only; no LLM calls")
    p.add_argument("--max-pages", type=int, help="Pages per domain in the first pass")
    p.add_argument("--render", choices=["auto", "always", "never"], help="Headless browser use")
    p.add_argument("--concurrency", type=int, help="Domains processed in parallel")
    p.add_argument("--agent-steps", type=int, help="Max gap-filling navigation steps")
    p.add_argument("--domain-timeout", type=float,
                   help="Seconds per domain before keeping what was found so far (default 420)")
    p.add_argument("--search", choices=["tavily", "serpapi", "duckduckgo", "none"],
                   help="LinkedIn lookup provider for leaders without a profile link")
    p.add_argument("--no-robots", action="store_true", help="Do not check robots.txt")
    p.add_argument("--save-pages", metavar="DIR", help="Save cleaned markdown of every page")
    p.add_argument("--log-file", metavar="PATH", help="Save this terminal session as text")
    p.add_argument("--env-file", default=".env", help="Path to .env (default: .env)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def read_targets(args: argparse.Namespace) -> list[str]:
    targets = list(args.domains)
    if args.file:
        for line in Path(args.file).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                targets.append(line)
    seen: set[str] = set()
    return [t for t in targets if not (t.lower() in seen or seen.add(t.lower()))]  # type: ignore[func-returns-value]


def summary_table(results: list[EnrichmentResult]) -> Table:
    table = Table(title="Lead enrichment results", show_lines=False)
    for col, kw in [("Domain", {}), ("Status", {}), ("Leaders", {"justify": "right"}),
                    ("Emails", {"justify": "right"}), ("Confidence", {"justify": "right"}),
                    ("Pages", {"justify": "right"}), ("Ctx tokens", {"justify": "right"}),
                    ("LLM tokens", {"justify": "right"}), ("Cost $", {"justify": "right"}),
                    ("Time s", {"justify": "right"})]:
        table.add_column(col, **kw)  # type: ignore[arg-type]
    colors = {"success": "green", "partial": "yellow", "failed": "red"}
    for r in results:
        cost = r.usage.estimated_cost_usd
        table.add_row(
            r.domain, f"[{colors[r.status]}]{r.status}[/]", str(len(r.leadership)),
            str(len(r.contact_emails)), f"{r.confidence_score:.2f}",
            f"{r.crawl.pages_ok}/{r.crawl.pages_attempted}",
            f"{r.crawl.llm_context_tokens_est:,}", f"{r.usage.total_tokens:,}",
            "n/a" if cost is None else f"{cost:.4f}", f"{r.duration_seconds:.1f}",
        )
    return table


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
    )
    for noisy in ("httpx", "httpcore", "openai", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    targets = read_targets(args)
    if not targets:
        console.print("[red]No domains given.[/] Pass domains or --file domains.txt")
        return 2

    try:
        settings = load_settings(
            env_file=args.env_file, provider=args.provider, model=args.model,
            max_pages=args.max_pages, render_mode=args.render, concurrency=args.concurrency,
            agent_steps=args.agent_steps, search_provider=args.search,
            domain_timeout=args.domain_timeout,
            save_pages_dir=args.save_pages,
            respect_robots=False if args.no_robots else None,
            use_llm=False if args.no_llm else None,
        )
    except ValueError as exc:
        console.print(f"[red]Config error:[/] {exc}")
        return 2

    llm = None
    if settings.use_llm:
        try:
            llm = build_llm(settings)
        except LLMError as exc:
            console.print(f"[red]{exc}[/]")
            return 2

    console.rule(f"[bold]lead-enricher {__version__}")
    console.print(
        f"targets: {', '.join(targets)}\n"
        f"llm: {settings.provider}/{settings.model} ({settings.structured_mode})"
        if llm else f"targets: {', '.join(targets)}\nllm: disabled (--no-llm)"
    )
    console.print(f"render: {settings.render_mode} | max pages: {settings.max_pages} | "
                  f"agent steps: {settings.agent_steps} | search: {settings.search_provider} | "
                  f"robots.txt: {'on' if settings.respect_robots else 'off'}\n")

    def progress(domain: str, msg: str) -> None:
        console.print(f"[cyan]{domain:<18}[/] {msg}")

    t0 = time.monotonic()
    results = asyncio.run(enrich_domains(targets, settings, llm, progress))

    out_json = write_json(results, args.output)
    console.print()
    console.print(summary_table(results))
    console.print(f"\nJSON: {out_json}")
    if args.csv:
        console.print(f"CSV:  {write_csv(results, args.csv)}")
    total_cost = sum(r.usage.estimated_cost_usd or 0 for r in results)
    console.print(f"Total: {sum(r.usage.total_tokens for r in results):,} LLM tokens, "
                  f"~${total_cost:.4f}, {time.monotonic() - t0:.1f}s")
    for r in results:
        for err in r.errors:
            console.print(f"[yellow]{r.domain}: {err}[/]")
    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        console.save_text(args.log_file)
    return 0 if any(r.status != "failed" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

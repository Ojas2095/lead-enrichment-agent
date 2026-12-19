"""Write results as JSON (full fidelity) and CSV (one flat row per domain)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import EnrichmentResult

CSV_COLUMNS = [
    "domain", "status", "company_name", "company_overview", "target_audience",
    "contact_emails", "leadership", "confidence_score", "pages_ok", "pages_attempted",
    "llm_context_tokens_est", "token_reduction_pct", "total_tokens", "estimated_cost_usd",
    "duration_seconds", "errors",
]


def write_json(results: list[EnrichmentResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [r.model_dump(mode="json") for r in results]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _leaders_cell(r: EnrichmentResult) -> str:
    parts = []
    for p in r.leadership:
        s = p.name + (f" ({p.role})" if p.role else "")
        if p.linkedin_url:
            s += f" <{p.linkedin_url}>"
        parts.append(s)
    return " | ".join(parts)


def write_csv(results: list[EnrichmentResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig adds a BOM so Excel on Windows shows accented names correctly.
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "domain": r.domain,
                "status": r.status,
                "company_name": r.company_name or "",
                "company_overview": r.company_overview or "",
                "target_audience": r.target_audience or "",
                "contact_emails": "; ".join(r.contact_emails),
                "leadership": _leaders_cell(r),
                "confidence_score": r.confidence_score,
                "pages_ok": r.crawl.pages_ok,
                "pages_attempted": r.crawl.pages_attempted,
                "llm_context_tokens_est": r.crawl.llm_context_tokens_est,
                "token_reduction_pct": r.crawl.token_reduction_pct,
                "total_tokens": r.usage.total_tokens,
                "estimated_cost_usd": r.usage.estimated_cost_usd,
                "duration_seconds": r.duration_seconds,
                "errors": "; ".join(r.errors),
            })
    return path

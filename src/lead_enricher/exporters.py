"""Atomic JSON and flattened CSV exporters for enrichment results."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Sequence

from lead_enricher.schemas import CompanyEnrichment, utc_now_iso

CSV_COLUMNS = [
    "domain",
    "status",
    "company_overview",
    "target_audience_icp",
    "contact_emails",
    "key_leadership",
    "leadership_linkedin_urls",
    "company_linkedin_url",
    "data_confidence_score",
    "pages_crawled_count",
    "pages_crawled",
    "tokens_saved_pct",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "duration_seconds",
    "errors",
    "extracted_at",
]


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(content)
    os.replace(tmp_path, path)


def write_json(results: Sequence[CompanyEnrichment], output_path: Path, *, model: str, provider: str | None) -> None:
    """Write structured enrichment results atomically as formatted JSON."""
    total_tokens = sum(r.usage_stats.total_tokens for r in results)
    total_cost = round(sum(r.usage_stats.estimated_cost_usd for r in results), 6)
    payload = {
        "generated_at": utc_now_iso(),
        "provider": provider or "none",
        "model": model,
        "domains_count": len(results),
        "total_tokens": total_tokens,
        "total_estimated_cost_usd": total_cost,
        "results": [item.model_dump() for item in results],
    }
    _atomic_write_text(output_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_csv(results: Sequence[CompanyEnrichment], output_path: Path) -> None:
    """Write flattened enrichment results atomically as UTF-8 CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for item in results:
            writer.writerow(item.to_csv_row())
    os.replace(tmp_path, output_path)

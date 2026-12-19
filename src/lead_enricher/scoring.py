"""Data confidence score.

An LLM's self-reported confidence alone is poorly calibrated, so the final score blends it
with things we can measure:

    final = 0.45 * completeness  +  0.20 * coverage  +  0.35 * llm_self_assessment
            - 0.25 * hallucination_rate

* completeness - weighted presence of each target field (overview, ICP, emails, leaders,
  leaders with LinkedIn).
* coverage     - did we actually read the pages that hold this information (about/team/contact)?
* hallucination_rate - share of LLM-proposed people/emails that grounding had to drop.
"""

from __future__ import annotations

from .extractor import GroundingReport
from .models import CompanyExtraction, PageRecord

FIELD_WEIGHTS = {
    "overview": 0.25,
    "target_audience": 0.20,
    "contact_emails": 0.15,
    "leadership": 0.25,
    "leadership_linkedin": 0.15,
}


def compute_confidence(
    extraction: CompanyExtraction,
    grounding: GroundingReport,
    pages: list[PageRecord],
) -> tuple[float, dict[str, float]]:
    fields = {
        "overview": 1.0 if len(extraction.company_overview) >= 40 else 0.0,
        "target_audience": 1.0 if len(extraction.target_audience) >= 15 else 0.0,
        "contact_emails": 1.0 if grounding.emails else 0.0,
        "leadership": min(1.0, len(grounding.leaders) / 2),
        "leadership_linkedin": (
            sum(1 for p in grounding.leaders if p.linkedin_url) / len(grounding.leaders)
            if grounding.leaders else 0.0
        ),
    }
    completeness = sum(FIELD_WEIGHTS[k] * v for k, v in fields.items())

    ok_categories = {p.category for p in pages if p.ok}
    key = {"home", "about", "team", "contact"}
    coverage = len(ok_categories & key) / len(key)

    proposed = len(extraction.leadership) + len(extraction.contact_emails)
    dropped = len(grounding.dropped_leaders) + len(grounding.dropped_emails)
    halluc = dropped / proposed if proposed else 0.0

    score = 0.45 * completeness + 0.20 * coverage + 0.35 * extraction.confidence_score
    score -= 0.25 * halluc
    score = round(max(0.0, min(1.0, score)), 2)
    breakdown = {
        "completeness": round(completeness, 2),
        "page_coverage": round(coverage, 2),
        "llm_self_assessment": round(extraction.confidence_score, 2),
        "hallucination_rate": round(halluc, 2),
    }
    return score, breakdown

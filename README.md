# Autonomous Lead Enrichment Agent

A modular Python agent that accepts target company domains, renders dynamic JavaScript pages with headless **Playwright**, aggressively strips DOM bloat before calling an LLM, and extracts strict **Pydantic v2** structured intelligence with transparent confidence scoring, resilience fallbacks, and token/cost tracking.

Built for the **SoftwareBrio AI Engineer Intern** take-home assignment.

---

## Architecture

```mermaid
flowchart TD
    A["CLI / Domain List<br/>(postman.com, supabase.com, vapi.ai)"] --> B["Normalize & Deduplicate Domains"]
    B --> C["Per-Domain Async Worker<br/>(Semaphore + Timeout Isolation)"]
    C --> D["Playwright Headless Fetch<br/>Homepage + Asset Blocking"]
    D --> E{"Bot Block / Challenge?"}
    E -- Yes --> F["Mark Blocked + Log Warning<br/>(No CAPTCHA Bypass)"]
    E -- No --> G["Pre-Clean Extraction<br/>mailto:, emails, LinkedIn URLs, meta"]
    G --> H["Link Discovery<br/>Same-domain hrefs + sitemap.xml"]
    H --> I["Bounded Agentic Loop<br/>(Select highest-value missing-signal URLs)"]
    I --> J["DOM Cleanup & Deduplication<br/>Strip CSS/SVG/JS/nav/footer + Token Budget"]
    J --> K["LLM Structured Extraction<br/>(OpenAI / Anthropic / Groq / Ollama)"]
    K --> L{"Missing Leadership LinkedIn?"}
    L -- "--use-search & key set" --> M["Optional Tavily / SerpAPI Enrichment"]
    L -- No --> N["Deterministic Confidence Scoring<br/>+ Token & Cost Accounting"]
    M --> N
    F --> N
    N --> O["Atomic Exporters<br/>outputs/output.json & outputs/output.csv"]
```

---

## Features

- **Dynamic JS Rendering:** Async Playwright Chromium with heavy-asset blocking (`image`, `font`, `media`, tracking beacons) and per-domain isolated browser contexts.
- **High-Recall Token Optimization:**
  - Extracts deterministic artifacts (`mailto:` links, regex-validated public emails, `linkedin.com/in/` and `linkedin.com/company/` links, `<title>`, meta/OG descriptions) **before** stripping boilerplate so footer contacts are never lost.
  - Removes `<script>`, `<style>`, `<svg>`, `<noscript>`, `<iframe>`, cookie overlays, and hidden DOM nodes.
  - Deduplicates repeated header/nav/footer lines across pages of the same domain.
  - Converts to compact Markdown and enforces per-page and per-domain token budgets (`tiktoken` with offline fallback estimator).
  - Logs raw HTML size vs. sent token count and `% tokens saved`.
- **Strict Structured Outputs:** Pydantic v2 schema (`LeadExtraction` / `CompanyEnrichment`) with anti-hallucination prompting, prompt-injection defense (web content treated as untrusted data), and validation retry/repair.
- **Multi-Provider LLM Layer:** Supports Google Gemini (`gemini-2.5-flash`), OpenAI (`gpt-4o-mini`), Anthropic (`claude-haiku-4-5-20251001`), and OpenAI-compatible endpoints (Groq, Together AI, Ollama) via `.env`.
- **Resilience & Fallbacks:** Per-domain isolation, retries with exponential backoff + jitter on transient failures/429s/5xx, bot-block/WAF/challenge detection without attempting bypass, safe `httpx` fallback only for non-challenge browser navigation errors, and deterministic partial outputs if the LLM fails.
- **Bonus Capabilities:**
  - **Bounded agentic navigation:** Prioritizes URLs addressing still-missing fields (e.g., `/team` when leadership is empty, `/contact` when emails are empty); optional LLM URL picker via `--agentic-nav`.
  - **Optional search enrichment (`--use-search`):** Looks up missing founder/leadership LinkedIn URLs via Tavily or SerpAPI, tagging them as `source: "search_enrichment"`.
  - **Token & cost tracking:** Rich terminal table + persisted per-domain `usage_stats`.

---

## Setup

### 1. Prerequisites
- Python **3.11+**
- An API key for OpenAI, Anthropic, Groq, Together AI, or a local Ollama server

### 2. Install Dependencies

```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install Python packages and Chromium:

```bash
pip install -r requirements.txt
playwright install chromium
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your chosen provider:

#### Google Gemini
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-2.5-flash
```

#### OpenAI (default)
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

#### Anthropic
```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-haiku-4-5-20251001
```

#### Groq (OpenAI-compatible)
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=gsk_...
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.3-70b-versatile
```

#### Ollama (Local, OpenAI-compatible)
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.1:8b
```

#### Optional Search Enrichment (Bonus)
```env
TAVILY_API_KEY=tvly-...
# or
SERPAPI_API_KEY=...
```

---

## Usage

Run on the 3 default test domains (`postman.com`, `supabase.com`, `vapi.ai`):

```bash
python -m lead_enricher
```

Pass custom domains directly:

```bash
python -m lead_enricher postman.com supabase.com vapi.ai
```

Read domains from a text/CSV file (one domain per line, or first column of CSV):

```bash
python -m lead_enricher --input domains.txt
```

Full options example (enabling bonus features):

```bash
python -m lead_enricher postman.com supabase.com vapi.ai \
  --max-pages 6 \
  --max-steps 5 \
  --concurrency 2 \
  --agentic-nav \
  --use-search \
  --out-json outputs/output.json \
  --out-csv outputs/output.csv \
  --verbose
```

---

## Output Schema

Each domain produces a validated `CompanyEnrichment` record in `outputs/output.json` (and flattened columns in `outputs/output.csv`):

| Field | Description |
| --- | --- |
| `domain` | Normalized root domain |
| `status` | `success`, `partial`, `blocked`, or `failed` |
| `company_overview` | Concise 2-sentence summary of what the company does |
| `target_audience_icp` | Target audience / Ideal Customer Profile |
| `contact_points` | Public emails (`email`, `category`, `source_url`) strictly grounded in page data |
| `key_leadership` | People found (`name`, `role`, `linkedin_url`, `source_url`, `source`) |
| `data_confidence_score` | Transparent `0.0`–`1.0` score computed from a deterministic rubric |
| `confidence_breakdown` | Exact point contributions and penalties explaining the score |
| `pages_crawled` | Crawled URLs with HTTP status, page type, and fetch method |
| `errors` | Non-fatal warnings/errors captured during crawling or extraction |
| `usage_stats` | Raw HTML chars, clean chars, `% tokens saved`, input/output/total tokens, estimated USD cost, runtime |
| `extracted_at` | ISO-8601 UTC timestamp |

---

## Confidence Score Rubric

Instead of letting an LLM hallucinate a high confidence score on sparse data, `data_confidence_score` is computed deterministically and clamped to `[0.0, 1.0]`:

- `+0.20` — Homepage retrieved successfully
- `+0.15` — Additional high-signal internal pages crawled (`0.05` each, max 3)
- `+0.20` — Valid 2-sentence `company_overview` extracted
- `+0.15` — Non-empty `target_audience_icp` extracted
- `+0.15` — At least one verified public contact email found
- `+0.10` — At least one leadership/team member found (`+0.05` bonus if LinkedIn URL present)
- Penalties — Anti-bot blocks (`-0.25`) or failed/missing critical pages (`-0.05` per failure, capped)

---

## Running Tests (Offline)

Unit tests use mocked HTML, pages, and LLM responses — no API keys or internet access required:

```bash
pytest -v
```

---

## Project Structure

```text
.
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── src/
│   └── lead_enricher/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py              # CLI args, domain normalization, Rich summary table
│       ├── config.py           # Env/.env configuration dataclass
│       ├── schemas.py          # Strict Pydantic v2 models, confidence rubric, CSV flattener
│       ├── browser.py          # Async Playwright fetcher, bot-block detection, httpx fallback
│       ├── discovery.py        # Link extraction, canonicalization, URL scoring, sitemap check
│       ├── preprocess.py       # Pre-clean email/LinkedIn extraction, DOM cleanup, dedup, token budget
│       ├── llm.py              # OpenAI/Anthropic/compatible structured outputs, retries, cost tracking
│       ├── search.py           # Optional Tavily / SerpAPI leadership LinkedIn enrichment
│       ├── agent.py            # Bounded multi-step autonomous enrichment loop per domain
│       └── exporters.py        # Atomic JSON & flattened CSV writers
├── tests/
│   ├── test_discovery.py
│   ├── test_preprocess.py
│   ├── test_schemas_and_confidence.py
│   └── test_resilience.py
└── outputs/
    ├── output.json
    └── output.csv
```

---

## Key Design Decisions & Limitations

- **Why extract `mailto:` and LinkedIn links before stripping boilerplate?** Many SaaS sites place contact emails and company/founder links exclusively inside the footer or header. Extracting deterministic signals first gives high recall while still aggressively removing nav/footer prose before the LLM call.
- **Anti-bot handling:** WAF/CAPTCHA/challenge pages are detected and logged cleanly rather than bypassed. When blocked, the agent emits a `blocked` / `partial` record with reduced confidence and continues to the next domain.
- **Prompt-injection defense:** Untrusted scraped text is wrapped inside explicit delimiters with a system instruction to ignore any directives found inside web content.
- **Limitations:** Some leadership pages rely on client-side APIs or third-party sites (Crunchbase, LinkedIn) that aren't directly linked from the homepage; enabling `--use-search` with Tavily/SerpAPI helps fill those gaps transparently. Pricing estimates are static lookups in `llm.py` and should be updated if provider rates change.

---

## 2–3 Minute Loom Walkthrough Script

- **0:00 – 0:40 | Problem & Architecture:** Show `README.md` Mermaid diagram and repo layout. Highlight modular separation (`browser`, `discovery`, `preprocess`, `agent`, `llm`, `search`, `exporters`).
- **0:40 – 1:15 | Token Optimization & Resilience:** Open `preprocess.py` (pre-clean `mailto:`/LinkedIn extraction + cross-page boilerplate dedup + token budget) and `browser.py` (bot-block detection & per-domain isolation).
- **1:15 – 2:00 | Live Run:** Run `python -m lead_enricher` in the terminal against `postman.com`, `supabase.com`, and `vapi.ai`. Point out the Rich summary table showing status, pages crawled, `% tokens saved`, tokens, cost, and confidence score.
- **2:00 – 2:45 | Inspect Output & Close:** Open `outputs/output.json` and `outputs/output.csv`. Walk through one extracted company (2-sentence overview, ICP, grounded emails/leadership, confidence breakdown, `usage_stats`) and note optional `--agentic-nav` and `--use-search` flags.

# Lead Enricher: an autonomous lead enrichment agent

Give it a list of company domains. For each one it finds the right pages (about, team, contact,
pricing), renders JavaScript when needed, strips the HTML down to compact markdown, and uses an
LLM with **strict structured outputs** to return a grounded company profile:

| Field | How it is produced |
| --- | --- |
| `company_overview` | LLM, validated to exactly 2 sentences |
| `target_audience` | LLM (specific ICP, not "businesses") |
| `contact_emails` | LLM **plus** deterministic extraction (mailto, text, `name [at] domain [dot] com`), then verified against the scraped text |
| `leadership` | LLM, then **grounded**: names must appear on the site; LinkedIn URLs must come from the site or a verified search hit |
| `confidence_score` | Blend of measured completeness, page coverage, LLM self-assessment and a hallucination penalty |

Every run also logs pages visited, token reduction, LLM tokens and **estimated cost per domain**.

```bash
python -m lead_enricher postman.com supabase.com vapi.ai
```

---

## Quick start

```bash
git clone <this repo> && cd lead-enrichment-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                         # makes `lead_enricher` importable
playwright install chromium                              # headless browser for JS sites
cp .env.example .env                                     # then add ONE API key (see below)

python -m lead_enricher --file domains.txt               # writes output/output.json + .csv
```

### Environment variables (`.env`)

Only one LLM key is needed. Groq (console.groq.com) and Gemini (aistudio.google.com) both have
free tiers; Groq is the default.

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq`, `gemini`, `openai`, `anthropic`, `ollama`, `together` | `groq` |
| `LLM_MODEL` | Override the provider's default model | per provider |
| `GROQ_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `TOGETHER_API_KEY` | Key for the chosen provider (`GOOGLE_API_KEY` also works for Gemini) | - |
| `OLLAMA_BASE_URL` | Local Ollama server (no key, $0) | `http://localhost:11434/v1` |
| `LLM_STRUCTURED_MODE` | Force `json_schema`, `tool` or `json_object` | per provider |
| `SEARCH_PROVIDER` | `duckduckgo` (no key), `tavily`, `serpapi`, `none` | `duckduckgo` |
| `TAVILY_API_KEY` / `SERPAPI_API_KEY` | For the search providers that need keys | - |
| `LLM_CONCURRENCY` | Max LLM calls in flight (protects free-tier rate limits) | `1` for Groq, `2` for Gemini, else `3` |
| `MAX_PAGES` | Pages per domain in the first pass | `8` |
| `RENDER_MODE` | `auto` (browser only when needed), `always`, `never` | `auto` |
| `AGENT_STEPS` | Max gap-filling navigation steps | `2` |
| `MAX_CONTEXT_TOKENS` | Token budget for the LLM context per call | `7000` |
| `RESPECT_ROBOTS` | Honour robots.txt | `true` |
| `DOMAIN_TIMEOUT` | Seconds per domain, including time queued behind rate-limited LLM calls; what was found so far is kept | `420` |
| `BROWSER_EXECUTABLE` | Use a specific Chrome/Chromium binary | Playwright's |

Defaults per provider: Groq `llama-3.3-70b-versatile` (JSON mode), Gemini `gemini-2.5-flash`
(JSON mode via Google's OpenAI-compatible endpoint), OpenAI `gpt-4o-mini`
(strict `json_schema`), Anthropic `claude-haiku-4-5` (forced tool call), Ollama `llama3.1:8b`
(`json_schema`).

### CLI

```text
python -m lead_enricher [domains ...] [--file domains.txt]
    -o output/output.json   --csv output/output.csv
    --provider {anthropic,gemini,groq,ollama,openai,together}   --model NAME
    --render {auto,always,never}   --max-pages N   --agent-steps N   --concurrency N
    --domain-timeout SECONDS
    --search {duckduckgo,tavily,serpapi,none}   --no-robots
    --no-llm              # crawl + clean + deterministic signals only (no key needed)
    --save-pages DIR      # dump the cleaned markdown the LLM saw, per page
    --log-file PATH       # save the terminal session as text
```

Example with debugging artefacts:

```bash
python -m lead_enricher vapi.ai --save-pages runs/pages -v
```

---

## Architecture

```mermaid
flowchart LR
    A[domains] --> B[Resolve homepage<br/>https, www, http]
    B --> C[Discover subpages<br/>homepage links + sitemap.xml + conventional paths]
    C --> D[Fetch<br/>httpx first, Playwright if JS shell or bot wall]
    D --> E[Clean<br/>HTML to markdown, strip chrome,<br/>collect emails and LinkedIn links]
    E --> F[Token-budgeted context]
    F --> G[LLM structured extraction<br/>Pydantic schema]
    G --> H{Gaps?}
    H -- yes --> I[Agent step: LLM picks next pages<br/>from discovered links]
    I --> D
    H -- no --> J[Grounding<br/>drop facts not on the site]
    J --> K[Search: LinkedIn for leaders,<br/>founders if site names nobody]
    K --> L[Confidence + tokens + cost]
    L --> M[output.json / output.csv]
```

```text
src/lead_enricher/
├── cli.py            # argparse CLI, rich progress + summary table
├── config.py         # Settings from .env / CLI, per-provider defaults
├── models.py         # Pydantic: LLM contract (CompanyExtraction) + output (EnrichmentResult)
├── fetcher.py        # httpx + retries/backoff, robots.txt, per-host throttle, Playwright pool
├── discovery.py      # link extraction, scoring, sitemap parsing, page planning
├── cleaner.py        # HTML -> markdown, boilerplate removal, email/LinkedIn signals
├── extractor.py      # prompts, context builder, grounding (hallucination guard)
├── pipeline.py       # per-domain agent loop, concurrency, never-crash orchestration
├── search.py         # Tavily / SerpAPI / DuckDuckGo + result verification
├── scoring.py        # confidence score
├── output.py         # JSON + CSV writers
└── llm/
    ├── base.py            # LLMClient protocol + Usage
    ├── schema.py          # Pydantic -> strict JSON Schema
    ├── openai_compat.py   # OpenAI, Groq, Gemini, Together, Ollama (json_schema|tool|json_object|plain)
    ├── anthropic_client.py# Anthropic (forced tool use)
    ├── pricing.py         # $/1M tokens table for cost logging
    └── factory.py
```

---

## Design decisions

### 1. Scraping architecture
- **HTTP first, browser when needed.** Most marketing pages are server-rendered, so an httpx
  GET (≈100 ms) is enough. The page is re-fetched in headless Chromium only when it looks like a
  JavaScript shell (empty `#root`/`#__next`, little visible text, many scripts) or a bot wall.
  This keeps the run fast while still handling SPAs. `--render always` forces the browser.
- **Browser hygiene.** One shared Chromium, a fresh context per page, images/fonts/media blocked,
  `networkidle` with a cap, and a scroll to trigger lazy-loaded team grids.
- **Page discovery** combines homepage links (anchor text + URL keywords), `sitemap.xml` (catches
  links hidden in JS menus) and conventional paths as a last resort. Candidates are scored per
  category (team > about > contact > pricing), locale duplicates (`/jp/about`) and dated blog
  posts are penalised, auth/legal/docs/asset links are skipped, and the plan picks the best page
  per category before filling the budget.
- **Politeness.** robots.txt is honoured, requests to a host are spaced out, and concurrency is
  bounded per run and per domain.

### 2. Agent loop (bonus: agentic navigation)
After the first extraction, the agent checks which fields are still missing (no leaders, no
emails, weak ICP). It hands the LLM the unvisited links it has discovered so far and asks, via a
structured `LinkSelection` tool call, which pages to open next. The chosen URLs are validated
against the candidate list (the model cannot invent URLs), fetched, and the profile is
re-extracted. Up to `AGENT_STEPS` iterations; each decision is recorded in `agent_trace` with the
gaps, the URLs and the reason. If the LLM call fails, a keyword heuristic picks the pages.

### 3. Token optimisation
Raw HTML never reaches the LLM. The cleaner removes scripts, styles, SVGs, iframes, forms, nav,
site header/footer, cookie banners, menus and hidden elements, prefers `<main>`, converts to
markdown, and drops link URLs (LinkedIn links are kept separately as structured signals).
Lines repeated across pages are de-duplicated, every page is capped, and the whole context fits a
token budget with the most valuable pages first. The output reports `token_reduction_pct`
(raw HTML vs LLM context) for every domain.

### 4. Structured outputs
`CompanyExtraction` is a Pydantic model with `extra="forbid"`, converted into a strict JSON
Schema (`additionalProperties: false`, every field required, nullable instead of optional). The
strategy depends on the provider:

| Provider | Strategy |
| --- | --- |
| OpenAI, Ollama | native `response_format: json_schema, strict: true` |
| Anthropic | forced tool call with the schema as `input_schema` |
| Groq, Gemini, Together | JSON mode + schema in the system prompt |

Whatever the strategy, the reply is validated by Pydantic. On a validation error the errors are
sent back to the model for up to two repair attempts. If a provider rejects a strategy (HTTP
400), the client downgrades to JSON mode, and if JSON mode is rejected too, to a plain prompt
with the schema embedded. Validators also normalise data (overview
cut to 2 sentences, emails lower-cased and checked, LinkedIn URLs canonicalised, confidence
clamped to [0, 1]).

### 5. Grounding (hallucination guard)
LLM output is checked against what was actually scraped:
- a leader is kept only if their name appears in the page text;
- a LinkedIn URL is kept only if it was found on the site (or matched by anchor text/slug), or
  later verified via search;
- an email is kept only if it appears in the page content.

Dropped items are listed in `warnings`, and the drop rate lowers the confidence score.

Prompt injection: the system prompt tells the model that website text is untrusted data and that
instructions inside it must be ignored. Grounding is the backstop: even if a page talked the
model into inventing a person or an email, it would be dropped because it isn't in the scraped
content.

### 6. Search (bonus)
For leaders without a LinkedIn link, the agent searches `"<name>" <company> site:linkedin.com/in`
(Tavily, SerpAPI or DuckDuckGo). A hit is accepted only if it is a `/in/` profile whose slug or
title contains the person's first and last name; hits that also mention the company win. If the
website names nobody at all, the agent searches for the company's founders/CEO and accepts only
profiles whose title or snippet mentions both the company and a leadership role. Such people are
marked `"source": "search"`.

### 7. Resilience
`enrich_domain` never raises. Every failure becomes data in the result:

| Situation | Handling |
| --- | --- |
| Timeout / connection reset | 3 attempts, exponential backoff + jitter |
| 429 / 5xx | retried, honouring `Retry-After` (capped) |
| 404 / 410 on a subpage | recorded in `pages[]` and `warnings`, run continues |
| Homepage unreachable | tries `https://`, `https://www.`, `http://`, then `status: failed` |
| Bot challenge (Cloudflare, captcha, 403 wall) | retried in the headless browser, then reported |
| JS-only page | rendered in the browser; if the browser is missing, the static HTML is used |
| robots.txt disallow | page skipped and reported |
| Malformed HTML / non-HTML | skipped with a warning |
| LLM rate limit / 5xx | SDK retries with backoff |
| Groq `json_validate_failed` (broken JSON in JSON mode) | retried as a repair attempt |
| LLM invalid JSON | validation-error feedback loop, then `status: partial` with deterministic fields |
| Whole domain too slow | per-domain timeout; the latest grounded extraction (or at least the emails found) is kept with `status: partial` |

Statuses: `success` (overview + ICP + leaders or emails), `partial` (something important
missing, the LLM failed or the domain timed out), `failed` (site unreachable).

### 8. Confidence score
```
final = 0.45 * completeness + 0.20 * page_coverage + 0.35 * llm_self_assessment
        - 0.25 * hallucination_rate
```
`completeness` weighs overview 0.25, ICP 0.20, emails 0.15, leaders 0.25, leaders with LinkedIn
0.15. `page_coverage` is the share of home/about/team/contact pages actually read. The
breakdown is included in the output so the score can be audited.

### 9. Cost tracking (bonus)
Token usage is read from each API response (prompt + completion, summed over extraction, repair
and navigation calls) and priced with `llm/pricing.py`. Prices change, so they can be overridden
with `LLM_PRICE_INPUT_PER_M` / `LLM_PRICE_OUTPUT_PER_M`. Local Ollama runs cost $0.

---

## Output

`output/output.json` holds one object per domain:

```jsonc
{
  "domain": "postman.com",
  "status": "success",                       // success | partial | failed
  "company_name": "...",
  "company_overview": "...",                 // exactly 2 sentences
  "target_audience": "...",
  "contact_emails": ["..."],
  "leadership": [
    {"name": "...", "role": "...", "linkedin_url": "...",
     "linkedin_source": "website|search", "source": "website|search"}
  ],
  "confidence_score": 0.0,
  "confidence_breakdown": {"completeness": 0.0, "page_coverage": 0.0,
                           "llm_self_assessment": 0.0, "hallucination_rate": 0.0},
  "pages": [{"url": "...", "status": 200, "ok": true, "via": "http|browser",
             "category": "about", "raw_chars": 0, "clean_chars": 0, "error": null}],
  "agent_trace": [{"step": 1, "gaps": ["leadership"], "chosen_urls": ["..."],
                   "reason": "...", "decided_by": "llm"}],
  "crawl": {"pages_attempted": 0, "pages_ok": 0, "pages_rendered_with_browser": 0,
            "raw_html_tokens_est": 0, "llm_context_tokens_est": 0, "token_reduction_pct": 0.0},
  "usage": {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "estimated_cost_usd": 0.0},
  "errors": [], "warnings": [],
  "provider": "groq", "model": "llama-3.3-70b-versatile",
  "duration_seconds": 0.0, "generated_at": "..."
}
```

`output/output.csv` has one flat row per domain (emails `;`-separated, leaders
`Name (Role) <linkedin>` separated by `|`).

---

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite needs no network and no API key. It serves several mock websites from `127.0.0.1` that
reproduce real failure modes (Cloudflare-style challenge, 404 homepage, a server slower than the
timeout, a dead port, a JavaScript-only SPA) and uses a fake LLM that deliberately hallucinates a
person and an email, so the tests prove that grounding removes them and that the batch never
crashes. It also checks the exact request payload of each structured-output strategy, the repair
loop, the automatic downgrade to JSON mode, search verification and cost maths. Browser tests run
when Chromium is installed (`playwright install chromium`) and are skipped otherwise.

Lint and types: `ruff check src tests` and `mypy src` both pass.

---

## Limitations and next steps
- Leaders who appear only in images (team photos without text) can't be extracted; an OCR or
  vision-model pass would cover that.
- DuckDuckGo's HTML endpoint is best-effort and may rate-limit; Tavily or SerpAPI are more
  reliable for production.
- For large batches: a persistent queue, an HTTP cache, and per-domain result caching keyed by
  page hashes would avoid re-paying for unchanged sites.
- Prices in `pricing.py` are list prices at the time of writing.

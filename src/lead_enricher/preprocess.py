"""DOM pre-processing, deterministic signal extraction, deduplication, and token budgeting."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import unquote

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import markdownify as html_to_markdown

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional fallback
    tiktoken = None

# Extract emails robustly while rejecting common asset/placeholder false positives
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,15}\b")
IGNORED_EMAIL_SUBSTRINGS = (
    "example.com",
    "example.org",
    "sentry.io",
    "sentry-next.wixpress.com",
    "wixpress.com",
    "w3.org",
    "schema.org",
    "yourdomain.com",
    "domain.com",
    "email.com",
    "test.com",
    "localhost",
    ".png",
    ".jpg",
    ".jpeg",
    ".svg",
    ".webp",
    ".gif",
    ".css",
    ".js",
)
IGNORED_EMAIL_LOCAL_PREFIXES = ("noreply", "no-reply", "donotreply", "do-not-reply", "mailer-daemon")

LINKEDIN_PROFILE_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9\-_%]+/?",
    re.IGNORECASE,
)
LINKEDIN_COMPANY_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/company/[A-Za-z0-9\-_%]+/?",
    re.IGNORECASE,
)

# Tags dropped completely during DOM cleanup
STRIP_TAGS = (
    "script",
    "style",
    "svg",
    "noscript",
    "iframe",
    "canvas",
    "video",
    "audio",
    "picture",
    "source",
    "object",
    "embed",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "template",
)

NOISE_CLASS_ID_REGEX = re.compile(
    r"\b(cookie|consent|gdpr|onetrust|cookiebot|intercom-lightweight|drift-frame|"
    r"hubspot-messages|crisp-client|sr-only|visually-hidden|skip-to-content|"
    r"modal-backdrop|newsletter-popup|toast-container)\b",
    re.IGNORECASE,
)

MULTI_BLANK_LINES = re.compile(r"\n{3,}")
TRAILING_SPACES = re.compile(r"[ \t]+\n")


@dataclass(slots=True)
class ExtractedLinkArtifact:
    """A LinkedIn URL paired with nearby anchor/parent text for accurate attribution."""

    url: str
    context: str
    source_url: str


@dataclass(slots=True)
class ExtractedEmailArtifact:
    """An email address extracted directly from mailto: links or visible text."""

    email: str
    source_url: str


@dataclass(slots=True)
class PreprocessedPage:
    """Cleaned Markdown content plus deterministic signals extracted before DOM stripping."""

    url: str
    page_type: str
    title: str = ""
    meta_description: str = ""
    raw_html_chars: int = 0
    clean_markdown: str = ""
    emails: list[ExtractedEmailArtifact] = field(default_factory=list)
    linkedin_profiles: list[ExtractedLinkArtifact] = field(default_factory=list)
    linkedin_company_urls: list[str] = field(default_factory=list)


def estimate_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Estimate token count using tiktoken when available, else ~4 chars/token heuristic."""
    if not text:
        return 0
    if tiktoken is not None:
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            try:
                enc = tiktoken.get_encoding("cl100k_base")
            except Exception:
                enc = None
        if enc is not None:
            return len(enc.encode(text, disallowed_special=()))
    return max(1, len(text) // 4)


def truncate_to_token_budget(text: str, max_tokens: int, model: str = "gpt-4o-mini") -> str:
    """Truncate text cleanly at a line/word boundary to fit within `max_tokens`."""
    if not text or max_tokens <= 0:
        return ""
    if estimate_tokens(text, model=model) <= max_tokens:
        return text

    # Fast approximate slice first, then tighten if needed
    approx_chars = max_tokens * 4
    clipped = text[:approx_chars]
    last_newline = clipped.rfind("\n")
    if last_newline > approx_chars * 0.6:
        clipped = clipped[:last_newline]

    while clipped and estimate_tokens(clipped, model=model) > max_tokens:
        new_len = int(len(clipped) * 0.85)
        cut = clipped.rfind("\n", 0, new_len)
        clipped = clipped[: cut if cut > new_len * 0.6 else new_len]

    return clipped.rstrip() + "\n\n[...truncated for token budget...]"


def _is_valid_public_email(email: str) -> bool:
    lower = email.strip().lower().strip(".,;:!?)(")
    if "@" not in lower or len(lower) > 120:
        return False
    local, _, domain = lower.partition("@")
    if not local or not domain or "." not in domain:
        return False
    if any(local.startswith(prefix) for prefix in IGNORED_EMAIL_LOCAL_PREFIXES):
        return False
    if any(bad in lower for bad in IGNORED_EMAIL_SUBSTRINGS):
        return False
    if re.match(r"^[0-9a-f]{24,}$", local):
        return False
    return True


def _clean_linkedin_url(url: str) -> str:
    return url.split("?", 1)[0].split("#", 1)[0].rstrip("/")


def _extract_meta(soup: BeautifulSoup) -> tuple[str, str]:
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    meta_desc = ""
    for attr_name, attr_val in (
        ("name", "description"),
        ("property", "og:description"),
        ("name", "twitter:description"),
    ):
        tag = soup.find("meta", attrs={attr_name: attr_val})
        if isinstance(tag, Tag) and tag.get("content"):
            meta_desc = str(tag["content"]).strip()
            if meta_desc:
                break
    return title, meta_desc


def _extract_deterministic_signals(
    soup: BeautifulSoup,
    source_url: str,
) -> tuple[list[ExtractedEmailArtifact], list[ExtractedLinkArtifact], list[str]]:
    """Extract emails and LinkedIn links BEFORE stripping nav/footer/boilerplate."""
    seen_emails: set[str] = set()
    emails: list[ExtractedEmailArtifact] = []
    seen_profiles: set[str] = set()
    profiles: list[ExtractedLinkArtifact] = []
    seen_companies: set[str] = set()
    company_urls: list[str] = []

    def add_email(raw_email: str) -> None:
        cleaned = unquote(raw_email).strip().lower().strip(".,;:!?)(")
        if _is_valid_public_email(cleaned) and cleaned not in seen_emails:
            seen_emails.add(cleaned)
            emails.append(ExtractedEmailArtifact(email=cleaned, source_url=source_url))

    for tag in soup.find_all("a", href=True):
        href = str(tag["href"]).strip()
        if href.lower().startswith("mailto:"):
            addr = href[7:].split("?", 1)[0]
            for part in re.split(r"[,;\s]+", addr):
                add_email(part)
            continue

        if match := LINKEDIN_PROFILE_REGEX.search(href):
            url = _clean_linkedin_url(match.group(0))
            if url.lower() not in seen_profiles:
                seen_profiles.add(url.lower())
                anchor = " ".join(tag.get_text(" ", strip=True).split())
                parent_text = (
                    " ".join(tag.parent.get_text(" ", strip=True).split())[:140]
                    if tag.parent is not None
                    else ""
                )
                generic_anchors = {"linkedin", "profile", "view profile", "connect", "follow", "social"}
                context = parent_text if (not anchor or anchor.lower() in generic_anchors) else anchor
                if not context:
                    context = anchor or parent_text
                profiles.append(
                    ExtractedLinkArtifact(url=url, context=context[:140], source_url=source_url)
                )
        elif match := LINKEDIN_COMPANY_REGEX.search(href):
            url = _clean_linkedin_url(match.group(0))
            if url.lower() not in seen_companies:
                seen_companies.add(url.lower())
                company_urls.append(url)

    # Fallback regex pass on visible text (script/style excluded)
    text_blob = soup.get_text(" ", strip=True)
    for match in EMAIL_REGEX.findall(text_blob):
        add_email(match)

    return emails, profiles, company_urls


def _strip_noise_elements(soup: BeautifulSoup) -> None:
    """Remove non-content tags, comments, hidden nodes, and cookie/chat overlays."""
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()

    # Drop hidden elements and cookie/widget overlays (collect first to avoid mutating mid-iteration)
    to_remove: list[Tag] = []
    for tag in soup.find_all(True):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        style = str(tag.get("style", "")).lower().replace(" ", "")
        if "display:none" in style or "visibility:hidden" in style:
            to_remove.append(tag)
            continue
        if str(tag.get("aria-hidden", "")).lower() == "true":
            to_remove.append(tag)
            continue
        class_str = " ".join(tag.get("class", [])) if isinstance(tag.get("class"), list) else str(tag.get("class", ""))
        id_str = str(tag.get("id", ""))
        marker = f"{class_str} {id_str}"
        # Never strip <html> or <body> even if a framework adds an unusual class name
        if tag.name not in {"html", "body", "main"} and marker.strip() and NOISE_CLASS_ID_REGEX.search(marker):
            to_remove.append(tag)

    for tag in to_remove:
        if tag.parent is not None:
            tag.decompose()


def _clean_markdown(raw_md: str) -> str:
    """Normalize whitespace and drop empty boilerplate lines from Markdown."""
    text = raw_md.replace("\r\n", "\n").replace("\r", "\n")
    text = TRAILING_SPACES.sub("\n", text)
    text = MULTI_BLANK_LINES.sub("\n\n", text)

    lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        # Drop pure punctuation/separator debris or image placeholders
        if stripped in {"*", "-", "•", "|", ">", "[]", "()"}:
            continue
        if stripped.startswith("![]("):
            continue
        lines.append(line.rstrip())

    return "\n".join(lines).strip()


def preprocess_html(
    html: str,
    url: str,
    page_type: str = "other",
    *,
    max_page_tokens: int = 2200,
    model: str = "gpt-4o-mini",
) -> PreprocessedPage:
    """Extract deterministic signals from raw HTML, strip boilerplate, and output compact Markdown."""
    raw_len = len(html)
    soup = BeautifulSoup(html, "lxml")

    title, meta_description = _extract_meta(soup)
    # Remove script/style before text email scanning so JS strings don't pollute emails
    emails_soup = BeautifulSoup(html, "lxml")
    for tag in emails_soup.find_all(("script", "style", "svg", "noscript")):
        tag.decompose()
    emails, profiles, company_urls = _extract_deterministic_signals(emails_soup, url)

    # Prefer <main> or <article> when rich enough; otherwise clean full <body>
    _strip_noise_elements(soup)
    content_root: Tag | BeautifulSoup = soup.body if soup.body else soup
    main_tag = soup.find("main")
    if isinstance(main_tag, Tag):
        main_text_len = len(main_tag.get_text(" ", strip=True))
        body_text_len = len(content_root.get_text(" ", strip=True))
        # Only narrow to <main> if it holds most of the substantive copy
        if main_text_len >= 250 and main_text_len >= body_text_len * 0.35:
            content_root = main_tag
    else:
        # Remove obvious nav bars only if we didn't isolate <main>
        for tag in content_root.find_all("nav"):
            tag.decompose()

    markdown = html_to_markdown(
        str(content_root),
        heading_style="ATX",
        strip=["img"],
        bullets="-",
    )
    cleaned = _clean_markdown(markdown)
    cleaned = truncate_to_token_budget(cleaned, max_tokens=max_page_tokens, model=model)

    return PreprocessedPage(
        url=url,
        page_type=page_type,
        title=title,
        meta_description=meta_description,
        raw_html_chars=raw_len,
        clean_markdown=cleaned,
        emails=emails,
        linkedin_profiles=profiles,
        linkedin_company_urls=company_urls,
    )


def deduplicate_across_pages(pages: list[PreprocessedPage]) -> None:
    """Remove boilerplate lines (e.g., repeated header/footer text) appearing across 2+ pages."""
    if len(pages) < 2:
        return

    line_doc_counts: Counter[str] = Counter()
    for page in pages:
        unique_lines = {
            line.strip()
            for line in page.clean_markdown.split("\n")
            if 10 <= len(line.strip()) <= 200
        }
        line_doc_counts.update(unique_lines)

    boilerplate = {line for line, count in line_doc_counts.items() if count >= 2}
    if not boilerplate:
        return

    seen_once: set[str] = set()
    for page in pages:
        kept: list[str] = []
        for line in page.clean_markdown.split("\n"):
            key = line.strip()
            if key in boilerplate:
                # Keep the first occurrence once on the earliest page; drop duplicates thereafter
                if key in seen_once:
                    continue
                seen_once.add(key)
            kept.append(line)
        page.clean_markdown = _clean_markdown("\n".join(kept))


def assemble_domain_context(
    pages: list[PreprocessedPage],
    *,
    max_domain_tokens: int = 7500,
    model: str = "gpt-4o-mini",
) -> str:
    """Combine cleaned pages and deterministic artifacts into one token-budgeted LLM context."""
    deduplicate_across_pages(pages)

    # Deduplicate deterministic signals across all pages
    emails_seen: dict[str, str] = {}
    linkedin_profiles: list[ExtractedLinkArtifact] = []
    seen_profiles: set[str] = set()
    company_linkedin: list[str] = []

    for page in pages:
        for e in page.emails:
            emails_seen.setdefault(e.email, e.source_url)
        for p in page.linkedin_profiles:
            if p.url.lower() not in seen_profiles:
                seen_profiles.add(p.url.lower())
                linkedin_profiles.append(p)
        for cu in page.linkedin_company_urls:
            if cu not in company_linkedin:
                company_linkedin.append(cu)

    # Header section with verified deterministic artifacts (compact & high signal)
    sections: list[str] = ["## DETERMINISTIC SIGNALS (Extracted directly from HTML links/meta)"]
    if emails_seen:
        sections.append("### Emails found:")
        for email, src in sorted(emails_seen.items()):
            sections.append(f"- {email} (source: {src})")
    else:
        sections.append("### Emails found: None")

    if linkedin_profiles:
        sections.append("### LinkedIn person profile links found:")
        for item in linkedin_profiles[:25]:
            ctx = f" | context: {item.context}" if item.context else ""
            sections.append(f"- {item.url}{ctx} (source: {item.source_url})")
    else:
        sections.append("### LinkedIn person profile links found: None")

    if company_linkedin:
        sections.append(f"### LinkedIn company URL: {company_linkedin[0]}")

    header_block = "\n".join(sections)
    remaining_tokens = max(400, max_domain_tokens - estimate_tokens(header_block, model=model))

    # Order pages so homepage and team/about/contact receive budget first
    priority_order = {"homepage": 0, "team": 1, "about": 2, "contact": 3, "pricing": 4, "support": 5}
    ordered_pages = sorted(pages, key=lambda p: priority_order.get(p.page_type, 10))

    page_blocks: list[str] = [header_block]
    for page in ordered_pages:
        if remaining_tokens <= 120:
            break
        block_lines = [
            f"\n## PAGE [{page.page_type.upper()}] {page.url}",
        ]
        if page.title:
            block_lines.append(f"Title: {page.title}")
        if page.meta_description:
            block_lines.append(f"Meta Description: {page.meta_description}")
        if page.clean_markdown:
            block_lines.append(page.clean_markdown)

        block = "\n".join(block_lines)
        block_tokens = estimate_tokens(block, model=model)
        if block_tokens > remaining_tokens:
            block = truncate_to_token_budget(block, max_tokens=remaining_tokens, model=model)
            block_tokens = estimate_tokens(block, model=model)

        page_blocks.append(block)
        remaining_tokens -= block_tokens

    return "\n".join(page_blocks).strip()

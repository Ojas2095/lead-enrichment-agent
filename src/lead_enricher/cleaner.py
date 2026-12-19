"""HTML -> compact markdown, plus deterministic signal extraction (emails, LinkedIn links).

Token optimisation happens here. Raw HTML is never sent to the LLM:

* scripts, styles, SVGs, iframes, forms, media and hidden elements are removed;
* site chrome (``<nav>``, site ``<header>``/``<footer>``, cookie banners, menus, modals) is removed;
* ``<main>``/``<article>`` is preferred when it holds the real content;
* links are reduced to their text (URLs cost tokens and add nothing for the LLM), except
  LinkedIn links which are collected separately as structured signals;
* whitespace and duplicate lines are collapsed.

Emails and LinkedIn URLs are collected from the *full* DOM before boilerplate removal, because
they usually live in footers - exactly the part we strip for the LLM.
"""

from __future__ import annotations

import html as html_lib
import math
import re
from dataclasses import dataclass, field
from urllib.parse import unquote, urljoin

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import markdownify

from .models import normalize_linkedin

_DROP_TAGS = [
    "script", "style", "noscript", "svg", "iframe", "canvas", "video", "audio", "picture",
    "img", "source", "form", "button", "input", "select", "textarea", "template", "link",
    "meta", "head", "object", "embed", "dialog",
]
_BOILERPLATE_ATTR = re.compile(
    r"(^|[\s_-])(cookie|consent|gdpr|cookie-banner|navbar|nav-|menu|megamenu|breadcrumb|modal|popup|"
    r"newsletter|subscribe|sidebar|skip-link|announcement|toast|drawer|overlay)([\s_-]|$)",
    re.IGNORECASE,
)
EMAIL_TEXT_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}")
_OBFUSCATED_RE = re.compile(
    r"\b([A-Za-z0-9._%+\-]+)\s*(?:\[at\]|\(at\)|\{at\}|\s+at\s+)\s*([A-Za-z0-9\-]+)\s*"
    r"(?:\[dot\]|\(dot\)|\{dot\}|\s+dot\s+)\s*([A-Za-z]{2,24})\b",
    re.IGNORECASE,
)
_JUNK_EMAIL = re.compile(
    r"(\.(png|jpe?g|gif|svg|webp|css|js)$)|(@(sentry|wixpress|sentry-next)\.)|"
    r"(@example\.(com|org))|(^(u003e|x22|your|you|name|email|user)@)|(@2x\.)|(@\dx\.)",
    re.IGNORECASE,
)
GENERIC_LOCALPARTS = {
    "info", "contact", "hello", "hi", "sales", "support", "help", "press", "media", "team",
    "partners", "partnerships", "careers", "jobs", "security", "privacy", "legal", "billing",
    "marketing", "enterprise", "community", "investors", "abuse", "admin", "office", "hr",
}


@dataclass
class LinkedInLink:
    url: str
    anchor: str
    context: str
    kind: str  # "person" | "company"


@dataclass
class PageSignals:
    emails: set[str] = field(default_factory=set)
    linkedin: dict[str, LinkedInLink] = field(default_factory=dict)

    def merge(self, other: PageSignals) -> None:
        self.emails |= other.emails
        for url, link in other.linkedin.items():
            self.linkedin.setdefault(url, link)


def estimate_tokens(text: str) -> int:
    """~4 chars/token for English. Good enough for budgeting and reporting."""
    return math.ceil(len(text) / 4)


def is_junk_email(email: str) -> bool:
    return bool(_JUNK_EMAIL.search(email)) or len(email) > 80


def is_generic_email(email: str) -> bool:
    return email.split("@", 1)[0].lower() in GENERIC_LOCALPARTS


def _person_context(tag: Tag) -> str:
    """Text of the nearest 'card' around a link - usually the person's name and title."""
    node: Tag | None = tag
    for _ in range(4):
        if node is None or node.parent is None:
            break
        node = node.parent  # type: ignore[assignment]
        text = " ".join(node.get_text(" ", strip=True).split()) if node else ""
        if 6 <= len(text) <= 220:
            return text
    return ""


def extract_signals(html: str, page_url: str) -> PageSignals:
    signals = PageSignals()
    soup = BeautifulSoup(html, "lxml")

    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if href.lower().startswith("mailto:"):
            addr = unquote(href[7:].split("?")[0]).strip().lower()
            if EMAIL_TEXT_RE.fullmatch(addr) and not is_junk_email(addr):
                signals.emails.add(addr)
            continue
        if "linkedin.com" in href.lower():
            url = normalize_linkedin(urljoin(page_url, href))
            if not url:
                continue
            kind = "company" if "/company/" in url else "person"
            anchor = " ".join(a.get_text(" ", strip=True).split()) or str(a.get("aria-label") or "")
            signals.linkedin.setdefault(
                url, LinkedInLink(url, anchor[:80], _person_context(a), kind)
            )

    # Visible text (and attributes like data-email) for plain or lightly obfuscated emails.
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    text = html_lib.unescape(soup.get_text(" ", strip=True))
    for m in EMAIL_TEXT_RE.findall(text):
        email = m.strip(".").lower()
        if not is_junk_email(email):
            signals.emails.add(email)
    for user, domain, tld in _OBFUSCATED_RE.findall(text):
        email = f"{user}@{domain}.{tld}".lower()
        if not is_junk_email(email):
            signals.emails.add(email)
    return signals


def _strip_boilerplate(soup: BeautifulSoup) -> None:
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    for tag in soup.find_all(["nav", "aside"]):
        tag.decompose()
    role_re = re.compile("navigation|banner|contentinfo|dialog")
    for tag in soup.find_all(attrs={"role": role_re}):  # type: ignore[call-overload]
        tag.decompose()
    for tag in soup.find_all(["header", "footer"]):
        # Keep headers/footers that belong to an article/section (e.g. a team card).
        if not tag.find_parent(["main", "article", "section"]):
            tag.decompose()
    for tag in soup.find_all(attrs={"aria-hidden": "true"}):  # type: ignore[call-overload]
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        if getattr(tag, "decomposed", False):
            continue
        attrs = getattr(tag, "attrs", None)
        if not attrs:
            continue
        ident = " ".join([str(tag.get("id") or "")] + [str(c) for c in tag.get("class") or []])
        if ident and _BOILERPLATE_ATTR.search(ident) and tag.name not in ("main", "body", "html"):
            tag.decompose()


def _pick_root(soup: BeautifulSoup) -> Tag:
    for selector in ("main", "article", "[role=main]", "#content", "#main"):
        node = soup.select_one(selector)
        if node is not None and len(node.get_text(" ", strip=True)) > 250:
            return node
    return soup.body or soup  # type: ignore[return-value]


_MD_NOISE = re.compile(r"^[\s\-\*_#>|•·]*$")


def html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    meta_desc = ""
    md_tag = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    if md_tag and md_tag.get("content"):  # type: ignore[union-attr]
        meta_desc = str(md_tag["content"]).strip()  # type: ignore[index]

    _strip_boilerplate(soup)
    root = _pick_root(soup)
    md = markdownify(str(root), heading_style="ATX", strip=["a"], bullets="-")

    lines: list[str] = []
    for raw in md.splitlines():
        line = " ".join(raw.split())
        if not line or _MD_NOISE.match(line):
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if lines and line == lines[-1]:
            continue
        lines.append(line)
    body = "\n".join(lines).strip()

    header = []
    if title:
        header.append(f"Title: {title}")
    if meta_desc:
        header.append(f"Description: {meta_desc}")
    return ("\n".join(header) + "\n\n" + body).strip() if header else body


def dedupe_across_pages(pages: list[str], min_len: int = 25) -> list[str]:
    """Remove lines already seen on an earlier page (repeated CTAs, footers that survived)."""
    seen: set[str] = set()
    out: list[str] = []
    for text in pages:
        kept: list[str] = []
        for line in text.splitlines():
            key = line.strip().lower()
            if len(key) >= min_len and key in seen:
                continue
            if len(key) >= min_len:
                seen.add(key)
            kept.append(line)
        out.append(re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip())
    return out


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    nl = cut.rfind("\n")
    if nl > max_chars * 0.7:
        cut = cut[:nl]
    return cut + "\n[...truncated]"

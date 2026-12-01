"""Text cleaning for technical documents.

Differences from the lesson's reference ``clean_text`` (deliberate, because this is a
*technical* corpus): code blocks, URLs, punctuation and indentation are preserved --
stripping them would destroy IAM policies, JSON and CLI commands, which are exactly what
users ask about. PII/secret scrubbing is added (Lesson 1 ethics: data privacy).
"""
from __future__ import annotations

import re
import unicodedata

from bs4 import BeautifulSoup, NavigableString

BOILERPLATE = [
    r"Copyright\s*(?:©|\(c\))\s*\d{4}[^\n.]*\.?",
    r"All rights reserved\.?",
    r"Terms of Service",
    r"Privacy Policy",
    r"Was this page helpful\?",
    r"Skip to (?:main )?content",
    r"Javascript is disabled or is unavailable in your browser\.?",
]
_BOILER_RE = [re.compile(p, re.IGNORECASE) for p in BOILERPLATE]

PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<EMAIL>"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<AWS_ACCESS_KEY_ID>"),
    (re.compile(r"(?<!\d)\d{12}(?!\d)"), "<ACCOUNT_ID>"),
]
_HTML_RE = re.compile(r"</?(?:html|body|div|p|h[1-6]|ul|ol|li|pre|code|table|span|a|br)\b", re.I)
_DROP_TAGS = ["head", "script", "style", "nav", "footer", "header", "aside", "form", "noscript"]


def looks_like_html(text: str) -> bool:
    return bool(_HTML_RE.search(text))


def html_to_text(html: str) -> str:
    """Convert HTML to text keeping headings, list items and fenced code blocks."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    for pre in soup.find_all("pre"):
        pre.replace_with(NavigableString("\n\n```\n" + pre.get_text().strip("\n") + "\n```\n\n"))
    for code in soup.find_all("code"):
        code.replace_with(NavigableString("`" + code.get_text() + "`"))
    for h in soup.find_all(re.compile(r"^h[1-6]$")):
        h.insert_before(NavigableString("\n\n"))
        h.insert_after(NavigableString("\n\n"))
    for li in soup.find_all("li"):
        li.insert_before(NavigableString("\n- "))
    for block in soup.find_all(["p", "div", "tr", "br", "ul", "ol", "table"]):
        block.insert_after(NavigableString("\n\n" if block.name in ("p", "ul", "ol", "table") else "\n"))
    return soup.get_text()


def scrub_pii(text: str) -> str:
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _normalise_whitespace(text: str) -> str:
    out, in_code = [], False
    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(line.strip())
            continue
        out.append(line.rstrip() if in_code else re.sub(r"[ \t]+", " ", line).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def clean_text(text: str) -> str:
    """Full cleaning pipeline: HTML -> text, unicode normalisation, boilerplate, PII, whitespace."""
    if looks_like_html(text):
        text = html_to_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)  # control chars
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in _BOILER_RE:
        text = pattern.sub("", text)
    text = scrub_pii(text)
    return _normalise_whitespace(text)

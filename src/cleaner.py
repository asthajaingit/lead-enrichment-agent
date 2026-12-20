import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup
from markdownify import markdownify as to_markdown

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
LINKEDIN_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(?:in|company)/[A-Za-z0-9\-_%]+/?",
    re.IGNORECASE,
)

# File-like strings that the email regex can match by mistake (e.g. logo@2x.png)
FAKE_EMAIL_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js")

# Tags that carry no useful text for the LLM
NOISE_TAGS = [
    "script", "style", "noscript", "svg", "iframe", "canvas",
    "nav", "footer", "form", "template", "video", "audio",
]

# Hard cap on the markdown length to keep LLM token usage under control
MAX_MARKDOWN_CHARS = 12000


@dataclass
class CleanedPage:
    """Cleaned content of one page plus data extracted from the raw HTML."""

    markdown: str = ""
    emails: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    raw_chars: int = 0
    clean_chars: int = 0


def extract_emails(html: str) -> list[str]:
    """Find email addresses in raw HTML (text and mailto: links)."""
    found: list[str] = []
    for match in EMAIL_REGEX.findall(html):
        email = match.lower().strip(".")
        if email.endswith(FAKE_EMAIL_SUFFIXES):
            continue
        if email not in found:
            found.append(email)
    return found


def extract_linkedin_urls(html: str) -> list[str]:
    """Find LinkedIn profile and company URLs in raw HTML."""
    found: list[str] = []
    for match in LINKEDIN_REGEX.findall(html):
        url = match.rstrip("/")
        if url.lower() not in (u.lower() for u in found):
            found.append(url)
    return found


def clean_html(html: str, max_chars: int = MAX_MARKDOWN_CHARS) -> CleanedPage:
    """
    Convert raw HTML into compact markdown for the LLM.

    Emails and LinkedIn URLs are extracted from the raw HTML first, because
    footers and mailto links are removed during cleaning.
    """
    emails = extract_emails(html)
    linkedin_urls = extract_linkedin_urls(html)

    soup = BeautifulSoup(html, "html.parser")

    # Remove noise tags and anything marked as navigation for accessibility
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    for tag in soup.select('[role="navigation"], [aria-hidden="true"]'):
        tag.decompose()

    markdown = to_markdown(str(soup), heading_style="ATX")

    # Collapse excessive whitespace and blank lines
    markdown = re.sub(r"[ \t]+", " ", markdown)
    markdown = re.sub(r"\n\s*\n+", "\n\n", markdown).strip()

    clean_text = markdown[:max_chars]

    return CleanedPage(
        markdown=clean_text,
        emails=emails,
        linkedin_urls=linkedin_urls,
        raw_chars=len(html),
        clean_chars=len(clean_text),
    )
from typing import Optional
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

# Keyword -> priority (lower number = more important)
PAGE_KEYWORDS: dict[str, int] = {
    "about": 1,
    "team": 1,
    "leadership": 1,
    "founders": 1,
    "contact": 2,
    "company": 2,
    "people": 3,
    "pricing": 4,
}

# Pages we try directly if the homepage links do not reveal them
FALLBACK_KEYWORDS = ("about", "team", "contact")

# Path segments that indicate content we do not want (blog posts, docs, ...)
EXCLUDED_SEGMENTS = {
    "blog", "docs", "changelog", "news", "press", "careers", "jobs",
    "legal", "privacy", "terms", "login", "signin", "sign-in", "dashboard",
}

SKIP_EXTENSIONS = (
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
    ".zip", ".mp4", ".css", ".js", ".xml",
)


def _normalize_host(host: str) -> str:
    """Lowercase the host and drop a leading 'www.' for comparison."""
    host = host.lower()
    return host[4:] if host.startswith("www.") else host


def _match_keyword(path: str) -> Optional[str]:
    """Return the first keyword found in the URL path segments, if any."""
    segments = [s for s in path.lower().split("/") if s]
    if any(seg in EXCLUDED_SEGMENTS for seg in segments):
        return None
    for segment in segments:
        tokens = segment.split("-")  # e.g. 'about-us' -> ['about', 'us']
        for keyword in PAGE_KEYWORDS:
            if keyword in tokens:
                return keyword
    return None


def discover_subpages(html: str, base_url: str, max_pages: int = 5) -> list[str]:
    """
    Find the most useful same-domain subpages from the homepage HTML.

    Picks at most one URL per keyword (shortest path wins) so the result is
    diverse, then adds direct fallback URLs for important pages that were not
    linked from the homepage.
    """
    parsed_base = urlparse(base_url)
    origin = f"{parsed_base.scheme}://{parsed_base.netloc}"
    base_host = _normalize_host(parsed_base.netloc)

    best_per_keyword: dict[str, str] = {}
    soup = BeautifulSoup(html, "html.parser")

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue

        absolute, _ = urldefrag(urljoin(base_url, href))
        parsed = urlparse(absolute)

        if parsed.scheme not in ("http", "https"):
            continue
        if _normalize_host(parsed.netloc) != base_host:
            continue  # external link
        if parsed.path.lower().endswith(SKIP_EXTENSIONS):
            continue
        if parsed.path in ("", "/"):
            continue

        keyword = _match_keyword(parsed.path)
        if keyword is None:
            continue

        clean_url = parsed._replace(query="").geturl().rstrip("/")
        current = best_per_keyword.get(keyword)
        if current is None or len(clean_url) < len(current):
            best_per_keyword[keyword] = clean_url

    # Direct guesses for key pages missing from the homepage links
    for keyword in FALLBACK_KEYWORDS:
        if keyword not in best_per_keyword:
            best_per_keyword[keyword] = f"{origin}/{keyword}"

    ranked = sorted(best_per_keyword.items(), key=lambda item: PAGE_KEYWORDS[item[0]])

    urls: list[str] = []
    for _, url in ranked:
        if url not in urls:
            urls.append(url)
    return urls[:max_pages]
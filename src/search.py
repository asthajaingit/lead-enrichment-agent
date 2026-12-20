import asyncio
import os
import re
from typing import Optional

from dotenv import load_dotenv
from tavily import AsyncTavilyClient

from src.schemas import CompanyIntel

# Matches personal LinkedIn profile URLs (including country subdomains like in.linkedin.com)
LINKEDIN_PROFILE_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[^/?#\s]+", re.IGNORECASE
)

# Limits to keep API credits and latency under control
MAX_PEOPLE_TO_SEARCH = 5
MAX_CONCURRENT_SEARCHES = 3


def build_search_client() -> Optional[AsyncTavilyClient]:
    """Create a Tavily client, or return None if TAVILY_API_KEY is not set."""
    load_dotenv()
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return None
    return AsyncTavilyClient(api_key=api_key)


def _name_matches(name: str, title: str, url: str) -> bool:
    """
    Check that the first and last name both appear in the result title or URL.

    This avoids attaching the LinkedIn profile of a different person.
    """
    tokens = re.findall(r"[a-z]+", name.lower())
    if len(tokens) < 2:
        return False
    haystack = f"{title} {url}".lower()
    return tokens[0] in haystack and tokens[-1] in haystack


async def find_linkedin_url(
    client: AsyncTavilyClient, name: str, company_label: str
) -> Optional[str]:
    """Search for one person's LinkedIn profile. Returns None if not found or on any error."""
    query = f"{name} {company_label} LinkedIn"
    try:
        response = await client.search(
            query=query,
            max_results=5,
            search_depth="basic",
            include_domains=["linkedin.com"],
        )
    except Exception:
        return None

    for item in response.get("results", []):
        url = item.get("url", "")
        match = LINKEDIN_PROFILE_REGEX.match(url)
        if match and _name_matches(name, item.get("title", ""), url):
            return match.group(0)
    return None


async def enrich_leadership(
    client: Optional[AsyncTavilyClient], intel: CompanyIntel, domain: str
) -> tuple[CompanyIntel, int]:
    """
    Fill missing LinkedIn URLs for leadership members using web search.

    Returns the updated CompanyIntel and the number of searches performed.
    Never raises; people whose profile is not found keep linkedin_url=None.
    """
    if client is None:
        return intel, 0

    company_label = domain.split(".")[0]
    targets = [
        index
        for index, person in enumerate(intel.leadership)
        if not person.linkedin_url
    ][:MAX_PEOPLE_TO_SEARCH]

    if not targets:
        return intel, 0

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_SEARCHES)

    async def lookup(index: int) -> tuple[int, Optional[str]]:
        async with semaphore:
            url = await find_linkedin_url(
                client, intel.leadership[index].name, company_label
            )
            return index, url

    results = await asyncio.gather(*(lookup(i) for i in targets))

    people = list(intel.leadership)
    for index, url in results:
        if url:
            people[index] = people[index].model_copy(update={"linkedin_url": url})

    return intel.model_copy(update={"leadership": people}), len(targets)

MAX_SEARCH_CONTEXT_CHARS = 8000


async def search_leadership_context(
    client: Optional[AsyncTavilyClient], domain: str
) -> str:
    """
    Search the web for a company's founders and executives.

    Returns the combined result snippets as plain text (with source URLs),
    or an empty string if the search is unavailable or fails.
    """
    if client is None:
        return ""

    company_label = domain.split(".")[0]
    query = f"{company_label} ({domain}) company founders CEO CTO leadership team"
    try:
        response = await client.search(
            query=query, max_results=5, search_depth="basic"
        )
    except Exception:
        return ""

    chunks: list[str] = []
    for item in response.get("results", []):
        content = item.get("content", "").strip()
        if content:
            chunks.append(f"Source: {item.get('url', '')}\n{content}")
    return "\n\n".join(chunks)[:MAX_SEARCH_CONTEXT_CHARS]
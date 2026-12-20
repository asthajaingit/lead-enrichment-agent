import asyncio
from typing import Optional
from urllib.parse import urlparse

from playwright.async_api import Browser
from rich.console import Console

from src.browser import fetch_page
from src.cleaner import CleanedPage, clean_html
from src.cost import CostTracker
from src.discovery import discover_subpages
from src.extractor import extract_company_intel, extract_leadership
from src.schemas import CompanyIntel, DomainResult, TeamMember
from src.search import enrich_leadership, search_leadership_context

console = Console()

# Maximum number of subpages fetched at the same time for one domain
MAX_CONCURRENT_PAGES = 3

# Characters used to detect pages with identical content (e.g. redirects)
FINGERPRINT_CHARS = 500


def normalize_domain(raw: str) -> str:
    """Turn 'https://www.Postman.com/path' or 'postman.com' into 'postman.com'."""
    value = raw.strip().lower()
    if "://" not in value:
        value = "https://" + value
    host = urlparse(value).netloc
    return host[4:] if host.startswith("www.") else host

    # Below this many leaders, the agent searches the web for more
MIN_LEADERS_BEFORE_WEB_SEARCH = 3


def merge_leadership(
    existing: list[TeamMember], found: list[TeamMember]
) -> list[TeamMember]:
    """Merge two lists of people by name; fill in missing roles, never duplicate."""
    merged = list(existing)
    index_by_name = {p.name.lower(): i for i, p in enumerate(merged)}

    for person in found:
        key = person.name.lower()
        if key in index_by_name:
            i = index_by_name[key]
            if not merged[i].role and person.role:
                merged[i] = merged[i].model_copy(update={"role": person.role})
        else:
            merged.append(person)
            index_by_name[key] = len(merged) - 1
    return merged

def calibrate_confidence(intel: CompanyIntel, pages_scraped: int) -> float:
    """
    Blend the LLM's own confidence with a rule-based completeness score.

    LLMs tend to be over-confident, so the final score is the average of the
    model's estimate and a score computed from which fields are actually filled.
    """
    score = 0.0
    if intel.company_overview.strip():
        score += 0.25
    if intel.target_audience.strip():
        score += 0.20
    if intel.contact_emails:
        score += 0.15
    if intel.leadership:
        # Full coverage needs at least 3 people; fewer people means less coverage
        coverage = min(len(intel.leadership), 3) / 3
        score += 0.15 * coverage
        # Average completeness of each person (role + LinkedIn URL)
        detail = sum(
            (bool(p.role) + bool(p.linkedin_url)) / 2 for p in intel.leadership
        ) / len(intel.leadership)
        score += 0.15 * detail * coverage
    score += 0.10 * min(pages_scraped, 3) / 3

    blended = (intel.confidence_score + score) / 2
    return round(min(max(blended, 0.0), 1.0), 2)


async def _fetch_and_clean(
    browser: Browser, url: str, semaphore: asyncio.Semaphore
) -> tuple[str, Optional[CleanedPage], Optional[str]]:
    """Fetch one page and clean it. Returns (url, cleaned_page_or_None, error_or_None)."""
    async with semaphore:
        result = await fetch_page(browser, url)
    if not result.ok:
        return url, None, result.error
    return url, clean_html(result.html), None


async def _process(
    browser: Browser, llm_client, search_client, domain: str
) -> DomainResult:
    """Run the full pipeline for one normalized domain."""
    base_url = f"https://{domain}"

    # Step 1: homepage
    console.print(f"[bold cyan]{domain}[/] fetching homepage...")
    home = await fetch_page(browser, base_url)
    if not home.ok:
        return DomainResult(
            domain=domain,
            status="failed",
            error=f"Homepage fetch failed: {home.error}",
        )

    home_clean = clean_html(home.html)
    pages: list[tuple[str, str]] = [(base_url, home_clean.markdown)]
    scraped: list[str] = [base_url]
    emails: list[str] = list(home_clean.emails)
    linkedin_urls: list[str] = list(home_clean.linkedin_urls)
    seen_fingerprints = {home_clean.markdown[:FINGERPRINT_CHARS]}

    # Step 2: discover and fetch subpages (parallel, limited)
    sub_urls = discover_subpages(home.html, base_url)
    console.print(f"[bold cyan]{domain}[/] discovered {len(sub_urls)} subpages")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_PAGES)
    fetched = await asyncio.gather(
        *(_fetch_and_clean(browser, url, semaphore) for url in sub_urls)
    )

    for url, cleaned, error in fetched:
        if cleaned is None:
            console.print(f"  [yellow]skipped[/] {url} ({error})")
            continue
        fingerprint = cleaned.markdown[:FINGERPRINT_CHARS]
        if not cleaned.markdown or fingerprint in seen_fingerprints:
            console.print(f"  [yellow]skipped[/] {url} (duplicate or empty content)")
            continue
        seen_fingerprints.add(fingerprint)
        pages.append((url, cleaned.markdown))
        scraped.append(url)
        emails += [e for e in cleaned.emails if e not in emails]
        linkedin_urls += [u for u in cleaned.linkedin_urls if u not in linkedin_urls]
        console.print(f"  [green]ok[/] {url}")

    # Step 3: LLM extraction
    console.print(f"[bold cyan]{domain}[/] extracting with LLM...")
    tracker = CostTracker()
    extraction = await extract_company_intel(
        llm_client, domain, pages, emails, linkedin_urls
    )
    tracker.add(extraction.input_tokens, extraction.output_tokens)

    if extraction.data is None:
        return DomainResult(
            domain=domain,
            status="failed",
            pages_scraped=scraped,
            error=extraction.error,
            cost=tracker.to_cost_info(),
        )

    # Step 4: fill missing LinkedIn URLs via web search (bonus)
    
    intel = extraction.data
    # Step 4a: if the website revealed few leaders, search the web for more (bonus)
    if search_client is not None and len(intel.leadership) < MIN_LEADERS_BEFORE_WEB_SEARCH:
        console.print(
            f"[bold cyan]{domain}[/] only {len(intel.leadership)} leader(s) found, "
            "searching the web..."
        )
        context = await search_leadership_context(search_client, domain)
        if context:
            found = await extract_leadership(llm_client, domain, context)
            tracker.add(found.input_tokens, found.output_tokens)
            intel = intel.model_copy(
                update={"leadership": merge_leadership(intel.leadership, found.people)}
            )
            console.print(f"  web search added {len(found.people)} candidate(s)")

    # Step 4b: fill missing LinkedIn URLs via web search (bonus)
    console.print(f"[bold cyan]{domain}[/] searching LinkedIn profiles...")
    intel, searches = await enrich_leadership(search_client, intel, domain)
    console.print(f"  {searches} search(es) used")


    # Step 5: calibrate confidence and decide status
    intel = intel.model_copy(
        update={"confidence_score": calibrate_confidence(intel, len(scraped))}
    )
    status = "success" if len(scraped) >= 2 else "partial"

    return DomainResult(
        domain=domain,
        status=status,
        data=intel,
        pages_scraped=scraped,
        cost=tracker.to_cost_info(),
    )


async def process_domain(
    browser: Browser, llm_client, search_client, raw_domain: str
) -> DomainResult:
    """
    Process one domain end to end and always return a DomainResult.

    Any unexpected exception is converted into a 'failed' result so that one
    bad domain never stops the whole run.
    """
    domain = normalize_domain(raw_domain)
    try:
        return await _process(browser, llm_client, search_client, domain)
    except Exception as exc:  # last-resort safety net
        return DomainResult(
            domain=domain, status="failed", error=f"Unexpected error: {exc}"
        )
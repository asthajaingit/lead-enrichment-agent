import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import ValidationError
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.schemas import CompanyIntel, LeadershipExtraction, TeamMember

DEFAULT_MODEL = "gemini-flash-latest"

# Total markdown budget sent to the LLM per domain (token control)
MAX_TOTAL_CHARS = 30000

SYSTEM_PROMPT = """You are a precise B2B research analyst.
You receive cleaned text from several pages of one company's website.
Extract structured intelligence using ONLY the provided content.

Rules:
- company_overview: exactly 2 sentences describing what the company does.
- target_audience: who the product is built for (the ICP), in one short phrase or sentence.
- contact_emails: only generic/public emails that appear in the content. Never invent any.
- leadership: only people explicitly named with a role in the content.
- linkedin_url: only if the exact URL appears in the provided content or in the
  'Known LinkedIn URLs' list. Otherwise null. Never guess a URL.
- confidence_score: 0.0 to 1.0. Be honest. Use a low score when key fields
  (overview, audience, leadership) are missing or only weakly supported.
- If information is missing, leave the field empty instead of guessing."""

LEADERSHIP_PROMPT = """You receive web search snippets about one company.
List the company's founders and top executives (CEO, CTO, COO, CPO, co-founders, etc.)
that are explicitly named in the snippets.

Rules:
- Only include people who clearly founded or work at the given company.
- Use the role only as supported by the snippets; use null if unclear.
- Never invent people or roles. Always set linkedin_url to null.
- Return at most 6 people. If nobody is clearly named, return an empty list."""


@dataclass
class ExtractionResult:
    """Outcome of one LLM extraction call. Never raises; check `error`."""

    data: Optional[CompanyIntel] = None
    input_tokens: int = 0
    output_tokens: int = 0
    error: Optional[str] = None


@dataclass
class LeadershipResult:
    """Outcome of the leadership lookup. Never raises; check `error`."""

    people: list[TeamMember] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    error: Optional[str] = None


def build_client() -> genai.Client:
    """Create a Gemini client using GEMINI_API_KEY from the environment."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
    return genai.Client(api_key=api_key)


def _is_retryable(exc: BaseException) -> bool:
    """Retry on rate limits and temporary server errors only."""
    return isinstance(exc, errors.APIError) and exc.code in (429, 500, 503, 504)


def _read_usage(response) -> tuple[int, int]:
    """Return (input_tokens, output_tokens) from a Gemini response."""
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return 0, 0
    input_tokens = usage.prompt_token_count or 0
    # Thinking tokens (if any) are billed as output tokens
    output_tokens = (usage.candidates_token_count or 0) + (
        getattr(usage, "thoughts_token_count", 0) or 0
    )
    return input_tokens, output_tokens


def build_prompt(
    domain: str,
    pages: list[tuple[str, str]],
    emails: list[str],
    linkedin_urls: list[str],
) -> str:
    """Combine page markdown and regex findings into one prompt, within budget."""
    parts: list[str] = [f"Company domain: {domain}"]

    if emails:
        parts.append("Emails found on the site: " + ", ".join(emails))
    if linkedin_urls:
        parts.append("Known LinkedIn URLs: " + ", ".join(linkedin_urls))

    remaining = MAX_TOTAL_CHARS
    for url, markdown in pages:
        if remaining <= 0:
            break
        chunk = markdown[:remaining]
        parts.append(f"## PAGE: {url}\n{chunk}")
        remaining -= len(chunk)

    return "\n\n".join(parts)


def _sanitize(
    intel: CompanyIntel, source_text: str, linkedin_urls: list[str]
) -> CompanyIntel:
    """
    Guard against hallucinations: keep only emails that really appear in the
    source text and LinkedIn URLs that were actually found on the site.
    """
    source_lower = source_text.lower()
    emails = [e for e in intel.contact_emails if e in source_lower]

    known = {u.lower().rstrip("/") for u in linkedin_urls}
    leaders = []
    for person in intel.leadership:
        url = person.linkedin_url
        if url and url.lower().rstrip("/") not in known:
            person = person.model_copy(update={"linkedin_url": None})
        leaders.append(person)

    return intel.model_copy(update={"contact_emails": emails, "leadership": leaders})


async def extract_company_intel(
    client: genai.Client,
    domain: str,
    pages: list[tuple[str, str]],
    emails: list[str],
    linkedin_urls: list[str],
    model: Optional[str] = None,
) -> ExtractionResult:
    """
    Run the LLM extraction for one domain and return validated structured data.

    Retries on rate limits / server errors, validates the output against the
    Pydantic schema and never raises.
    """
    model_name = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    prompt = build_prompt(domain, pages, emails, linkedin_urls)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=CompanyIntel,
        temperature=0.0,
    )

    try:
        response = None
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=2, min=2, max=30),
            reraise=True,
        ):
            with attempt:
                response = await client.aio.models.generate_content(
                    model=model_name, contents=prompt, config=config
                )
    except Exception as exc:
        return ExtractionResult(error=f"LLM call failed: {exc}")

    input_tokens, output_tokens = _read_usage(response)

    try:
        intel = CompanyIntel.model_validate_json(response.text)
    except (ValidationError, ValueError, TypeError) as exc:
        return ExtractionResult(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=f"Invalid structured output: {exc}",
        )

    source_text = prompt  # everything the model was allowed to see
    intel = _sanitize(intel, source_text, linkedin_urls)

    return ExtractionResult(
        data=intel, input_tokens=input_tokens, output_tokens=output_tokens
    )


async def extract_leadership(
    client: genai.Client,
    domain: str,
    context: str,
    model: Optional[str] = None,
) -> LeadershipResult:
    """Extract founders/executives from web search snippets using the LLM."""
    model_name = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    prompt = f"Company domain: {domain}\n\n{context}"

    config = types.GenerateContentConfig(
        system_instruction=LEADERSHIP_PROMPT,
        response_mime_type="application/json",
        response_schema=LeadershipExtraction,
        temperature=0.0,
    )

    try:
        response = None
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=2, min=2, max=30),
            reraise=True,
        ):
            with attempt:
                response = await client.aio.models.generate_content(
                    model=model_name, contents=prompt, config=config
                )
    except Exception as exc:
        return LeadershipResult(error=f"Leadership LLM call failed: {exc}")

    input_tokens, output_tokens = _read_usage(response)

    try:
        parsed = LeadershipExtraction.model_validate_json(response.text)
    except (ValidationError, ValueError, TypeError) as exc:
        return LeadershipResult(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=f"Invalid leadership output: {exc}",
        )

    # Keep only people whose first and last name really appear in the snippets
    context_lower = context.lower()
    people: list[TeamMember] = []
    for person in parsed.people:
        parts = person.name.lower().split()
        if len(parts) >= 2 and parts[0] in context_lower and parts[-1] in context_lower:
            people.append(person.model_copy(update={"linkedin_url": None}))

    return LeadershipResult(
        people=people, input_tokens=input_tokens, output_tokens=output_tokens
    )
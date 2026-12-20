# Autonomous Lead Enrichment Agent

A Python agent that takes company domains, crawls their public website with a headless browser, cleans the content, and uses an LLM to extract structured company intelligence. Built as a take-home assignment for SoftwareBrio.

## What it extracts

For every domain:

- Company overview (2 sentences)
- Target audience / ICP
- Public contact emails
- Key leadership (name, role, LinkedIn URL)
- Data confidence score (0.0 to 1.0)
- Token usage and estimated API cost

## How it works

1. **Fetch** the homepage with Playwright (headless Chromium, JS-rendered pages supported).
2. **Discover** useful same-domain subpages (`/about`, `/team`, `/contact`, `/pricing`, ...) from the homepage links, plus direct fallback guesses.
3. **Clean** each page: strip scripts, styles, SVGs, navigation and footers, then convert to compact markdown. Emails and LinkedIn URLs are pulled from the raw HTML first so nothing is lost.
4. **Extract** with Gemini using a Pydantic schema as a strict structured output, then sanitize the result (emails and LinkedIn URLs must really appear in the source).
5. **Agentic fallback:** if fewer than 3 leaders were found on the site, the agent searches the web with Tavily, extracts founders/executives from the snippets, and merges them in.
6. **LinkedIn lookup:** missing LinkedIn profile URLs are searched via Tavily and accepted only if the person's first and last name match the result.
7. **Confidence calibration:** the final score blends the LLM's own estimate with a rule-based completeness score, because LLMs tend to be over-confident.

## Resilience

- Every fetch returns a result object instead of raising (404s, timeouts, DNS errors, bot-protection pages).
- Retries with backoff for timeouts, 5xx and 429 responses (browser and LLM calls).
- Duplicate pages (for example redirects) are skipped to save tokens.
- A failure on one domain never stops the others; it is reported with `status: failed` and an error message.
- If `TAVILY_API_KEY` is missing, the search bonus is skipped and the rest still works.

## Token optimization

Raw HTML (hundreds of thousands of characters per page) is reduced to a few thousand characters of markdown, and the total text sent to the LLM per domain is capped at 30,000 characters.

## Project structure

```
.
├── main.py              # CLI entry point, writes output.json
├── requirements.txt
├── .env.example
└── src/
    ├── schemas.py       # Pydantic models (output + LLM schemas)
    ├── browser.py       # Playwright fetching with error handling
    ├── cleaner.py       # HTML to markdown, email/LinkedIn extraction
    ├── discovery.py     # Subpage discovery
    ├── extractor.py     # Gemini structured extraction
    ├── search.py        # Tavily search (leadership + LinkedIn)
    ├── cost.py          # Token and cost tracking
    └── pipeline.py      # Per-domain orchestration
```

## Setup

Requires Python 3.10+.

```bash
git clone <your-repo-url>
cd <repo-folder>

python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate

pip install -r requirements.txt
playwright install chromium
```

Create a `.env` file (see `.env.example`):

```env
GEMINI_API_KEY=your_gemini_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_INPUT_PRICE_PER_M=0.30
GEMINI_OUTPUT_PRICE_PER_M=2.50
TAVILY_API_KEY=your_tavily_key
```

- `GEMINI_API_KEY`: get one at https://aistudio.google.com/apikey
- `TAVILY_API_KEY`: get one at https://tavily.com (optional, enables the search bonus)
- `GEMINI_MODEL`: any Gemini model available to your key
- The two price variables (USD per 1M tokens) are used only for the cost estimate. Check the current rates for your model at https://ai.google.dev/gemini-api/docs/pricing

## Usage

Run on the three assignment targets (postman.com, supabase.com, vapi.ai):

```bash
python main.py
```

Run on your own domains:

```bash
python main.py --domains stripe.com notion.so --output my_output.json
```

The script prints progress, a summary table, the total estimated cost, and writes the results to `output.json`.

## Output format

```json
{
  "generated_at": "...",
  "model": "...",
  "results": [
    {
      "domain": "example.com",
      "status": "success",
      "data": {
        "company_overview": "...",
        "target_audience": "...",
        "contact_emails": ["..."],
        "leadership": [{"name": "...", "role": "...", "linkedin_url": "..."}],
        "confidence_score": 0.9
      },
      "pages_scraped": ["..."],
      "error": null,
      "cost": {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0}
    }
  ],
  "total_cost": {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0}
}
```

`status` is `success` (at least 2 pages scraped), `partial` (only the homepage worked) or `failed`.

## Known limitations

- Leadership found through web search comes from search snippets and may be outdated; verify before using it.
- Some sites have no `/about` or `/team` page, so those domains end up as `partial` with fewer fields.
- Heavily protected sites (strict bot detection) can still block the headless browser.
- Domains are processed one after another to respect free-tier rate limits.
### Web UI (optional)

A small web interface is included. It runs the same pipeline in the background and shows the results as case files.

```bash
python server.py
```

Then open http://127.0.0.1:5000 (it opens automatically).
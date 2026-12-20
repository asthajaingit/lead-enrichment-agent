import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from playwright.async_api import async_playwright
from rich.console import Console
from rich.table import Table

from src.browser import launch_browser
from src.cost import summarize_costs
from src.extractor import DEFAULT_MODEL, build_client
from src.pipeline import process_domain
from src.schemas import DomainResult
from src.search import build_search_client

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]

console = Console()

STATUS_COLORS = {"success": "green", "partial": "yellow", "failed": "red"}


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Autonomous lead enrichment agent for company domains."
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_DOMAINS,
        help="Company domains to process (default: the 3 assignment targets).",
    )
    parser.add_argument(
        "--output",
        default="output.json",
        help="Path of the JSON file to write (default: output.json).",
    )
    return parser.parse_args()


def print_summary(results: list[DomainResult]) -> None:
    """Print a compact summary table of all processed domains."""
    table = Table(title="Lead Enrichment Summary")
    for column in ("Domain", "Status", "Pages", "Leaders", "Emails", "Confidence", "Cost (USD)"):
        table.add_column(column)

    for result in results:
        color = STATUS_COLORS[result.status]
        data = result.data
        table.add_row(
            result.domain,
            f"[{color}]{result.status}[/]",
            str(len(result.pages_scraped)),
            str(len(data.leadership)) if data else "-",
            str(len(data.contact_emails)) if data else "-",
            f"{data.confidence_score:.2f}" if data else "-",
            f"{result.cost.estimated_cost_usd:.4f}" if result.cost else "-",
        )

    console.print(table)

    for result in results:
        if result.error:
            console.print(f"[red]{result.domain}[/]: {result.error}")


async def run(domains: list[str], output_path: str) -> None:
    """Process all domains and write the results to a JSON file."""
    try:
        llm_client = build_client()
    except RuntimeError as exc:
        console.print(f"[red]Configuration error:[/] {exc}")
        return

    search_client = build_search_client()
    if search_client is None:
        console.print(
            "[yellow]TAVILY_API_KEY not set: LinkedIn search will be skipped.[/]"
        )

    results: list[DomainResult] = []
    async with async_playwright() as playwright:
        browser = await launch_browser(playwright)
        try:
            for domain in domains:
                result = await process_domain(
                    browser, llm_client, search_client, domain
                )
                results.append(result)
        finally:
            await browser.close()

    total_cost = summarize_costs([r.cost for r in results if r.cost])

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        "results": [r.model_dump() for r in results],
        "total_cost": total_cost.model_dump(),
    }
    Path(output_path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print_summary(results)
    console.print(
        f"\nTotal tokens: {total_cost.input_tokens} in / {total_cost.output_tokens} out "
        f"| Estimated cost: ${total_cost.estimated_cost_usd:.4f}"
    )
    console.print(f"Results saved to [bold]{output_path}[/]")


def main() -> None:
    """Entry point."""
    args = parse_args()
    asyncio.run(run(args.domains, args.output))


if __name__ == "__main__":
    main()
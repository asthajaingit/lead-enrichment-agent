import asyncio
from dataclasses import dataclass
from typing import Optional

from playwright.async_api import Browser, Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# Text snippets that usually appear on bot-protection / challenge pages
BOT_BLOCK_MARKERS = (
    "just a moment",
    "verify you are human",
    "attention required",
    "access denied",
    "captcha",
    "unusual traffic",
)

# Resource types we never need; blocking them makes pages load faster
BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}


@dataclass
class PageResult:
    """Outcome of a single page fetch. Never raises; check `ok` and `error`."""

    url: str
    html: str = ""
    status_code: Optional[int] = None
    ok: bool = False
    error: Optional[str] = None


def _looks_like_bot_block(html: str) -> bool:
    """Cheap heuristic: short pages containing challenge keywords."""
    sample = html[:3000].lower()
    return any(marker in sample for marker in BOT_BLOCK_MARKERS)


async def _block_heavy_resources(route) -> None:
    """Abort requests for images, media and fonts to save time and bandwidth."""
    if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
        await route.abort()
    else:
        await route.continue_()


async def fetch_page(
    browser: Browser,
    url: str,
    timeout_ms: int = 20000,
    retries: int = 2,
) -> PageResult:
    """
    Fetch a URL with a headless browser and return its fully rendered HTML.

    Handles timeouts, HTTP errors and bot blockers without raising.
    Retries a few times with a short backoff before giving up.
    """
    last_error = "Unknown error"

    for attempt in range(1, retries + 2):
        context = await browser.new_context(user_agent=USER_AGENT)
        page = await context.new_page()
        await page.route("**/*", _block_heavy_resources)

        try:
            response = await page.goto(
                url, wait_until="domcontentloaded", timeout=timeout_ms
            )
            # Give JS-rendered content a moment to appear (best effort only)
            try:
                await page.wait_for_load_state("networkidle", timeout=5000)
            except PlaywrightTimeout:
                pass

            status = response.status if response else None
            html = await page.content()

            if status is not None and status >= 400:
                last_error = f"HTTP {status}"
                # 4xx (except 429) will not fix itself, so stop retrying
                if status != 429 and status < 500:
                    return PageResult(url=url, status_code=status, error=last_error)
            elif _looks_like_bot_block(html):
                last_error = "Blocked by bot protection"
            else:
                return PageResult(url=url, html=html, status_code=status, ok=True)

        except PlaywrightTimeout:
            last_error = f"Timeout after {timeout_ms} ms"
        except PlaywrightError as exc:
            # Covers DNS failures, connection resets, invalid URLs, etc.
            last_error = f"Browser error: {str(exc).splitlines()[0]}"
        except Exception as exc:  # last-resort safety net
            last_error = f"Unexpected error: {exc}"
        finally:
            await context.close()

        if attempt <= retries:
            await asyncio.sleep(1.5 * attempt)  # simple linear backoff

    return PageResult(url=url, error=last_error)


async def launch_browser(playwright) -> Browser:
    """Launch a headless Chromium instance."""
    return await playwright.chromium.launch(headless=True)


__all__ = ["PageResult", "fetch_page", "launch_browser", "async_playwright"]
import logging
import os
from dataclasses import dataclass
from typing import Optional

from src.schemas import CostInfo

logger = logging.getLogger(__name__)

_pricing_warning_shown = False


def _read_price(env_name: str) -> Optional[float]:
    """Read a price (USD per 1M tokens) from the environment, or None if invalid."""
    raw = os.getenv(env_name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """
    Estimate the API cost in USD from token counts.

    Prices come from GEMINI_INPUT_PRICE_PER_M and GEMINI_OUTPUT_PRICE_PER_M
    (USD per 1M tokens). If they are missing, 0.0 is returned and a warning
    is logged once.
    """
    global _pricing_warning_shown

    input_price = _read_price("GEMINI_INPUT_PRICE_PER_M")
    output_price = _read_price("GEMINI_OUTPUT_PRICE_PER_M")

    if input_price is None or output_price is None:
        if not _pricing_warning_shown:
            logger.warning(
                "Pricing env vars are not set; estimated cost will be reported as 0.0"
            )
            _pricing_warning_shown = True
        return 0.0

    cost = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
    return round(cost, 6)


@dataclass
class CostTracker:
    """Accumulates token usage for one domain (several LLM calls are allowed)."""

    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, input_tokens: int, output_tokens: int) -> None:
        """Add the token usage of one LLM call."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def to_cost_info(self) -> CostInfo:
        """Convert the accumulated usage into the CostInfo schema."""
        return CostInfo(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            estimated_cost_usd=estimate_cost_usd(
                self.input_tokens, self.output_tokens
            ),
        )


def summarize_costs(costs: list[CostInfo]) -> CostInfo:
    """Sum the costs of several domains into one total."""
    return CostInfo(
        input_tokens=sum(c.input_tokens for c in costs),
        output_tokens=sum(c.output_tokens for c in costs),
        estimated_cost_usd=round(sum(c.estimated_cost_usd for c in costs), 6),
    )
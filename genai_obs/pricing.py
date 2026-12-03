# genai_obs/pricing.py
from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Price:
    input: float                       # USD per 1M regular input tokens
    output: float                      # USD per 1M output tokens
    cache_read: float | None = None    # USD per 1M cache-read tokens (defaults to `input`)
    cache_write: float | None = None   # USD per 1M cache-write tokens (defaults to `input`)


# !! ILLUSTRATIVE VALUES ONLY. Replace with current numbers from your provider's pricing page,
# and review them whenever prices or models change.
PRICES: dict[str, Price] = {
    "demo-model-large": Price(input=3.00, output=15.00, cache_read=0.30, cache_write=3.75),
    "demo-model-small": Price(input=0.25, output=1.25),
}

_warned: set[str] = set()


def _lookup(model: str) -> Price | None:
    matches = [k for k in PRICES if model.startswith(k)]
    return PRICES[max(matches, key=len)] if matches else None


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    price = _lookup(model)
    if price is None:
        if model not in _warned:  # warn once per model, not once per call
            _warned.add(model)
            log.warning("No price configured for model %r; cost reported as 0", model)
        return 0.0

    uncached = max(input_tokens - cache_read_tokens - cache_write_tokens, 0)
    total = (
        uncached * price.input
        + cache_read_tokens * (price.cache_read if price.cache_read is not None else price.input)
        + cache_write_tokens * (price.cache_write if price.cache_write is not None else price.input)
        + output_tokens * price.output
    )
    return total / 1_000_000

"""Spot exchange rates from Yahoo, used when a share is quoted in one currency and reported in another (ADRs, AZN.L)."""
from __future__ import annotations

import logging
import math
import time
from typing import Optional

import yfinance as yf
from .single_flight import single_flight

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 3600
_CACHE: dict[tuple[str, str], tuple[float, float]] = {}

# Quote units that are 1/100 of a currency. Prices are converted to the main unit as soon as they are fetched.
MINOR_UNITS = {"GBp": "GBP", "ZAc": "ZAR", "ILA": "ILS"}


@single_flight
def get_fx_rate(base: str, quote: str) -> Optional[float]:
    """Units of `quote` per one unit of `base` (get_fx_rate("USD", "TWD") is about 30). None if unavailable, never guessed."""
    if base == quote:
        return 1.0
    key = (base, quote)
    if key in _CACHE and time.time() - _CACHE[key][0] < CACHE_TTL_SECONDS:
        return _CACHE[key][1]
    try:
        closes = yf.Ticker(f"{base}{quote}=X").history(period="5d")["Close"].dropna()
        rate = float(closes.iloc[-1])
    except Exception as exc:
        logger.warning("FX rate %s/%s unavailable (%s)", base, quote, exc)
        return None
    if not math.isfinite(rate) or rate <= 0:
        return None
    _CACHE[key] = (time.time(), rate)
    return rate

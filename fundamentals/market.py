"""Market-data tool: latest price, market cap and 52-week range via yfinance.

Price-based ratios (P/E, EV/EBITDA, ...) compare the quote with the statements, so the quote currency is always
returned. Pence and similar minor units are converted to the main unit (GBp -> GBP) here. For multi-class companies
(GOOG/GOOGL) `price` is per share of this ticker's class while `market_cap` covers
the whole company.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Literal, Optional

import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

from . import statements as st
from .fx import MINOR_UNITS
from .single_flight import single_flight

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 300
_CACHE: dict[str, tuple[float, "MarketData"]] = {}


class MarketData(BaseModel):
    ticker: str
    price: float = Field(..., description="Latest price per share, in `currency`.")
    currency: Optional[str] = Field(
        None, description="Quote currency in main units, e.g. 'USD' or 'GBP' (never pence). Null = not reported."
    )
    market_cap: Optional[float] = Field(
        None, description="Whole-company market capitalization in `currency`. Null = not available (not zero)."
    )
    market_cap_source: Optional[Literal["yahoo", "price_x_shares"]] = None
    shares_outstanding: Optional[float] = Field(None, description="Shares outstanding per the data source. Null = not available.")
    fifty_two_week_high: Optional[float] = Field(None, description="52-week high. Null = not available.")
    fifty_two_week_low: Optional[float] = Field(None, description="52-week low. Null = not available.")
    as_of: str = Field(..., description="UTC timestamp of the fetch (quotes may be delayed ~15 minutes).")
    notes: str = (
        "Price is per share of this ticker's class; market_cap covers the whole company. "
        "Null fields were not available, not zero."
    )


def _pick(fi: Any, *names: str) -> Optional[float]:
    """Read the first available value from yfinance's fast_info (attribute or key access)."""
    if fi is None:
        return None
    for name in names:
        value = None
        try:
            value = getattr(fi, name, None)
            if value is None:
                value = fi[name]
        except Exception:
            value = None
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        return value
    return None


def _history_close(tk) -> Optional[float]:
    try:
        closes = tk.history(period="5d")["Close"].dropna()
        return float(closes.iloc[-1]) if len(closes) else None
    except Exception:
        return None


def _fetch(ticker: str) -> MarketData:
    tk = yf.Ticker(ticker)
    try:
        fi = tk.fast_info
    except Exception as exc:
        logger.warning("%s: fast_info failed (%s)", ticker, exc)
        fi = None

    price = _pick(fi, "last_price", "lastPrice")
    if price is None:
        price = _history_close(tk)
    if price is None or price <= 0:
        raise st.FinancialDataError(f"No price available for '{ticker}' (invalid ticker, delisted, or Yahoo unavailable).")

    currency = _pick(fi, "currency")
    high, low = _pick(fi, "year_high", "yearHigh"), _pick(fi, "year_low", "yearLow")
    if currency in MINOR_UNITS:      # prices arrive in pence/cents, but yfinance's market cap is already in the main unit
        currency = MINOR_UNITS[currency]
        price, high, low = (x / 100 if x is not None else None for x in (price, high, low))

    shares = _pick(fi, "shares")
    market_cap = _pick(fi, "market_cap", "marketCap")
    source: Optional[str] = "yahoo" if market_cap is not None else None
    if market_cap is None and shares:
        market_cap, source = float(price) * float(shares), "price_x_shares"

    return MarketData(
        ticker=ticker,
        price=float(price),
        currency=currency,
        market_cap=float(market_cap) if market_cap is not None else None,
        market_cap_source=source,
        shares_outstanding=float(shares) if shares else None,
        fifty_two_week_high=high,
        fifty_two_week_low=low,
        as_of=pd.Timestamp.now(tz="UTC").isoformat(),
    )


@single_flight
def get_market_data(ticker: str, *, use_cache: bool = True) -> MarketData:
    """Fetch the latest quote and market capitalization for a ticker.

    Raises FinancialDataError if no usable price can be found.
    """
    ticker = st.normalize_ticker(ticker)
    if use_cache and ticker in _CACHE and time.time() - _CACHE[ticker][0] < CACHE_TTL_SECONDS:
        return _CACHE[ticker][1]

    md = _fetch(ticker)
    if use_cache:
        _CACHE[ticker] = (time.time(), md)
    return md

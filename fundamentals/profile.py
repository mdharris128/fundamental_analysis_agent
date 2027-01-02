"""Company profile: name, sector, industry, country, size and a short business description (via yfinance).

Used by agents to understand what a company does (for example when choosing comparable peers). Everything
except the ticker is best-effort: yfinance's `info` endpoint is the flakiest part of the library, so missing
fields are null (never guessed) and the call only fails if nothing at all can be found.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

from .fx import MINOR_UNITS
from . import statements as st
from .market import get_market_data
from .single_flight import single_flight

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 3600
SUMMARY_CHARS = 600
_CACHE: dict[str, tuple[float, "CompanyProfile"]] = {}


class CompanyProfile(BaseModel):
    ticker: str
    name: Optional[str] = Field(None, description="Company name. Null = not available.")
    sector: Optional[str] = Field(None, description="Sector per Yahoo Finance's classification. Null = not available.")
    industry: Optional[str] = Field(None, description="Industry per Yahoo Finance's classification. Null = not available.")
    country: Optional[str] = Field(None, description="Country of the company's headquarters. Null = not available.")
    exchange: Optional[str] = Field(None, description="Listing exchange code. Null = not available.")
    currency: Optional[str] = Field(None, description="Quote currency. Null = not available.")
    market_cap: Optional[float] = Field(None, description="Market capitalization in `currency`. Null = not available.")
    business_summary: Optional[str] = Field(None, description=f"Short business description, cut to {SUMMARY_CHARS} characters. Null = not available.")
    as_of: str
    notes: str = "Fields come from Yahoo Finance and are best-effort. Null means not available, never zero."


def _clean(value: Any) -> Optional[str]:
    return str(value).strip() or None if value not in (None, "") else None


@single_flight
def get_company_profile(ticker: str, *, use_cache: bool = True) -> CompanyProfile:
    """Fetch a best-effort profile for a ticker. Raises FinancialDataError if nothing can be found."""
    ticker = st.normalize_ticker(ticker)
    if use_cache and ticker in _CACHE and time.time() - _CACHE[ticker][0] < CACHE_TTL_SECONDS:
        return _CACHE[ticker][1]

    info: dict = {}
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception as exc:  # yfinance raises assorted network/parse errors here
        logger.warning("%s: info lookup failed (%s)", ticker, exc)

    currency, market_cap = _clean(info.get("currency")), info.get("marketCap")
    try:
        md = get_market_data(ticker)
        currency, market_cap = currency or md.currency, market_cap or md.market_cap
    except st.FinancialDataError:
        pass

    summary = _clean(info.get("longBusinessSummary"))
    profile = CompanyProfile(
        ticker=ticker,
        name=_clean(info.get("longName") or info.get("shortName")),
        sector=_clean(info.get("sector")), industry=_clean(info.get("industry")), country=_clean(info.get("country")),
        exchange=_clean(info.get("exchange")), currency=MINOR_UNITS.get(currency, currency),
        market_cap=float(market_cap) if market_cap else None,
        business_summary=summary[:SUMMARY_CHARS] if summary else None,
        as_of=pd.Timestamp.now(tz="UTC").isoformat(),
    )
    if not any((profile.name, profile.sector, profile.industry, profile.market_cap)):
        raise st.FinancialDataError(f"No profile information found for '{ticker}' (invalid ticker, delisted, or Yahoo unavailable).")
    if use_cache:
        _CACHE[ticker] = (time.time(), profile)
    return profile

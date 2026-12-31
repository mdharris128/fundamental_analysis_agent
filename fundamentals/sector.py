"""Spot companies that the FCFF DCF and sales/EBITDA multiples don't fit, from Yahoo's industry string."""
from __future__ import annotations

import logging
import re
from typing import Optional

from .profile import get_company_profile

logger = logging.getLogger(__name__)

# Matched against the start of the industry, e.g. "Banks - Diversified", "REIT - Retail".
# Insurance brokers are fee businesses, so the ordinary methods apply to them.
_PATTERNS = {
    "bank": re.compile(r"banks\b", re.I),
    "insurer": re.compile(r"insurance\b(?!.*broker)", re.I),
    "reit": re.compile(r"reit\b", re.I),
}


def classify(industry: Optional[str]) -> Optional[str]:
    """'bank', 'insurer', 'reit', or None."""
    text = (industry or "").strip()
    return next((kind for kind, rx in _PATTERNS.items() if rx.match(text)), None)


# Deposits, loans and trading assets are a bank's or insurer's business, so these measures say nothing about its health.
NOT_MEANINGFUL = ("enterprise_value", "net_debt", "ev_to_ebitda", "fcf_yield", "fcf_margin", "cash_conversion",
                  "capex_to_revenue", "net_debt_to_ebitda", "interest_coverage", "current_ratio", "quick_ratio")
FINANCIAL_NOTE = ("bank_or_insurer: cash flow, free cash flow, net debt, debt growth and liquidity ratios move with "
                  "deposits, loans and trading assets. Do not treat them as strengths, weaknesses or risks.")


def company_type(ticker: str) -> tuple[Optional[str], Optional[str]]:
    """(kind, industry) for a ticker. Best-effort: (None, None) if the profile can't be loaded."""
    try:
        industry = get_company_profile(ticker).industry
    except Exception as exc:  # the profile is the flakiest lookup; the valuation still runs
        logger.warning("%s: industry lookup failed (%s)", ticker, exc)
        return None, None
    return classify(industry), industry

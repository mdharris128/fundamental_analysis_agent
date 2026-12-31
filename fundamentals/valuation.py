"""run_valuation: DCF + peer multiples side by side, summarized as valuation ranges.

The ranges ("football field") are facts about each method's output; this module does not blend
them into one target price and does not recommend buying or selling.
"""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field

from . import statements as st
from .dcf import DCFReport, ValuationError, run_dcf
from .market import get_market_data
from .peers import PeerValuationReport, compute_peer_valuation
from .ratios import Basis

logger = logging.getLogger(__name__)


class ValuationRange(BaseModel):
    method: str
    low: Optional[float] = None
    mid: Optional[float] = None
    high: Optional[float] = None


class ValuationReport(BaseModel):
    ticker: str
    as_of: str
    currency: Optional[str] = None
    price: float
    fifty_two_week_low: Optional[float] = None
    fifty_two_week_high: Optional[float] = None
    ranges: list[ValuationRange] = Field(default_factory=list, description="Per-share value ranges by method (low/mid/high).")
    dcf: Optional[DCFReport] = None
    dcf_error: Optional[str] = Field(None, description="Why the DCF could not be produced.")
    peers: Optional[PeerValuationReport] = None
    peers_error: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    notes: str = (
        "Ranges come from explicit assumptions and a chosen peer set; they are not forecasts or recommendations. "
        "Ranges from different methods are not averaged here."
    )


def run_valuation(ticker: str, peers: Optional[list[str]] = None, basis: Basis = "ttm", **dcf_kwargs) -> ValuationReport:
    """Run the DCF and, if peers are given, the peer-multiple valuation. Failures of one method don't block the other."""
    ticker = st.normalize_ticker(ticker)
    market = get_market_data(ticker)
    rep = ValuationReport(ticker=ticker, as_of=pd.Timestamp.now(tz="UTC").isoformat(), price=market.price,
                          fifty_two_week_low=market.fifty_two_week_low, fifty_two_week_high=market.fifty_two_week_high)

    try:
        rep.dcf = run_dcf(ticker, basis, **dcf_kwargs)
        rep.currency = rep.dcf.currency
        s = rep.dcf.scenarios
        rep.ranges.append(ValuationRange(method="dcf_bear_base_bull", low=s["bear"].value_per_share,
                                         mid=s["base"].value_per_share, high=s["bull"].value_per_share))
        rep.warnings += [f"dcf: {w}" for w in rep.dcf.warnings]
    except (ValuationError, st.FinancialDataError) as exc:
        rep.dcf_error = str(exc)
        rep.warnings.append(f"dcf_unavailable: {exc}")

    if peers:
        try:
            rep.peers = compute_peer_valuation(ticker, peers, basis)
            rep.currency = rep.currency or rep.peers.currency
            for m in rep.peers.stats:
                if m.implied_price_mid is not None:
                    rep.ranges.append(ValuationRange(method=f"peers_{m.multiple}_p25_median_p75" + ("_information_only" if m.information_only else ""), low=m.implied_price_low,
                                                     mid=m.implied_price_mid, high=m.implied_price_high))
            rep.warnings += [f"peers: {w}" for w in rep.peers.warnings]
        except (ValueError, st.FinancialDataError) as exc:
            rep.peers_error = str(exc)
            rep.warnings.append(f"peers_unavailable: {exc}")
    else:
        rep.warnings.append("no_peers_supplied: peer-multiple valuation was skipped.")
    return rep

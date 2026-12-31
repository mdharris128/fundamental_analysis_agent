"""Peer-multiple valuation: apply peers' P/E, EV/EBITDA and P/S to the target.

The peer list is explicit input (the agent or user chooses comparable companies and it is logged in
the report). Each peer goes through the same compute_ratios pipeline as the target. Peers whose
multiple isn't computable (negative earnings, currency mismatch, ...) are excluded per multiple.

Implied prices follow from scaling the target's own multiple, so no raw inputs are needed:
  * P/E, P/S : price x (peer multiple / target multiple)
  * EV/EBITDA: (EV x peer multiple / target multiple - net debt) / shares, shares = market cap / price
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from . import statements as st
from .sector import company_type
from .ratios import Basis, RatioReport, compute_ratios

logger = logging.getLogger(__name__)

MULTIPLES = ("pe", "ev_to_ebitda", "price_to_sales")
FINANCIAL_MULTIPLES = ("pe", "price_to_book")   # banks, insurers, REITs: sales and EBITDA multiples mean little
# Shown but left out of the fair value. P/B against a peer median ignores return on equity, which is what separates a
# bank's or insurer's P/B from its peers'. REITs keep it, because their P/E is distorted by depreciation.
INFORMATION_ONLY = {"bank": ("price_to_book",), "insurer": ("price_to_book",)}
# Outlier screen for peer values. Judgement calls, set without reference to any target's price.
MAX_MULTIPLE = {"pe": 100.0, "ev_to_ebitda": 50.0, "price_to_sales": 50.0, "price_to_book": 20.0}
OUTLIER_FACTOR = 3.0      # further than this multiple of (or fraction of) the median of the rest of the set
MIN_PEERS = 3
MAX_PEERS = 10


class PeerRow(BaseModel):
    ticker: str
    basis_used: Basis
    currency: Optional[str] = None
    market_cap: Optional[float] = None
    pe: Optional[float] = None
    ev_to_ebitda: Optional[float] = None
    price_to_sales: Optional[float] = None
    price_to_book: Optional[float] = None
    not_computed: dict[str, str] = Field(default_factory=dict, description="multiple -> why it is null for this peer.")


class MultipleStats(BaseModel):
    multiple: str
    n: int = Field(..., description="Peers with a usable (positive) value for this multiple.")
    p25: Optional[float] = None
    median: Optional[float] = None
    p75: Optional[float] = None
    target_value: Optional[float] = Field(None, description="The target's own multiple. Null = not computable (see `reason`).")
    target_vs_median: Optional[float] = Field(None, description="target / peer median - 1 (negative = target trades at a discount).")
    implied_price_low: Optional[float] = Field(None, description="Target price implied by the peer 25th percentile.")
    implied_price_mid: Optional[float] = Field(None, description="Target price implied by the peer median.")
    implied_price_high: Optional[float] = Field(None, description="Target price implied by the peer 75th percentile.")
    reason: Optional[str] = Field(None, description="Why the stats or implied prices are null.")
    excluded: dict[str, str] = Field(default_factory=dict, description="Peer -> why its value was screened out as an outlier.")
    information_only: bool = Field(False, description="Shown for context; not part of the fair value or the rating.")


class PeerValuationReport(BaseModel):
    ticker: str
    basis: Basis
    as_of: str
    currency: Optional[str] = None
    company_type: Optional[str] = Field(None, description="'bank', 'insurer' or 'reit' if only P/E and P/B apply; else null.")
    price: float
    peers_used: list[str]
    peers_failed: dict[str, str] = Field(default_factory=dict)
    rows: list[PeerRow]
    stats: list[MultipleStats]
    implied_price_median_of_medians: Optional[float] = Field(
        None, description="Median of the per-multiple implied prices from peer medians. A rough centre, not a target price."
    )
    warnings: list[str] = Field(default_factory=list)
    notes: str = (
        "Implied prices assume the target deserves the peer multiple; comparability (business model, growth, margins, "
        "size, geography) is a judgement call. Null means not computable, never zero."
    )


def _stats(values: list[float]) -> tuple[int, Optional[float], Optional[float], Optional[float]]:
    v = [x for x in values if x is not None and x > 0]
    if len(v) < MIN_PEERS:
        return len(v), None, None, None
    p25, med, p75 = (float(np.percentile(v, q)) for q in (25, 50, 75))
    return len(v), round(p25, 4), round(med, 4), round(p75, 4)


def _screen(name: str, rows: list[PeerRow]) -> tuple[list[float], dict[str, str]]:
    """Usable peer values for one multiple, and the outliers dropped: first a hard cap, then distance from the median."""
    values = {r.ticker: v for r in rows if (v := getattr(r, name)) is not None and v > 0}
    cap = MAX_MULTIPLE[name]
    excluded = {t: f"{v:.1f}x is above the {cap:.0f}x cap" for t, v in values.items() if v > cap}
    kept = {t: v for t, v in values.items() if t not in excluded}
    if len(kept) >= MIN_PEERS:
        med = float(np.median(list(kept.values())))
        excluded |= {t: f"{v:.1f}x is more than {OUTLIER_FACTOR:g}x away from the median of {med:.1f}x"
                     for t, v in kept.items() if v > med * OUTLIER_FACTOR or v < med / OUTLIER_FACTOR}
    return [v for t, v in values.items() if t not in excluded], excluded


def _implied(name: str, mult: float, target: RatioReport) -> tuple[Optional[float], Optional[str]]:
    tv = getattr(target.valuation, name)
    price, mcap = target.market.price, target.market.market_cap
    if tv is None or tv <= 0 or not price:
        return None, target.not_computed.get(name, "target_multiple_not_computable")
    if name in ("pe", "price_to_sales", "price_to_book"):
        return round(price * mult / tv, 2), None
    ev, nd = target.market.enterprise_value, target.market.net_debt
    if ev is None or nd is None or not mcap:
        return None, "inputs_not_reported: enterprise_value"
    equity = ev * mult / tv - nd
    if equity <= 0:
        return None, "non_positive_implied_equity"
    return round(equity / (mcap / price), 2), None


def compute_peer_valuation(ticker: str, peers: list[str], basis: Basis = "ttm") -> PeerValuationReport:
    """Value `ticker` against an explicit list of peers (3+ recommended, at most 10)."""
    ticker = st.normalize_ticker(ticker)
    seen: set[str] = {ticker}
    peer_list: list[str] = []
    for p in peers:
        n = st.normalize_ticker(p)
        if n not in seen:
            seen.add(n)
            peer_list.append(n)
    if not peer_list:
        raise ValueError("peers must contain at least one ticker other than the target")
    if len(peer_list) > MAX_PEERS:
        raise ValueError(f"at most {MAX_PEERS} peers are supported")

    target = compute_ratios(ticker, basis)
    if target.market.price is None:
        raise st.FinancialDataError(f"No market data for '{ticker}'; peer valuation needs a current price.")

    kind, industry = company_type(ticker)
    multiples = FINANCIAL_MULTIPLES if kind else MULTIPLES
    rows: list[PeerRow] = []
    failed: dict[str, str] = {}
    warnings: list[str] = []
    if kind:
        warnings.append(f"financial_company: {ticker} is a {kind} ({industry}), so only P/E and P/B are computed. "
                        + ("REIT P/E is distorted by depreciation (P/FFO is not available), and P/B ignores differences in "
                           "return on equity." if kind == "reit" else
                           "The fair value uses P/E only; P/B is shown for information because it ignores differences in "
                           "return on equity."))
    elif industry is None:
        warnings.append("industry_unknown: the bank/insurer/REIT check could not be applied.")
    for p in peer_list:
        try:
            r = compute_ratios(p, basis)
        except (st.FinancialDataError, ValueError) as exc:
            failed[p] = str(exc)
            continue
        rows.append(PeerRow(
            ticker=p, basis_used=r.basis_used, currency=r.market.currency, market_cap=r.market.market_cap,
            pe=r.valuation.pe, ev_to_ebitda=r.valuation.ev_to_ebitda, price_to_sales=r.valuation.price_to_sales,
            price_to_book=r.valuation.price_to_book,
            not_computed={m: r.not_computed[m] for m in multiples if m in r.not_computed},
        ))
    if failed:
        warnings.append(f"peers_failed: {', '.join(failed)} could not be loaded and were excluded.")
    if any(row.basis_used != target.basis_used for row in rows):
        warnings.append("mixed_basis: some peers fell back to fiscal-year figures while the target uses "
                        f"{target.basis_used}; multiples are not perfectly comparable.")
    if len(rows) < MIN_PEERS:
        warnings.append(f"small_peer_set: only {len(rows)} peer(s) loaded; medians need at least {MIN_PEERS} usable values.")

    stats: list[MultipleStats] = []
    mids: list[float] = []
    for m in multiples:
        values, excluded = _screen(m, rows)
        n, p25, med, p75 = _stats(values)
        tv = getattr(target.valuation, m)
        s = MultipleStats(multiple=m, n=n, p25=p25, median=med, p75=p75, target_value=tv, excluded=excluded,
                          information_only=m in INFORMATION_ONLY.get(kind, ()))
        if excluded:
            warnings.append(f"outlier_peer_values ({m}): " + "; ".join(f"{t} {why}" for t, why in excluded.items()) + ".")
        if med is None:
            s.reason = f"fewer_than_{MIN_PEERS}_peers_with_a_usable_{m}"
        else:
            if tv:
                s.target_vs_median = round(tv / med - 1, 4)
            lo, r1 = _implied(m, p25, target)  # type: ignore[arg-type]
            mid, _ = _implied(m, med, target)
            hi, _ = _implied(m, p75, target)  # type: ignore[arg-type]
            s.implied_price_low, s.implied_price_mid, s.implied_price_high = lo, mid, hi
            s.reason = r1
            if mid is not None and not s.information_only:
                mids.append(mid)
        stats.append(s)

    return PeerValuationReport(
        ticker=ticker, basis=target.basis_used, as_of=pd.Timestamp.now(tz="UTC").isoformat(), currency=target.market.currency,
        company_type=kind, price=target.market.price, peers_used=[r.ticker for r in rows], peers_failed=failed, rows=rows, stats=stats,
        implied_price_median_of_medians=round(float(np.median(mids)), 2) if mids else None,
        warnings=warnings + [w for w in target.warnings if w.startswith(("currency_mismatch", "fx_converted", "no_market_data"))],
    )

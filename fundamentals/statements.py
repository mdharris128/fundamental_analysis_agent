"""Data layer: fetch + normalize financial statements from yfinance.

One generic engine (`_get_statement`) drives all three statements. Each statement
is just a spec: yfinance label map, required fields, and a derive() step.

pip install yfinance pandas numpy
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import pandas as pd
import yfinance as yf
from .single_flight import single_flight


logger = logging.getLogger(__name__)

Period = Literal["annual", "quarterly"]
CACHE_TTL_SECONDS = 3600
_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$")
_CACHE: dict[tuple, tuple[float, pd.DataFrame]] = {}


class FinancialDataError(Exception):
    """Raised when no usable statement can be retrieved for a ticker."""


# --------------------------------------------------------------------------- #
# Field maps: yfinance label -> canonical snake_case name
# --------------------------------------------------------------------------- #
INCOME_FIELDS = {
    "Total Revenue": "revenue",
    "Cost Of Revenue": "cost_of_revenue",
    "Gross Profit": "gross_profit",
    "Research And Development": "r_and_d",
    "Selling General And Administration": "sg_and_a",
    "Operating Expense": "operating_expense",
    "Operating Income": "operating_income",
    "EBIT": "ebit",
    "EBITDA": "ebitda",
    "Interest Expense": "interest_expense",
    "Pretax Income": "pretax_income",
    "Tax Provision": "tax_provision",
    "Net Income": "net_income",
    "Basic EPS": "eps_basic",
    "Diluted EPS": "eps_diluted",
    "Basic Average Shares": "shares_basic",
    "Diluted Average Shares": "shares_diluted",
}

BALANCE_FIELDS = {
    "Total Assets": "total_assets",
    "Current Assets": "current_assets",
    "Cash And Cash Equivalents": "cash_and_equivalents",
    "Cash Cash Equivalents And Short Term Investments": "cash_and_short_term_investments",
    "Accounts Receivable": "accounts_receivable",
    "Inventory": "inventory",
    "Total Liabilities Net Minority Interest": "total_liabilities",
    "Current Liabilities": "current_liabilities",
    "Current Debt": "current_debt",
    "Long Term Debt": "long_term_debt",
    "Total Debt": "total_debt",
    "Stockholders Equity": "stockholders_equity",
    "Retained Earnings": "retained_earnings",
    "Working Capital": "working_capital",
    "Ordinary Shares Number": "shares_outstanding",
}

CASHFLOW_FIELDS = {
    "Operating Cash Flow": "operating_cash_flow",
    "Investing Cash Flow": "investing_cash_flow",
    "Financing Cash Flow": "financing_cash_flow",
    "Capital Expenditure": "capital_expenditure",  # reported negative (outflow)
    "Free Cash Flow": "free_cash_flow",
    "Depreciation And Amortization": "depreciation_amortization",
    "Stock Based Compensation": "stock_based_compensation",
    "Change In Working Capital": "change_in_working_capital",
    "Repurchase Of Capital Stock": "share_repurchases",  # negative (outflow)
    "Cash Dividends Paid": "dividends_paid",  # negative (outflow)
    "Issuance Of Debt": "debt_issued",
    "Repayment Of Debt": "debt_repaid",
}


# --------------------------------------------------------------------------- #
# Derived metrics (always computed in code, never by the LLM)
# --------------------------------------------------------------------------- #
def _lag(period: str) -> int:
    # Rows are newest-first. Quarterly compares to the same quarter last year.
    return 1 if period == "annual" else 4


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b != 0)


def _fill(df: pd.DataFrame, col: str, derived: pd.Series) -> None:
    """Fill gaps row by row: keep reported values, derive only where they're NaN."""
    df[col] = df[col].fillna(derived) if col in df else derived


def _derive_income(df: pd.DataFrame, period: str) -> pd.DataFrame:
    cols = set(df.columns)
    if {"revenue", "cost_of_revenue"} <= cols:
        _fill(df, "gross_profit", df["revenue"] - df["cost_of_revenue"])
    if "revenue" in df:
        for src, name in [
            ("gross_profit", "gross_margin"),
            ("operating_income", "operating_margin"),
            ("net_income", "net_margin"),
        ]:
            if src in df:
                df[name] = _safe_div(df[src], df["revenue"])
        df["revenue_growth_yoy"] = _safe_div(df["revenue"], df["revenue"].shift(-_lag(period))) - 1
    return df


def _derive_balance(df: pd.DataFrame, period: str) -> pd.DataFrame:
    cols = set(df.columns)
    # Net debt is always derived here (not taken from Yahoo) so every period uses one
    # definition: total debt (incl. leases) minus cash & short-term investments.
    cash = None
    for c in ("cash_and_short_term_investments", "cash_and_equivalents"):
        if c in df:
            cash = df[c] if cash is None else cash.fillna(df[c])
    if cash is not None and "total_debt" in cols:
        df["net_debt"] = df["total_debt"] - cash
    if {"current_assets", "current_liabilities"} <= cols:
        df["current_ratio"] = _safe_div(df["current_assets"], df["current_liabilities"])
    if {"total_debt", "stockholders_equity"} <= cols:
        df["debt_to_equity"] = _safe_div(df["total_debt"], df["stockholders_equity"])
    return df


def _derive_cashflow(df: pd.DataFrame, period: str) -> pd.DataFrame:
    cols = set(df.columns)
    if {"operating_cash_flow", "capital_expenditure"} <= cols:
        _fill(df, "free_cash_flow", df["operating_cash_flow"] + df["capital_expenditure"])
    if "free_cash_flow" in df:
        prior = df["free_cash_flow"].shift(-_lag(period))
        # Growth off a zero/negative base is meaningless, so leave it NaN.
        df["fcf_growth_yoy"] = (df["free_cash_flow"] / prior - 1).where(prior > 0)
    return df


# --------------------------------------------------------------------------- #
# Statement specs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StatementSpec:
    kind: str
    annual_attr: str
    quarterly_attr: str
    fields: dict[str, str]
    required: tuple[str, ...]
    derive: Callable[[pd.DataFrame, str], pd.DataFrame]


SPECS: dict[str, StatementSpec] = {
    "income_statement": StatementSpec(
        "income_statement", "income_stmt", "quarterly_income_stmt",
        INCOME_FIELDS, ("revenue", "operating_income", "net_income"), _derive_income,
    ),
    "balance_sheet": StatementSpec(
        "balance_sheet", "balance_sheet", "quarterly_balance_sheet",
        BALANCE_FIELDS, ("total_assets", "total_liabilities", "stockholders_equity"), _derive_balance,
    ),
    "cash_flow": StatementSpec(
        "cash_flow", "cashflow", "quarterly_cashflow",
        CASHFLOW_FIELDS, ("operating_cash_flow", "capital_expenditure", "free_cash_flow"), _derive_cashflow,
    ),
}


# --------------------------------------------------------------------------- #
# Shared engine
# --------------------------------------------------------------------------- #
def normalize_ticker(ticker: str) -> str:
    t = (ticker or "").strip().upper()
    if not _TICKER_RE.match(t):
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")
    return t


def _fetch_with_retry(tk, attr: str, ticker: str, retries: int, backoff: float) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            df = getattr(tk, attr)
            if df is not None and not df.empty:
                return df
            last_err = FinancialDataError("empty response")
        except Exception as exc:  # yfinance raises assorted network/parse errors
            last_err = exc
        logger.warning("%s: attempt %d/%d failed (%s)", ticker, attempt, retries, last_err)
        if attempt < retries:
            time.sleep(backoff**attempt)
    raise FinancialDataError(
        f"No data for '{ticker}' after {retries} attempts "
        f"(invalid ticker, delisted, or Yahoo unavailable): {last_err}"
    )


def _get_currency(tk) -> str | None:
    try:
        return tk.info.get("financialCurrency")
    except Exception:
        return None  # nice-to-have, never fatal


def _normalize(
    spec: StatementSpec, raw: pd.DataFrame, ticker: str, period: str,
    max_periods: int, currency: str | None,
) -> pd.DataFrame:
    # yfinance: rows = line items, columns = period-end dates. Flip and sort.
    df = raw.T.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index(ascending=False)

    present = {src: dst for src, dst in spec.fields.items() if src in df.columns}
    if not present:
        raise FinancialDataError(f"'{ticker}': {spec.kind} returned but has no recognized line items.")

    df = df[list(present)].rename(columns=present).apply(pd.to_numeric, errors="coerce")
    df = df.dropna(how="all")  # drop periods Yahoo hasn't filled in yet
    df.index.name = "period_end"

    # Derive on the full history first so growth rates survive the head() below.
    df = spec.derive(df, period)
    df = df.replace([np.inf, -np.inf], np.nan).head(max_periods)

    df.attrs.update(
        ticker=ticker,
        kind=spec.kind,
        period=period,
        currency=currency,
        missing_required=[c for c in spec.required if c not in df or df[c].isna().all()],
        fetched_at=pd.Timestamp.now(tz="UTC").isoformat(),
    )
    return df


@single_flight
def _get_statement(
    kind: str, ticker: str, period: Period, max_periods: int,
    retries: int, backoff: float, use_cache: bool,
) -> pd.DataFrame:
    if period not in ("annual", "quarterly"):
        raise ValueError("period must be 'annual' or 'quarterly'")
    if max_periods < 1:
        raise ValueError("max_periods must be >= 1")
    ticker = normalize_ticker(ticker)
    spec = SPECS[kind]

    key = (kind, ticker, period, max_periods)
    if use_cache and key in _CACHE and time.time() - _CACHE[key][0] < CACHE_TTL_SECONDS:
        return _CACHE[key][1].copy()

    tk = yf.Ticker(ticker)
    attr = spec.annual_attr if period == "annual" else spec.quarterly_attr
    raw = _fetch_with_retry(tk, attr, ticker, retries, backoff)
    currency = _get_currency(tk)
    df = _normalize(spec, raw, ticker, period, max_periods, currency)

    if use_cache:
        _CACHE[key] = (time.time(), df)
    return df.copy()


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def get_income_statement(ticker: str, period: Period = "annual", max_periods: int = 5,
                         *, retries: int = 3, backoff: float = 2.0, use_cache: bool = True) -> pd.DataFrame:
    """Normalized income statement: one row per period (newest first), canonical columns."""
    return _get_statement("income_statement", ticker, period, max_periods, retries, backoff, use_cache)


def get_balance_sheet(ticker: str, period: Period = "annual", max_periods: int = 5,
                      *, retries: int = 3, backoff: float = 2.0, use_cache: bool = True) -> pd.DataFrame:
    """Normalized balance sheet (derives net_debt, current_ratio, debt_to_equity)."""
    return _get_statement("balance_sheet", ticker, period, max_periods, retries, backoff, use_cache)


def get_cash_flow(ticker: str, period: Period = "annual", max_periods: int = 5,
                  *, retries: int = 3, backoff: float = 2.0, use_cache: bool = True) -> pd.DataFrame:
    """Normalized cash flow statement (derives free_cash_flow = CFO + capex when missing)."""
    return _get_statement("cash_flow", ticker, period, max_periods, retries, backoff, use_cache)

"""Pydantic schemas: tool inputs, typed outputs, and DataFrame -> model conversion.

pip install pydantic>=2
"""
from __future__ import annotations

from datetime import date
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .statements import normalize_ticker

NULL_NOTE = "Null means not reported (not zero)."
NOTE = (
    "Monetary values are raw units of `currency` (not millions). Periods are newest first. "
    "A field that is absent/null was not reported for that period; it is NOT zero and must not be assumed to be."
)


def _f(description: str) -> Any:
    """Optional numeric field whose description always carries the null-means-not-reported note."""
    return Field(None, description=f"{description} {NULL_NOTE}")


# ----------------------------- tool input --------------------------------- #
class TickerRequest(BaseModel):
    """Arguments for tools that only need a ticker."""

    ticker: str = Field(..., description="Stock ticker symbol, e.g. 'AAPL' or 'BRK-B'.", examples=["AAPL"])

    @field_validator("ticker")
    @classmethod
    def _clean_ticker(cls, v: str) -> str:
        return normalize_ticker(v)


class StatementRequest(TickerRequest):
    """Arguments the agent supplies when calling a statement tool."""

    period: Literal["annual", "quarterly"] = Field(
        "annual", description="'annual' for fiscal years, 'quarterly' for fiscal quarters."
    )
    max_periods: int = Field(
        4, ge=1, le=10, description="How many most-recent periods to return (Yahoo provides ~4 annual / ~5 quarterly)."
    )


class RatiosRequest(TickerRequest):
    """Arguments for compute_ratios."""

    basis: Literal["ttm", "fiscal_year"] = Field(
        "ttm",
        description="'ttm' = trailing four quarters (recommended; current). 'fiscal_year' = last reported fiscal year, "
        "which can be months out of date relative to the current price.",
    )


class DCFRequest(RatiosRequest):
    """Arguments for run_dcf. Overrides apply to the BASE scenario; bear/bull are derived from it."""

    horizon_years: Optional[int] = Field(None, ge=3, le=10, description="Explicit forecast years before the terminal value. Leave unset: 10 when growth starts above terminal growth, else 5.")
    wacc: Optional[float] = Field(
        None, gt=0.02, lt=0.30,
        description="Discount rate as a decimal (0.09 = 9%). If omitted it is built from CAPM inputs below.",
    )
    terminal_growth: Optional[float] = Field(
        None, ge=0.0, le=0.05, description="Perpetual growth after the forecast, decimal. Default 0.025. Must be well below WACC."
    )
    revenue_growth_start: Optional[float] = Field(
        None, ge=-0.5, le=1.0, description="Year-1 revenue growth (decimal). Default: the company's historical CAGR, capped at 25%."
    )
    fcff_margin_target: Optional[float] = Field(
        None, ge=-0.5, le=0.8, description="Free cash flow margin reached in the final year. Default: median of the company's history."
    )
    risk_free_rate: Optional[float] = Field(
        None, ge=0.0, le=0.30,
        description="Risk-free rate in the SAME currency as the company's cash flows. Leave unset: it is taken from a maintained table by currency.",
    )
    equity_risk_premium: Optional[float] = Field(None, ge=0.0, le=0.15, description="Equity risk premium. Leave unset: it is taken from a maintained table by country.")
    beta: Optional[float] = Field(None, ge=0.0, le=3.0, description="Equity beta. Leave unset: it is estimated from price history against the local index.")
    deduct_sbc: bool = Field(True, description="Treat stock-based compensation as a cash-like cost (conservative).")


class PeerRequest(RatiosRequest):
    """Arguments for compute_peer_valuation."""

    peers: list[str] = Field(
        ..., min_length=1, max_length=10,
        description="3-10 comparable listed companies' tickers (similar business model, growth, margins, size and geography).",
    )

    @field_validator("peers")
    @classmethod
    def _clean_peers(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(normalize_ticker(t) for t in v))


# ----------------------------- period rows -------------------------------- #
class _PeriodBase(BaseModel):
    model_config = ConfigDict(extra="ignore")
    period_end: date = Field(..., description="Fiscal period end date.")


class IncomeStatementPeriod(_PeriodBase):
    revenue: Optional[float] = _f("Total revenue.")
    cost_of_revenue: Optional[float] = _f("Cost of revenue (COGS).")
    gross_profit: Optional[float] = _f("Revenue minus cost of revenue.")
    r_and_d: Optional[float] = _f("Research and development expense.")
    sg_and_a: Optional[float] = _f("Selling, general and administrative expense.")
    operating_expense: Optional[float] = _f("Total operating expenses.")
    operating_income: Optional[float] = _f("Operating income (EBIT before non-operating items).")
    ebit: Optional[float] = _f("Earnings before interest and taxes.")
    ebitda: Optional[float] = _f("Earnings before interest, taxes, depreciation and amortization.")
    interest_expense: Optional[float] = _f("Interest expense.")
    pretax_income: Optional[float] = _f("Income before taxes.")
    tax_provision: Optional[float] = _f("Income tax expense (negative = tax benefit).")
    net_income: Optional[float] = _f("Net income attributable to common shareholders.")
    eps_basic: Optional[float] = _f("Basic earnings per share, in currency units.")
    eps_diluted: Optional[float] = _f("Diluted earnings per share, in currency units.")
    shares_basic: Optional[float] = _f("Weighted-average basic shares outstanding.")
    shares_diluted: Optional[float] = _f("Weighted-average diluted shares outstanding.")
    # derived
    gross_margin: Optional[float] = _f("Derived: gross_profit / revenue (ratio, 0.25 = 25%).")
    operating_margin: Optional[float] = _f("Derived: operating_income / revenue (ratio).")
    net_margin: Optional[float] = _f("Derived: net_income / revenue (ratio).")
    revenue_growth_yoy: Optional[float] = _f("Derived: revenue growth vs. prior comparable period (ratio).")


class BalanceSheetPeriod(_PeriodBase):
    total_assets: Optional[float] = _f("Total assets.")
    current_assets: Optional[float] = _f("Total current assets.")
    cash_and_equivalents: Optional[float] = _f("Cash and cash equivalents only.")
    cash_and_short_term_investments: Optional[float] = _f("Cash, equivalents and short-term investments / marketable securities.")
    accounts_receivable: Optional[float] = _f("Accounts receivable, net.")
    inventory: Optional[float] = _f(
        "Inventory. Companies that stop reporting it separately (e.g. Alphabet after 2022) fold it into other current assets."
    )
    total_liabilities: Optional[float] = _f("Total liabilities, net of minority interest.")
    current_liabilities: Optional[float] = _f("Total current liabilities.")
    current_debt: Optional[float] = _f("Current portion of debt. Absent usually means the company had none at that date.")
    long_term_debt: Optional[float] = _f("Long-term debt, excluding the current portion.")
    total_debt: Optional[float] = _f("Total debt including lease obligations.")
    stockholders_equity: Optional[float] = _f("Stockholders' equity, excluding minority interest.")
    retained_earnings: Optional[float] = _f("Retained earnings (accumulated deficit if negative).")
    working_capital: Optional[float] = _f("Current assets minus current liabilities, as reported by the source.")
    shares_outstanding: Optional[float] = _f("Ordinary shares outstanding.")
    # derived
    net_debt: Optional[float] = _f(
        "Derived: total_debt (incl. leases) minus cash_and_short_term_investments, falling back to "
        "cash_and_equivalents. Negative = net cash."
    )
    current_ratio: Optional[float] = _f("Derived: current_assets / current_liabilities.")
    debt_to_equity: Optional[float] = _f("Derived: total_debt / stockholders_equity.")


class CashFlowPeriod(_PeriodBase):
    operating_cash_flow: Optional[float] = _f("Cash flow from operating activities.")
    investing_cash_flow: Optional[float] = _f("Cash flow from investing activities.")
    financing_cash_flow: Optional[float] = _f("Cash flow from financing activities.")
    capital_expenditure: Optional[float] = _f("Capital expenditure. Negative number = cash outflow.")
    free_cash_flow: Optional[float] = _f("Operating cash flow + capital expenditure.")
    depreciation_amortization: Optional[float] = _f("Depreciation and amortization (non-cash add-back).")
    stock_based_compensation: Optional[float] = _f("Stock-based compensation (non-cash add-back).")
    change_in_working_capital: Optional[float] = _f("Change in working capital (negative = cash used).")
    share_repurchases: Optional[float] = _f("Share buybacks. Negative number = cash outflow. Absent usually means none.")
    dividends_paid: Optional[float] = _f("Cash dividends paid. Negative number = cash outflow. Absent usually means none.")
    debt_issued: Optional[float] = _f("Proceeds from debt issuance. Absent usually means none.")
    debt_repaid: Optional[float] = _f("Debt repayments (negative = outflow). Absent usually means none.")
    # derived
    fcf_growth_yoy: Optional[float] = _f("Derived: FCF growth vs. prior period; null if prior-period FCF <= 0.")


# ----------------------------- responses ---------------------------------- #
class _StatementMeta(BaseModel):
    ticker: str
    period: Literal["annual", "quarterly"]
    currency: Optional[str] = Field(None, description="Reporting currency, e.g. 'USD'.")
    as_of: str = Field(..., description="UTC timestamp of the data fetch.")
    missing_required: list[str] = Field(
        default_factory=list,
        description="Key fields not reported at all (common for banks/insurers/REITs); treat analysis with care.",
    )
    notes: str = NOTE
    company_note: Optional[str] = None


class IncomeStatementResponse(_StatementMeta):
    periods: list[IncomeStatementPeriod]


class BalanceSheetResponse(_StatementMeta):
    periods: list[BalanceSheetPeriod]


class CashFlowResponse(_StatementMeta):
    periods: list[CashFlowPeriod]


# ----------------------------- conversion --------------------------------- #
def df_to_response(df: pd.DataFrame, response_cls: type[_StatementMeta]) -> _StatementMeta:
    """Convert a normalized statement DataFrame into a validated response model."""
    periods = [
        {"period_end": idx.date(), **{k: (None if pd.isna(v) else float(v)) for k, v in row.items()}}
        for idx, row in df.iterrows()
    ]
    a = df.attrs
    return response_cls(
        ticker=a["ticker"],
        period=a["period"],
        currency=a.get("currency"),
        as_of=a["fetched_at"],
        missing_required=a.get("missing_required", []),
        periods=periods,
    )

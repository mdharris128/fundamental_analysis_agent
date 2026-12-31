"""compute_ratios: valuation, profitability, health, growth and cash-quality ratios.

All math is deterministic code over the normalized statements + market data.
Design rules:
  * A ratio that can't be computed is null and gets a reason in `not_computed`
    (e.g. negative_earnings, inputs_not_reported: dividends_paid). Never a guess, never zero.
  * Price-based ratios use TTM earnings by default (the last 4 quarters), because a fiscal
    year can end 9+ months ago. Falls back to the last fiscal year with a warning.
  * If the quote and statement currencies differ, price and market cap are converted at today's rate (P/E then uses
    market cap / net income). Without a rate, price-based ratios are skipped.
  * Ratios are decimals (0.25 = 25%); multiples are in x.
"""
from __future__ import annotations

import functools

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from . import quality
from . import statements as st
from .fx import get_fx_rate
from .market import MarketData, get_market_data
from .sector import FINANCIAL_NOTE, NOT_MEANINGFUL, company_type

logger = logging.getLogger(__name__)

Basis = Literal["ttm", "fiscal_year"]
NULL_NOTE = "Null = not computable; see `not_computed` for the reason."
NOTES = (
    "Ratios are decimals (0.25 = 25%); multiples are in x. Null means not computable, never zero. "
    "Valuation/profitability/health use `basis_used`; growth always uses fiscal years. "
    "Enterprise value = market cap + net debt (incl. leases); minority interest and preferred stock are not "
    "available from this data source and are not included. ROIC is an approximation."
)
STALE_FISCAL_DAYS = 270

FLOW_FIELDS = [
    "revenue", "gross_profit", "operating_income", "ebit", "ebitda", "interest_expense", "pretax_income",
    "tax_provision", "net_income", "eps_diluted", "operating_cash_flow", "capital_expenditure",
    "free_cash_flow", "depreciation_amortization", "stock_based_compensation", "dividends_paid",
    "share_repurchases",
]


def _r(description: str) -> Any:
    return Field(None, description=f"{description} {NULL_NOTE}")


# ----------------------------- models -------------------------------------- #
class ValuationRatios(BaseModel):
    pe: Optional[float] = _r("Price / diluted EPS (x).")
    earnings_yield: Optional[float] = _r("Diluted EPS / price (ratio). Inverse of P/E; can be negative.")
    price_to_book: Optional[float] = _r("Market cap / stockholders' equity (x).")
    price_to_sales: Optional[float] = _r("Market cap / revenue (x).")
    ev_to_sales: Optional[float] = _r("Enterprise value / revenue (x).")
    ev_to_ebitda: Optional[float] = _r("Enterprise value / EBITDA (x).")
    fcf_yield: Optional[float] = _r("Free cash flow / market cap (ratio).")
    dividend_yield: Optional[float] = _r("Cash dividends paid / market cap (ratio). Null if dividends aren't reported.")


class ProfitabilityRatios(BaseModel):
    gross_margin: Optional[float] = _r("Gross profit / revenue.")
    operating_margin: Optional[float] = _r("Operating income / revenue.")
    ebitda_margin: Optional[float] = _r("EBITDA / revenue.")
    net_margin: Optional[float] = _r("Net income / revenue.")
    fcf_margin: Optional[float] = _r("Free cash flow / revenue.")
    roe: Optional[float] = _r("Net income / average stockholders' equity (ending equity if no prior balance sheet).")
    roa: Optional[float] = _r("Net income / average total assets (ending assets if no prior balance sheet).")
    roic: Optional[float] = _r(
        "Approximate: operating income x (1 - tax rate) / average (debt + equity - cash & short-term investments)."
    )


class HealthRatios(BaseModel):
    debt_to_equity: Optional[float] = _r("Total debt (incl. leases) / stockholders' equity (x).")
    net_debt_to_ebitda: Optional[float] = _r("Net debt / EBITDA (x). Negative = net cash.")
    interest_coverage: Optional[float] = _r("EBIT / interest expense (x).")
    current_ratio: Optional[float] = _r("Current assets / current liabilities (x).")
    quick_ratio: Optional[float] = _r("(Cash & short-term investments + receivables) / current liabilities (x). Excludes inventory.")


class GrowthRatios(BaseModel):
    revenue_growth_yoy: Optional[float] = _r("Latest fiscal year revenue growth vs. prior year.")
    net_income_growth_yoy: Optional[float] = _r("Latest fiscal year net income growth; null if the prior year was <= 0.")
    eps_diluted_growth_yoy: Optional[float] = _r("Latest fiscal year diluted EPS growth; null if the prior year was <= 0.")
    fcf_growth_yoy: Optional[float] = _r("Latest fiscal year free cash flow growth; null if the prior year was <= 0.")
    revenue_cagr: Optional[float] = _r("Compound annual revenue growth over `cagr_years`.")
    net_income_cagr: Optional[float] = _r("Compound annual net income growth over `cagr_years`; null if either end is <= 0.")
    cagr_years: Optional[int] = _r("Number of years spanned by the CAGR figures.")


class CashQualityRatios(BaseModel):
    cash_conversion: Optional[float] = _r("Operating cash flow / net income (x). Null if net income <= 0.")
    capex_to_revenue: Optional[float] = _r("Capital expenditure (absolute) / revenue.")
    sbc_to_revenue: Optional[float] = _r("Stock-based compensation / revenue.")


class MarketSummary(BaseModel):
    price: Optional[float] = None
    currency: Optional[str] = None
    market_cap: Optional[float] = None
    fx_rate: Optional[float] = Field(None, description="Statement-currency units per unit of `currency`, if they differ. Money here is in `currency`.")
    net_debt: Optional[float] = Field(None, description="Total debt (incl. leases) - cash & short-term investments. Negative = net cash.")
    enterprise_value: Optional[float] = Field(None, description="Market cap + net debt.")


class DataQualitySummary(BaseModel):
    passed: bool
    warnings: list[str]


class RatioReport(BaseModel):
    ticker: str
    basis_requested: Basis
    basis_used: Basis
    flow_period_end: date = Field(..., description="Last date covered by the income/cash-flow figures.")
    balance_sheet_date: date = Field(..., description="Date of the balance sheet used.")
    currency: Optional[str] = Field(None, description="Statement reporting currency.")
    as_of: str
    market: MarketSummary
    valuation: ValuationRatios
    profitability: ProfitabilityRatios
    health: HealthRatios
    growth: GrowthRatios
    cash_quality: CashQualityRatios
    not_computed: dict[str, str] = Field(default_factory=dict, description="ratio name -> why it is null.")
    warnings: list[str] = Field(default_factory=list)
    data_quality: Optional[DataQualitySummary] = None
    notes: str = NOTES


# ----------------------------- helpers ------------------------------------- #
def _num(d: Optional[dict], key: str) -> Optional[float]:
    if not d:
        return None
    v = d.get(key)
    return None if v is None or pd.isna(v) else float(v)


def _first(*vals: Optional[float]) -> Optional[float]:
    return next((v for v in vals if v is not None), None)


class _Calc:
    """Safe division that records why a ratio is null."""

    def __init__(self) -> None:
        self.reasons: dict[str, str] = {}

    def skip(self, name: str, reason: str) -> None:
        self.reasons[name] = reason

    def div(self, name: str, num: Optional[float], den: Optional[float], num_label: str, den_label: str,
            den_pos: Optional[str] = None) -> Optional[float]:
        missing = [lbl for lbl, v in ((num_label, num), (den_label, den)) if v is None]
        if missing:
            self.skip(name, "inputs_not_reported: " + ", ".join(missing))
            return None
        if den_pos and den <= 0:  # type: ignore[operator]
            self.skip(name, den_pos)
            return None
        if den == 0:
            self.skip(name, "zero_denominator")
            return None
        return round(num / den, 4)  # type: ignore[operator]

    def growth(self, name: str, new: Optional[float], old: Optional[float], label: str) -> Optional[float]:
        if new is None or old is None:
            self.skip(name, f"inputs_not_reported: {label}")
            return None
        if old <= 0:
            self.skip(name, "non_positive_base")
            return None
        return round(new / old - 1, 4)


@dataclass
class Inputs:
    basis: str
    flow_end: date
    bal_end: date
    flows: dict
    bal: dict
    bal_prior: Optional[dict]


def _fiscal_inputs(inc: pd.DataFrame, bs: pd.DataFrame, cf: pd.DataFrame) -> Inputs:
    return Inputs(
        "fiscal_year", inc.index[0].date(), bs.index[0].date(),
        {**inc.iloc[0].to_dict(), **cf.iloc[0].to_dict()},
        bs.iloc[0].to_dict(), bs.iloc[1].to_dict() if len(bs) > 1 else None,
    )


def _ttm_inputs(inc: pd.DataFrame, bs: pd.DataFrame, cf: pd.DataFrame) -> tuple[Optional[Inputs], str]:
    """Sum the latest 4 quarters of flow items; use the latest quarter's balance sheet."""
    if min(len(inc), len(cf)) < 4 or len(bs) < 1:
        return None, "fewer than 4 quarters of income/cash-flow data"
    span = (inc.index[0] - inc.index[3]).days
    if not 240 <= span <= 300:
        return None, f"latest 4 quarters are not consecutive (span {span} days)"
    flows: dict[str, float] = {}
    for df in (inc, cf):
        for col in FLOW_FIELDS:
            if col in df.columns:
                flows[col] = df[col].iloc[:4].sum(min_count=4)  # NaN if any quarter is missing
    prior = bs.iloc[4].to_dict() if len(bs) > 4 else None  # same quarter, one year earlier
    return Inputs("ttm", inc.index[0].date(), bs.index[0].date(), flows, bs.iloc[0].to_dict(), prior), ""


def _fill_ebitda(inputs: Inputs) -> bool:
    """Yahoo stopped sending EBITDA (December 2026): rebuild it as EBIT + depreciation & amortization."""
    f = inputs.flows
    ebit, da = f.get("ebit"), f.get("depreciation_amortization")
    if pd.notna(f.get("ebitda")) or pd.isna(ebit) or pd.isna(da):
        return False
    f["ebitda"] = ebit + da
    return True


def _invested_capital(get) -> Optional[float]:
    debt, equity = get("total_debt"), get("stockholders_equity")
    cash = _first(get("cash_and_short_term_investments"), get("cash_and_equivalents"))
    return None if debt is None or equity is None or cash is None else debt + equity - cash


def _compute(inp: Inputs, price: Optional[float], mcap: Optional[float], block: Optional[str], per_share_is_comparable: bool = True):
    c = _Calc()
    f = lambda k: _num(inp.flows, k)          # noqa: E731
    b = lambda k: _num(inp.bal, k)            # noqa: E731
    bp = lambda k: _num(inp.bal_prior, k)     # noqa: E731
    notes: list[str] = []

    revenue, ebitda, ni, eps = f("revenue"), f("ebitda"), f("net_income"), f("eps_diluted")
    div = f("dividends_paid")
    div = abs(div) if div is not None else None
    equity, net_debt = b("stockholders_equity"), b("net_debt")
    pos_rev = "non_positive_revenue"

    # ---- valuation ----
    v: dict[str, Optional[float]] = {}
    names = ["pe", "earnings_yield", "price_to_book", "price_to_sales", "ev_to_sales", "ev_to_ebitda",
             "fcf_yield", "dividend_yield"]
    ev: Optional[float] = None
    if block:
        for n in names:
            c.skip(n, block)
    else:
        if per_share_is_comparable:
            v["pe"] = c.div("pe", price, eps, "price", "eps_diluted", "negative_earnings")
            v["earnings_yield"] = c.div("earnings_yield", eps, price, "eps_diluted", "price")
        else:       # an ADR may stand for several ordinary shares, so use whole-company figures instead of EPS
            v["pe"] = c.div("pe", mcap, ni, "market_cap", "net_income", "negative_earnings")
            v["earnings_yield"] = c.div("earnings_yield", ni, mcap, "net_income", "market_cap")
        if mcap is None:
            for n in names[2:]:
                c.skip(n, "inputs_not_reported: market_cap")
        else:
            v["price_to_book"] = c.div("price_to_book", mcap, equity, "market_cap", "stockholders_equity", "negative_equity")
            v["price_to_sales"] = c.div("price_to_sales", mcap, revenue, "market_cap", "revenue", pos_rev)
            v["fcf_yield"] = c.div("fcf_yield", f("free_cash_flow"), mcap, "free_cash_flow", "market_cap")
            v["dividend_yield"] = c.div("dividend_yield", div, mcap, "dividends_paid", "market_cap")
            if net_debt is None:
                c.skip("ev_to_sales", "inputs_not_reported: net_debt")
                c.skip("ev_to_ebitda", "inputs_not_reported: net_debt")
            else:
                ev = mcap + net_debt
                v["ev_to_sales"] = c.div("ev_to_sales", ev, revenue, "enterprise_value", "revenue", pos_rev)
                v["ev_to_ebitda"] = c.div("ev_to_ebitda", ev, ebitda, "enterprise_value", "ebitda", "negative_ebitda")

    # ---- profitability ----
    ending_used = False

    def avg(latest: Optional[float], prior: Optional[float]) -> Optional[float]:
        nonlocal ending_used
        if latest is None:
            return None
        if prior is None:
            ending_used = True
            return latest
        return (latest + prior) / 2

    p: dict[str, Optional[float]] = {}
    for name, num, label in [("gross_margin", f("gross_profit"), "gross_profit"),
                             ("operating_margin", f("operating_income"), "operating_income"),
                             ("ebitda_margin", ebitda, "ebitda"), ("net_margin", ni, "net_income"),
                             ("fcf_margin", f("free_cash_flow"), "free_cash_flow")]:
        p[name] = c.div(name, num, revenue, label, "revenue", pos_rev)
    p["roe"] = c.div("roe", ni, avg(equity, bp("stockholders_equity")), "net_income", "stockholders_equity", "negative_equity")
    p["roa"] = c.div("roa", ni, avg(b("total_assets"), bp("total_assets")), "net_income", "total_assets", "non_positive_assets")

    opinc, tax, pretax = f("operating_income"), f("tax_provision"), f("pretax_income")
    if opinc is None:
        c.skip("roic", "inputs_not_reported: operating_income")
    elif tax is None or pretax is None:
        c.skip("roic", "inputs_not_reported: " + ", ".join(n for n, x in (("tax_provision", tax), ("pretax_income", pretax)) if x is None))
    elif pretax <= 0:
        c.skip("roic", "non_positive_pretax_income")
    else:
        rate = min(max(tax / pretax, 0.0), 0.5)
        p["roic"] = c.div("roic", opinc * (1 - rate), avg(_invested_capital(b), _invested_capital(bp)),
                          "invested_capital_inputs", "invested_capital", "non_positive_invested_capital")
    if ending_used:
        notes.append("ROE/ROA/ROIC use ending balances because a year-ago balance sheet was not available.")

    # ---- health ----
    h: dict[str, Optional[float]] = {}
    h["debt_to_equity"] = c.div("debt_to_equity", b("total_debt"), equity, "total_debt", "stockholders_equity", "negative_equity")
    h["net_debt_to_ebitda"] = c.div("net_debt_to_ebitda", net_debt, ebitda, "net_debt", "ebitda", "negative_ebitda")
    interest = f("interest_expense")
    h["interest_coverage"] = c.div("interest_coverage", f("ebit"), abs(interest) if interest is not None else None,
                                   "ebit", "interest_expense", "no_interest_expense")
    cl = b("current_liabilities")
    h["current_ratio"] = c.div("current_ratio", b("current_assets"), cl, "current_assets", "current_liabilities",
                               "non_positive_current_liabilities")
    cash_sti, ar = _first(b("cash_and_short_term_investments"), b("cash_and_equivalents")), b("accounts_receivable")
    if cash_sti is None or ar is None:
        c.skip("quick_ratio", "inputs_not_reported: " + ", ".join(
            n for n, x in (("cash_and_equivalents", cash_sti), ("accounts_receivable", ar)) if x is None))
    else:
        h["quick_ratio"] = c.div("quick_ratio", cash_sti + ar, cl, "quick_assets", "current_liabilities",
                                 "non_positive_current_liabilities")

    # ---- cash quality ----
    capex = f("capital_expenditure")
    q = {
        "cash_conversion": c.div("cash_conversion", f("operating_cash_flow"), ni, "operating_cash_flow", "net_income", "non_positive_earnings"),
        "capex_to_revenue": c.div("capex_to_revenue", abs(capex) if capex is not None else None, revenue, "capital_expenditure", "revenue", pos_rev),
        "sbc_to_revenue": c.div("sbc_to_revenue", f("stock_based_compensation"), revenue, "stock_based_compensation", "revenue", pos_rev),
    }
    return v, p, h, q, c, ev, net_debt, notes


def _growth(inc: pd.DataFrame, cf: pd.DataFrame, c: _Calc) -> dict:
    g: dict[str, Any] = {}
    n = len(inc)
    col = lambda df, k, i: _num(df.iloc[i].to_dict(), k) if k in df.columns and len(df) > i else None  # noqa: E731
    g["revenue_growth_yoy"] = c.growth("revenue_growth_yoy", col(inc, "revenue", 0), col(inc, "revenue", 1), "revenue")
    g["net_income_growth_yoy"] = c.growth("net_income_growth_yoy", col(inc, "net_income", 0), col(inc, "net_income", 1), "net_income")
    g["eps_diluted_growth_yoy"] = c.growth("eps_diluted_growth_yoy", col(inc, "eps_diluted", 0), col(inc, "eps_diluted", 1), "eps_diluted")
    g["fcf_growth_yoy"] = c.growth("fcf_growth_yoy", col(cf, "free_cash_flow", 0), col(cf, "free_cash_flow", 1), "free_cash_flow")
    g["revenue_cagr"] = g["net_income_cagr"] = g["cagr_years"] = None
    if n < 2:
        c.skip("revenue_cagr", "insufficient_history")
        c.skip("net_income_cagr", "insufficient_history")
        return g
    years = max(1, round((inc.index[0] - inc.index[-1]).days / 365.25))
    g["cagr_years"] = years
    for name, key in (("revenue_cagr", "revenue"), ("net_income_cagr", "net_income")):
        new, old = col(inc, key, 0), col(inc, key, n - 1)
        if new is None or old is None:
            c.skip(name, f"inputs_not_reported: {key}")
        elif new <= 0 or old <= 0:
            c.skip(name, "non_positive_endpoint")
        else:
            g[name] = round((new / old) ** (1 / years) - 1, 4)
    return g


@dataclass
class Loaded:
    """Statement data prepared for ratio / valuation work."""
    inputs: Inputs
    inc_a: pd.DataFrame
    bs_a: pd.DataFrame
    cf_a: pd.DataFrame
    currency: Optional[str]
    warnings: list


def load_inputs(ticker: str, basis: Basis = "ttm") -> Loaded:
    """Fetch annual statements (always) and build TTM inputs (or fiscal-year inputs as a fallback)."""
    if basis not in ("ttm", "fiscal_year"):
        raise ValueError("basis must be 'ttm' or 'fiscal_year'")
    ticker = st.normalize_ticker(ticker)
    warnings: list[str] = []
    inc_a = st.get_income_statement(ticker, "annual", 4)
    bs_a = st.get_balance_sheet(ticker, "annual", 4)
    cf_a = st.get_cash_flow(ticker, "annual", 4)

    inputs: Optional[Inputs] = None
    if basis == "ttm":
        try:
            inputs, why = _ttm_inputs(
                st.get_income_statement(ticker, "quarterly", 8),
                st.get_balance_sheet(ticker, "quarterly", 8),
                st.get_cash_flow(ticker, "quarterly", 8),
            )
        except st.FinancialDataError as exc:
            inputs, why = None, f"quarterly data unavailable ({exc})"
        if inputs is None:
            warnings.append(f"ttm_unavailable: {why}; fell back to the last fiscal year.")
    if inputs is None:
        inputs = _fiscal_inputs(inc_a, bs_a, cf_a)
    if _fill_ebitda(inputs):
        warnings.append("ebitda_derived: EBITDA was not reported, so EBIT + depreciation and amortization was used.")
    return Loaded(inputs, inc_a, bs_a, cf_a, inc_a.attrs.get("currency"), warnings)


# ----------------------------- public API ---------------------------------- #
def _guard_financials(compute):
    """For banks and insurers, blank the measures that don't apply, whatever the data source reports."""
    @functools.wraps(compute)
    def wrapper(ticker, *args, **kwargs):
        report = compute(ticker, *args, **kwargs)
        if company_type(ticker)[0] not in ("bank", "insurer"):
            return report
        for _, section in report:
            if isinstance(section, BaseModel):
                for name in NOT_MEANINGFUL:
                    if name in type(section).model_fields:
                        setattr(section, name, None)
                        report.not_computed[name] = "not_meaningful_for_bank_or_insurer"
        report.warnings.append(FINANCIAL_NOTE)
        return report
    return wrapper


@_guard_financials
def compute_ratios(ticker: str, basis: Basis = "ttm") -> RatioReport:
    """Compute a full ratio report for a ticker.

    basis="ttm" (default) uses the last four quarters; falls back to the last fiscal year
    (with a warning) when quarterly data is unavailable.
    """
    if basis not in ("ttm", "fiscal_year"):
        raise ValueError("basis must be 'ttm' or 'fiscal_year'")
    ticker = st.normalize_ticker(ticker)
    loaded = load_inputs(ticker, basis)
    inc_a, bs_a, cf_a, currency, inputs = loaded.inc_a, loaded.bs_a, loaded.cf_a, loaded.currency, loaded.inputs
    warnings: list[str] = list(loaded.warnings)

    # market data + currency guard
    market: Optional[MarketData] = None
    try:
        market = get_market_data(ticker)
    except st.FinancialDataError as exc:
        warnings.append(f"no_market_data: {exc}")
    block: Optional[str] = None
    rate = 1.0                      # statement-currency units per quote-currency unit
    if market is None:
        block = "no_market_data"
    elif currency and market.currency and currency != market.currency:
        fx = get_fx_rate(market.currency, currency)
        if fx is None:
            block = f"currency_mismatch: price in {market.currency}, statements in {currency}"
            warnings.append(block + " (no exchange rate available, so price-based ratios were skipped).")
        else:
            rate = fx
            warnings.append(f"fx_converted: price in {market.currency}, statements in {currency}; converted at "
                            f"{rate:.4f} {currency} per {market.currency} (today's rate).")
    elif not currency:
        warnings.append("statement_currency_unknown: could not confirm that price and statements share a currency.")

    if inputs.basis == "fiscal_year":
        age = (quality._now() - pd.Timestamp(inputs.flow_end)).days
        if age > STALE_FISCAL_DAYS:
            warnings.append(f"stale_fiscal_year: income/cash-flow figures end {inputs.flow_end} ({age} days ago) "
                            "but the price is current; price-based ratios mix current price with older earnings.")

    price = market.price if market else None
    mcap = market.market_cap if market else None
    converted = rate != 1.0
    v, p, h, q, c, ev, net_debt, notes = _compute(
        inputs, price * rate if price is not None else None, mcap * rate if mcap is not None else None, block,
        per_share_is_comparable=not converted)
    if converted:           # report market-side money in the quote currency, like price and market cap
        ev, net_debt = (x / rate if x is not None else None for x in (ev, net_debt))
    g = _growth(inc_a, cf_a, c)

    # shares sanity check (multi-class / ADR mismatches)
    shares_stmt = _num(inputs.bal, "shares_outstanding")
    if market and mcap and shares_stmt and market.price > 0:
        ratio = (mcap / market.price) / shares_stmt
        per_adr = round(1 / ratio) if ratio > 0 else 0
        if converted and per_adr >= 2 and abs(1 / ratio - per_adr) <= 0.05 * per_adr:
            warnings.append(f"adr_ratio: one quoted share stands for about {per_adr} ordinary shares. Market cap and the "
                            "ratios built on it already allow for this, so they are reliable in this respect.")
        elif not 0.8 <= ratio <= 1.25:
            warnings.append(f"shares_mismatch: market_cap/price implies {ratio:.2f}x the reported shares outstanding "
                            "(multi-class shares or ADR ratio?); market-cap-based ratios may be unreliable.")
    warnings += notes

    dq: Optional[DataQualitySummary] = None
    try:
        rep = quality.get_data_quality_report(ticker, "annual", 4)
        dq = DataQualitySummary(passed=rep.passed, warnings=rep.warnings)
    except Exception as exc:  # the quality summary is optional context
        logger.warning("%s: quality report unavailable (%s)", ticker, exc)

    return RatioReport(
        ticker=ticker, basis_requested=basis, basis_used=inputs.basis,  # type: ignore[arg-type]
        flow_period_end=inputs.flow_end, balance_sheet_date=inputs.bal_end, currency=currency,
        as_of=pd.Timestamp.now(tz="UTC").isoformat(),
        market=MarketSummary(price=price, currency=market.currency if market else None, market_cap=mcap, fx_rate=rate if converted else None,
                             net_debt=net_debt, enterprise_value=ev),
        valuation=ValuationRatios(**v), profitability=ProfitabilityRatios(**p), health=HealthRatios(**h),
        growth=GrowthRatios(**g), cash_quality=CashQualityRatios(**q),
        not_computed=c.reasons, warnings=warnings, data_quality=dq,
    )

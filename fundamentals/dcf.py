"""Scenario DCF (FCFF): explicit assumptions in, per-share values out. All math is code.

Method
  * FCFF = operating cash flow + after-tax interest + capex (capex is negative) - stock-based comp (optional).
  * Revenue growth fades linearly from `revenue_growth_start` (year 1) to `terminal_growth` (final year).
  * FCFF margin moves linearly from the current margin to `fcff_margin_target` (final year).
  * Terminal value = Gordon growth on the year-after-final cash flow; end-of-year discounting.
  * Enterprise value - net debt (incl. leases) = equity value; / shares = value per share.
  * Bear / base / bull differ in growth, target margin and terminal growth (same WACC; see the
    sensitivity table for WACC). Defaults are derived from the company's own history, and every
    assumption is returned in the report so it is auditable.

This is scenario analysis, not a forecast. The valuation is only as good as the assumptions; WACC
inputs fall back to generic defaults unless supplied, and the report says so.
"""
from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from datetime import date
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from . import market_assumptions as ma
from . import statements as st
from .beta import estimate_beta
from .market import get_market_data
from .profile import get_company_profile
from .fx import get_fx_rate
from .ratios import Basis, load_inputs, _num
from .sector import company_type

logger = logging.getLogger(__name__)


class ValuationError(Exception):
    """The valuation can't be produced sensibly (e.g. negative historical cash flows)."""


# ----------------------------- defaults (all surfaced in the report) -------- #
DEFAULT_RISK_FREE = 0.04
DEFAULT_ERP = 0.05
DEFAULT_BETA = 1.0
DEFAULT_TERMINAL_GROWTH = 0.025
DEFAULT_TAX = 0.25
SHORT_HORIZON, LONG_HORIZON = 5, 10      # long when growth has to fade down to terminal growth from above
DEFAULT_CREDIT_SPREAD = 0.02
GROWTH_CLAMP = (-0.10, 0.25)     # cap on the *derived* starting growth rate
MIN_SPREAD = 0.01                # WACC must exceed terminal growth by at least this
TV_SHARE_WARN = 0.80
MIN_BETA_R2 = 0.05               # below this the regression says nothing: use the default beta
WEAK_BETA_R2 = 0.10
SCENARIO_SHIFTS = {
    "bear": {"growth": -0.05, "margin_mult": 0.85, "margin_add": -0.02, "tg": -0.005},
    "bull": {"growth": +0.05, "margin_mult": 1.10, "margin_add": +0.02, "tg": +0.005},
}
WACC_DELTAS = (-0.02, -0.01, 0.0, 0.01, 0.02)
TG_DELTAS = (-0.01, -0.005, 0.0, 0.005, 0.01)


# ----------------------------- models -------------------------------------- #
class ScenarioAssumptions(BaseModel):
    revenue_growth_start: float = Field(..., description="Year-1 revenue growth; fades linearly to terminal_growth by the final year.")
    terminal_growth: float = Field(..., description="Perpetual growth after the forecast; also the final-year growth.")
    fcff_margin_start: float = Field(..., description="Year-1 FCFF / revenue.")
    fcff_margin_target: float = Field(..., description="FCFF / revenue reached in the final forecast year and held in the terminal value.")
    wacc: float = Field(..., description="Discount rate.")


class ProjectionYear(BaseModel):
    year: int
    revenue: float
    revenue_growth: float
    fcff_margin: float
    fcff: float
    discount_factor: float
    pv_fcff: float


class ScenarioResult(BaseModel):
    name: Literal["bear", "base", "bull"]
    assumptions: ScenarioAssumptions
    projection: list[ProjectionYear]
    pv_fcff: float
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    net_debt: float = Field(..., description="Subtracted from enterprise value; negative = net cash (added).")
    equity_value: float
    value_per_share: Optional[float] = Field(None, description="Equity value / shares, in the report's `currency`. Null if shares are unavailable.")
    upside_vs_price: Optional[float] = Field(None, description="value_per_share / current price - 1 (ratio). Null if currencies differ or no price.")
    terminal_value_share: Optional[float] = Field(None, description="Share of enterprise value coming from the terminal value. Null if EV <= 0.")
    implied_ev_to_ebitda: Optional[float] = Field(None, description="DCF enterprise value / TTM EBITDA, as a sanity check against peers. Null if EBITDA is not reported or <= 0.")


class WaccBreakdown(BaseModel):
    wacc: float
    source: Literal["override", "capm"]
    cost_of_equity: Optional[float] = None
    risk_free_rate: Optional[float] = None
    equity_risk_premium: Optional[float] = None
    beta: Optional[float] = None
    pre_tax_cost_of_debt: Optional[float] = None
    tax_rate: Optional[float] = None
    equity_weight: Optional[float] = None
    debt_weight: Optional[float] = None
    defaults_used: list[str] = Field(default_factory=list, description="Inputs that fell back to generic defaults instead of supplied/derived values.")
    inputs_origin: dict[str, str] = Field(default_factory=dict, description="Where the risk-free rate, equity risk premium and beta came from (override, table, regression or generic default).")
    stale_inputs: list[str] = Field(default_factory=list, description="Table inputs older than their freshness limit.")


class SensitivityTable(BaseModel):
    description: str = "Base-scenario value per share. Rows = WACC, columns = terminal growth. Null = invalid (WACC too close to growth)."
    rows_wacc: list[float]
    cols_terminal_growth: list[float]
    value_per_share: list[list[Optional[float]]]


class WaccPoint(BaseModel):
    wacc: float
    value_per_share: Optional[float] = Field(None, description="Base-scenario value per share at this WACC (base terminal growth). Null if invalid.")
    upside_vs_price: Optional[float] = Field(None, description="value_per_share / price - 1. Null if currencies differ or no value.")


class ImpliedInput(BaseModel):
    """What the current price implies for one DCF input, holding every other base-case assumption fixed."""

    name: Literal["wacc", "revenue_growth_start"]
    model_value: float = Field(..., description="The base-case assumption.")
    implied_value: Optional[float] = Field(None, description="The value of this input at which the base DCF value per share equals the current price.")
    gap: Optional[float] = Field(None, description="implied_value - model_value (decimal; 0.02 = 2 points).")
    status: Literal["solved", "below_range", "above_range", "not_solved"] = Field(
        ..., description="'below_range'/'above_range': no value inside the search bounds reproduces the price (the implied value lies beyond that bound). 'not_solved': no reliable root.")
    search_bounds: list[float] = Field(..., description="[lower, upper] bounds searched.")


class ReverseDCF(BaseModel):
    price: float
    implied_wacc: ImpliedInput = Field(..., description="The discount rate that makes the base DCF equal the price. Higher than ours means the price is below our DCF value.")
    implied_growth: ImpliedInput = Field(..., description="The year-1 revenue growth (fading to terminal growth, at our WACC and margins) that makes the base DCF equal the price. Higher than ours means the price asks for more growth than we assumed.")
    note: str = ("Reverse DCF: what the current price implies, one input at a time, with every other base-case assumption held fixed. "
                 "It describes market expectations; it is not a valuation verdict.")


class DCFReport(BaseModel):
    ticker: str
    basis_used: Basis
    currency: Optional[str] = Field(None, description="Currency of every money figure in this report.")
    statement_currency: Optional[str] = Field(None, description="Currency of the statements and of the discount rate.")
    fx_rate: Optional[float] = Field(None, description="Statement-currency units per unit of `currency`, if converted.")
    as_of: str
    price: float
    shares_used: float
    shares_source: str
    base_revenue: float = Field(..., description="Revenue the projection starts from (TTM or last fiscal year).")
    flow_period_end: date
    horizon_years: int
    deduct_sbc: bool
    wacc: WaccBreakdown
    assumptions_origin: dict[str, str] = Field(..., description="For each base-case driver: 'derived' from history, 'override' supplied by the caller, or 'default'.")
    scenarios: dict[str, ScenarioResult]
    scenario_weights: dict[str, float]
    weighted_value_per_share: Optional[float] = None
    sensitivity: SensitivityTable
    wacc_sensitivity: list[WaccPoint] = Field(default_factory=list, description="How the base value and upside move with WACC (the sensitivity table's base-terminal-growth column).")
    reverse_dcf: Optional[ReverseDCF] = Field(None, description="What the price implies for WACC and year-1 growth. Null if the price is not comparable (currency mismatch) or no solution could be attempted.")
    warnings: list[str] = Field(default_factory=list)
    notes: str = (
        "Scenario analysis, not a forecast: values follow mechanically from the listed assumptions. "
        "Net debt includes lease liabilities (a slight double count for operating leases). Minority interest and "
        "preferred stock are not available from the data source. Per-share values use market cap / price as the share "
        "count (basic, not diluted). Not suitable for banks/insurers."
    )


# ----------------------------- pure math ------------------------------------ #
def _r0(x: float) -> float:
    return float(round(x))


def value_scenario(
    name: str, base_revenue: float, a: ScenarioAssumptions, years: int, net_debt: float,
    shares: Optional[float], price_for_upside: Optional[float], ebitda: Optional[float],
) -> ScenarioResult:
    """Value one scenario. Raises ValueError for invalid inputs (e.g. WACC <= terminal growth)."""
    if years < 2:
        raise ValueError("years must be >= 2")
    if a.wacc <= 0:
        raise ValueError("wacc must be positive")
    if a.wacc - a.terminal_growth < MIN_SPREAD:
        raise ValueError(f"wacc ({a.wacc:.2%}) must exceed terminal growth ({a.terminal_growth:.2%}) by at least {MIN_SPREAD:.0%}")

    rows: list[ProjectionYear] = []
    revenue, pv_sum, last_fcff, last_df = base_revenue, 0.0, 0.0, 1.0
    for t in range(1, years + 1):
        frac = (t - 1) / (years - 1)
        growth = a.revenue_growth_start + (a.terminal_growth - a.revenue_growth_start) * frac
        margin = a.fcff_margin_start + (a.fcff_margin_target - a.fcff_margin_start) * frac
        revenue *= 1 + growth
        fcff = revenue * margin
        df = 1 / (1 + a.wacc) ** t
        pv_sum += fcff * df
        last_fcff, last_df = fcff, df
        rows.append(ProjectionYear(year=t, revenue=_r0(revenue), revenue_growth=round(growth, 4), fcff_margin=round(margin, 4),
                                   fcff=_r0(fcff), discount_factor=round(df, 4), pv_fcff=_r0(fcff * df)))

    tv = last_fcff * (1 + a.terminal_growth) / (a.wacc - a.terminal_growth)
    pv_tv = tv * last_df
    ev = pv_sum + pv_tv
    equity = ev - net_debt
    vps = equity / shares if shares and shares > 0 else None
    return ScenarioResult(
        name=name, assumptions=a, projection=rows,  # type: ignore[arg-type]
        pv_fcff=_r0(pv_sum), terminal_value=_r0(tv), pv_terminal_value=_r0(pv_tv),
        enterprise_value=_r0(ev), net_debt=_r0(net_debt), equity_value=_r0(equity),
        value_per_share=round(vps, 2) if vps is not None else None,
        upside_vs_price=round(vps / price_for_upside - 1, 4) if vps is not None and price_for_upside else None,
        terminal_value_share=round(pv_tv / ev, 4) if ev > 0 else None,
        implied_ev_to_ebitda=round(ev / ebitda, 2) if ebitda and ebitda > 0 else None,
    )


def _raw_value_per_share(base_revenue: float, a: ScenarioAssumptions, years: int, net_debt: float, shares: float) -> float:
    """Unrounded value per share (same maths as value_scenario) for the reverse-DCF solver. Raises ValueError if invalid."""
    if a.wacc - a.terminal_growth < MIN_SPREAD:
        raise ValueError("wacc must exceed terminal growth by at least the minimum spread")
    revenue, pv_sum, last_fcff, last_df = base_revenue, 0.0, 0.0, 1.0
    for t in range(1, years + 1):
        frac = (t - 1) / (years - 1)
        revenue *= 1 + a.revenue_growth_start + (a.terminal_growth - a.revenue_growth_start) * frac
        last_fcff = revenue * (a.fcff_margin_start + (a.fcff_margin_target - a.fcff_margin_start) * frac)
        last_df = 1 / (1 + a.wacc) ** t
        pv_sum += last_fcff * last_df
    ev = pv_sum + last_fcff * (1 + a.terminal_growth) / (a.wacc - a.terminal_growth) * last_df
    return (ev - net_debt) / shares


def _solve(f, lo: float, hi: float, increasing: bool, tol: float = 1e-7) -> tuple[Optional[float], str]:
    """Bisection for f(x) = 0 on [lo, hi] for a monotonic f. Returns (root, status)."""
    flo, fhi = f(lo), f(hi)
    if increasing and flo > 0 or not increasing and flo < 0:
        return None, "below_range"          # even at the lower bound the sign is already past the root
    if increasing and fhi < 0 or not increasing and fhi > 0:
        return None, "above_range"
    a, b = lo, hi
    for _ in range(100):
        mid = (a + b) / 2
        fm = f(mid)
        if abs(fm) < tol or b - a < 1e-12:
            return mid, "solved" if abs(f(mid)) < 1e-3 else "not_solved"
        if (fm < 0) == increasing:
            a = mid
        else:
            b = mid
    mid = (a + b) / 2
    return mid, "solved" if abs(f(mid)) < 1e-3 else "not_solved"


def solve_reverse_dcf(base_revenue: float, base: ScenarioAssumptions, years: int, net_debt: float, shares: float, price: float) -> ReverseDCF:
    """Find the WACC, and separately the year-1 growth, at which the base-case DCF value per share equals `price`."""
    def f_wacc(w: float) -> float:
        return _raw_value_per_share(base_revenue, base.model_copy(update={"wacc": w}), years, net_debt, shares) - price

    def f_growth(g: float) -> float:
        return _raw_value_per_share(base_revenue, base.model_copy(update={"revenue_growth_start": g}), years, net_debt, shares) - price

    w_lo, w_hi = base.terminal_growth + MIN_SPREAD + 1e-9, 0.40   # float rounding can fall just short of the spread
    g_lo, g_hi = -0.50, 1.00
    w, w_status = _solve(f_wacc, w_lo, w_hi, increasing=False)      # a higher WACC means a lower value
    g, g_status = _solve(f_growth, g_lo, g_hi, increasing=True)     # more growth means a higher value
    return ReverseDCF(
        price=price,
        implied_wacc=ImpliedInput(name="wacc", model_value=base.wacc, implied_value=round(w, 4) if w is not None else None,
                                  gap=round(w - base.wacc, 4) if w is not None else None, status=w_status,  # type: ignore[arg-type]
                                  search_bounds=[round(w_lo, 4), w_hi]),
        implied_growth=ImpliedInput(name="revenue_growth_start", model_value=base.revenue_growth_start,
                                    implied_value=round(g, 4) if g is not None else None,
                                    gap=round(g - base.revenue_growth_start, 4) if g is not None else None, status=g_status,  # type: ignore[arg-type]
                                    search_bounds=[g_lo, g_hi]),
    )


def sensitivity_grid(base_revenue: float, a: ScenarioAssumptions, years: int, net_debt: float,
                     shares: Optional[float]) -> SensitivityTable:
    waccs = [round(a.wacc + d, 4) for d in WACC_DELTAS]
    tgs = [round(max(a.terminal_growth + d, 0.0), 4) for d in TG_DELTAS]
    grid: list[list[Optional[float]]] = []
    for w in waccs:
        row: list[Optional[float]] = []
        for g in tgs:
            try:
                r = value_scenario("base", base_revenue, a.model_copy(update={"wacc": w, "terminal_growth": g}),
                                   years, net_debt, shares, None, None)
                row.append(r.value_per_share)
            except ValueError:
                row.append(None)
        grid.append(row)
    return SensitivityTable(rows_wacc=waccs, cols_terminal_growth=tgs, value_per_share=grid)


# ----------------------------- inputs from statements ----------------------- #
def _tax_rate(tax: Optional[float], pretax: Optional[float], warn: set) -> float:
    if tax is not None and pretax is not None and pretax > 0:
        return min(max(tax / pretax, 0.0), 0.35)
    warn.add(f"tax_rate_default: effective tax rate unavailable; used {DEFAULT_TAX:.0%}.")
    return DEFAULT_TAX


def _fcff(d: dict, deduct_sbc: bool, warn: set) -> Optional[float]:
    g = lambda k: _num(d, k)  # noqa: E731
    cfo, capex = g("operating_cash_flow"), g("capital_expenditure")
    if cfo is None or capex is None:
        return None
    tax = _tax_rate(g("tax_provision"), g("pretax_income"), warn)
    interest = g("interest_expense")
    if interest is None:
        warn.add("interest_not_reported: after-tax interest was not added back to FCFF (FCFF may be understated).")
        interest = 0.0
    fcff = cfo + abs(interest) * (1 - tax) - abs(capex)
    if deduct_sbc:
        sbc = g("stock_based_compensation")
        if sbc is None:
            warn.add("sbc_not_reported: stock-based compensation was not deducted from FCFF.")
        else:
            fcff -= sbc
    return fcff


def _historical_margins(inc_a: pd.DataFrame, cf_a: pd.DataFrame, deduct_sbc: bool, warn: set) -> list[float]:
    out: list[float] = []
    for _, row in inc_a.join(cf_a, how="inner").iterrows():
        d = row.to_dict()
        rev, f = _num(d, "revenue"), _fcff(d, deduct_sbc, warn)
        if rev and rev > 0 and f is not None:
            out.append(f / rev)
    return out


def _starting_growth(inc_a: pd.DataFrame) -> Optional[float]:
    if "revenue" not in inc_a.columns:
        return None
    rev = inc_a["revenue"].dropna()
    if len(rev) >= 2 and rev.iloc[0] > 0 and rev.iloc[-1] > 0:
        years = max(1, round((rev.index[0] - rev.index[-1]).days / 365.25))
        return (rev.iloc[0] / rev.iloc[-1]) ** (1 / years) - 1
    return None


@dataclass
class WaccInputs:
    """CAPM inputs resolved from the caller, the market-assumptions table and a beta regression (None = use a generic default)."""
    rf: Optional[float] = None
    erp: Optional[float] = None
    beta: Optional[float] = None
    origin: dict = field(default_factory=dict)
    stale: list = field(default_factory=list)


def resolve_wacc_inputs(ticker: str, currency: Optional[str], country: Optional[str], rf: Optional[float],
                        erp: Optional[float], beta: Optional[float], warn: set) -> WaccInputs:
    """Caller value > maintained table (risk-free, ERP) or price-history regression (beta) > generic default.

    Raises ma.MarketAssumptionsError if the table file is broken.
    """
    out, now = WaccInputs(), ma.today()

    if rf is not None:
        out.rf, out.origin["risk_free_rate"] = rf, "override"
    elif (e := ma.risk_free_for(currency)) is not None:
        out.rf = round(e.rate, 4)
        out.origin["risk_free_rate"] = (f"table: {e.currency} 10-year government yield {e.govt_yield:.2%} less default spread "
                                        f"{e.default_spread:.2%} ({e.source}; as of {e.as_of})")
        if ma.is_stale(e.as_of, ma.RF_MAX_AGE_DAYS, now):
            out.stale.append("risk_free_rate")
            warn.add(f"risk_free_stale: the {e.currency} risk-free entry is dated {e.as_of} (older than {ma.RF_MAX_AGE_DAYS} days); "
                     "refresh it in market_assumptions.toml.")
    else:
        out.origin["risk_free_rate"] = f"default (generic): no table entry for currency '{currency}'"
        warn.add(f"risk_free_not_in_table: no risk-free entry for currency '{currency}' in market_assumptions.toml; used the generic default. "
                 "It must match the currency of the cash flows.")

    if erp is not None:
        out.erp, out.origin["equity_risk_premium"] = erp, "override"
    elif (x := ma.erp_for(country, currency)) is not None:
        out.erp = x.total
        out.origin["equity_risk_premium"] = f"table: {x.country} equity risk premium {x.total:.2%} ({x.source}; as of {x.as_of})"
        if ma.is_stale(x.as_of, ma.ERP_MAX_AGE_DAYS, now):
            out.stale.append("equity_risk_premium")
            warn.add(f"erp_stale: the {x.country} equity risk premium is dated {x.as_of} (older than {ma.ERP_MAX_AGE_DAYS} days); "
                     "refresh it in market_assumptions.toml.")
    else:
        out.origin["equity_risk_premium"] = f"default (generic): no table entry for country '{country}' or currency '{currency}'"
        warn.add(f"erp_not_in_table: no equity risk premium for country '{country}' / currency '{currency}' in market_assumptions.toml; "
                 "used the generic default.")

    if beta is not None:
        out.beta, out.origin["beta"] = beta, "override"
    else:
        est = estimate_beta(ticker)
        if est is None:
            out.origin["beta"] = "default (generic): could not be estimated from price history (no benchmark index for this exchange, too little history, or data unavailable)"
        elif est.r_squared < MIN_BETA_R2:
            out.origin["beta"] = f"default (generic): the regression fit was too weak to use ({est.describe()})"
            warn.add(f"beta_unreliable: R-squared of {est.r_squared:.2f} against {est.index}; used the generic default beta.")
        else:
            out.beta, out.origin["beta"] = est.adjusted_beta, est.describe()
            if est.r_squared < WEAK_BETA_R2:
                warn.add(f"beta_weak_fit: R-squared of {est.r_squared:.2f} against {est.index}; the beta estimate is noisy.")
            if not 0.2 <= est.adjusted_beta <= 3.0:
                warn.add(f"beta_unusual: estimated beta of {est.adjusted_beta:.2f} is outside the usual 0.2-3.0 range.")
    return out


def build_wacc(flows: dict, bal: dict, mcap: Optional[float], wacc: Optional[float], rf: Optional[float],
               erp: Optional[float], beta: Optional[float], warn: set, *, origin: Optional[dict] = None,
               stale: Optional[list] = None) -> WaccBreakdown:
    if wacc is not None:
        return WaccBreakdown(wacc=wacc, source="override")
    defaults: list[str] = []
    if rf is None:
        rf = DEFAULT_RISK_FREE; defaults.append("risk_free_rate")
    if erp is None:
        erp = DEFAULT_ERP; defaults.append("equity_risk_premium")
    if beta is None:
        beta = DEFAULT_BETA; defaults.append("beta")
    ke = rf + beta * erp
    origin = origin or {}
    inputs_origin = {k: origin.get(k) or ("default (generic)" if k in defaults else "override")
                     for k in ("risk_free_rate", "equity_risk_premium", "beta")}

    debt = _num(bal, "total_debt")
    if mcap and debt is not None and debt >= 0:
        we = mcap / (mcap + debt)
    else:
        we = 1.0
        warn.add("capital_structure_unavailable: WACC assumes all-equity financing (market cap or total debt missing).")
    wd = 1 - we

    interest, kd, tax = _num(flows, "interest_expense"), None, None
    if wd > 0:
        if interest and debt and debt > 0:
            kd = min(max(abs(interest) / debt, rf), rf + 0.10)
        else:
            kd = rf + DEFAULT_CREDIT_SPREAD
            defaults.append("cost_of_debt")
        tax = _tax_rate(_num(flows, "tax_provision"), _num(flows, "pretax_income"), warn)
    w = we * ke + (wd * kd * (1 - tax) if kd is not None and tax is not None else 0.0)

    if defaults:
        warn.add("wacc_defaults: generic default(s) used for " + ", ".join(defaults) + ". Supply current values or add the market "
                 "to market_assumptions.toml; the risk-free rate must match the currency of the cash flows.")
    return WaccBreakdown(wacc=round(w, 4), source="capm", cost_of_equity=round(ke, 4), risk_free_rate=rf, equity_risk_premium=erp,
                         beta=beta, pre_tax_cost_of_debt=round(kd, 4) if kd is not None else None,
                         tax_rate=round(tax, 4) if tax is not None else None, equity_weight=round(we, 4),
                         debt_weight=round(wd, 4), defaults_used=defaults, inputs_origin=inputs_origin,
                         stale_inputs=list(stale or []))


def _scenario_set(base: ScenarioAssumptions) -> dict[str, ScenarioAssumptions]:
    out = {"base": base}
    for name, sh in SCENARIO_SHIFTS.items():
        tm = base.fcff_margin_target
        out[name] = base.model_copy(update={
            "revenue_growth_start": round(base.revenue_growth_start + sh["growth"], 4),
            "fcff_margin_target": round(tm * sh["margin_mult"] if tm > 0 else tm + sh["margin_add"], 4),
            "terminal_growth": round(min(max(base.terminal_growth + sh["tg"], 0.0), base.wacc - MIN_SPREAD), 4),
        })
    return out


# ----------------------------- public API ----------------------------------- #
def run_dcf(
    ticker: str,
    basis: Basis = "ttm",
    *,
    horizon_years: Optional[int] = None,
    wacc: Optional[float] = None,
    terminal_growth: Optional[float] = None,
    revenue_growth_start: Optional[float] = None,
    fcff_margin_target: Optional[float] = None,
    risk_free_rate: Optional[float] = None,
    equity_risk_premium: Optional[float] = None,
    beta: Optional[float] = None,
    deduct_sbc: bool = True,
    scenario_weights: tuple[float, float, float] = (0.25, 0.50, 0.25),
) -> DCFReport:
    """Run a bear/base/bull FCFF DCF. Overrides apply to the base case; bear/bull are derived from it.

    horizon_years: if not given, 10 when base-case starting growth exceeds terminal growth (a 5-year linear fade ends high
    growth very quickly), else 5 (so that a current decline is not stretched over a decade).

    Raises ValuationError when the inputs can't support a DCF, FinancialDataError when data is missing.
    """
    if horizon_years is not None and not 3 <= horizon_years <= 10:
        raise ValueError("horizon_years must be between 3 and 10")
    if abs(sum(scenario_weights) - 1.0) > 1e-6:
        raise ValueError("scenario_weights (bear, base, bull) must sum to 1")
    ticker = st.normalize_ticker(ticker)
    warn: set[str] = set()

    kind, industry = company_type(ticker)
    if kind:
        raise ValuationError(f"financial_company: {ticker} is a {kind} ({industry}). Debt and working capital are part of its "
                             "operations, so a free-cash-flow-to-firm DCF is not meaningful; use P/E and P/B peers.")

    loaded = load_inputs(ticker, basis)
    inp = loaded.inputs
    market = get_market_data(ticker)
    warnings: list[str] = list(loaded.warnings)

    # Currency: the discount rate and growth belong to the statement currency. Money inputs are converted at today's
    # rate (the model is linear in them), so values come out in the quote currency and compare with the price.
    price_for_upside: Optional[float] = market.price
    report_currency, rate = loaded.currency, 1.0      # rate = statement-currency units per unit of report currency
    if loaded.currency and market.currency and loaded.currency != market.currency:
        fx = get_fx_rate(market.currency, loaded.currency)
        if fx is None:
            price_for_upside = None
            warnings.append(f"currency_mismatch: price in {market.currency}, statements in {loaded.currency}; no exchange "
                            "rate available, so values per share are in the statement currency and upside was not computed.")
        else:
            report_currency, rate = market.currency, fx
            warnings.append(f"fx_converted: forecast in {loaded.currency}, shown in {market.currency} at {fx:.4f} "
                            f"{loaded.currency} per {market.currency} (today's rate).")

    # shares: market_cap / price keeps multi-class companies consistent with the quoted price
    if market.market_cap and market.price > 0:
        shares, shares_src = market.market_cap / market.price, "market_cap / price"
    elif rate == 1.0:
        shares, shares_src = _num(inp.bal, "shares_outstanding"), "balance sheet shares outstanding"
    else:           # the statement share count may not match the quoted line (ADR ratio)
        shares, shares_src = None, "unavailable"
    if not shares or shares <= 0:
        raise ValuationError("shares_unavailable: cannot compute a per-share value.")

    net_debt = _num(inp.bal, "net_debt")
    if net_debt is None:
        raise ValuationError("inputs_not_reported: net_debt (needs total debt and cash).")
    base_revenue = _num(inp.flows, "revenue")
    if base_revenue is None or base_revenue <= 0:
        raise ValuationError("non_positive_revenue: revenue is missing or not positive.")

    # --- base-case drivers ---
    origin: dict[str, str] = {}
    fcff0 = _fcff(inp.flows, deduct_sbc, warn)
    if fcff0 is None:
        raise ValuationError("inputs_not_reported: operating_cash_flow and/or capital_expenditure.")
    margin_start = fcff0 / base_revenue

    margins = _historical_margins(loaded.inc_a, loaded.cf_a, deduct_sbc, warn)
    if inp.basis == "ttm":
        margins = [margin_start] + margins
    if fcff_margin_target is not None:
        margin_target, origin["fcff_margin_target"] = fcff_margin_target, "override"
    else:
        margin_target = statistics.median(margins) if margins else margin_start
        origin["fcff_margin_target"] = "derived"
        if margin_target <= 0:
            raise ValuationError("non_positive_historical_fcff_margin: median historical FCFF margin is <= 0, so a growth-"
                                 "based DCF isn't meaningful. Supply fcff_margin_target explicitly if you have a view.")

    if revenue_growth_start is not None:
        g0, origin["revenue_growth_start"] = revenue_growth_start, "override"
    else:
        hist = _starting_growth(loaded.inc_a)
        if hist is None:
            raise ValuationError("insufficient_history: can't derive revenue growth; supply revenue_growth_start.")
        g0, origin["revenue_growth_start"] = min(max(hist, GROWTH_CLAMP[0]), GROWTH_CLAMP[1]), "derived"
        if g0 != hist:
            warnings.append(f"growth_start_capped: historical revenue CAGR of {hist:.1%} was capped to {g0:.1%} for the base case.")

    country: Optional[str] = None
    try:
        country = get_company_profile(ticker).country
    except Exception:  # best-effort: the table falls back to the reporting currency's home country
        country = None
    try:
        res = resolve_wacc_inputs(ticker, loaded.currency, country, risk_free_rate, equity_risk_premium, beta, warn) if wacc is None else WaccInputs()
    except ma.MarketAssumptionsError as exc:
        raise ValuationError(f"market_assumptions_invalid: {exc}") from exc
    if terminal_growth is not None:
        tg, origin["terminal_growth"] = terminal_growth, "override"
    else:
        try:
            entry = ma.terminal_growth_for(loaded.currency)
        except ma.MarketAssumptionsError as exc:
            if wacc is None:
                raise ValuationError(f"market_assumptions_invalid: {exc}") from exc
            entry = None                          # a supplied WACC needs nothing from the table
        if entry is None:
            tg, origin["terminal_growth"] = DEFAULT_TERMINAL_GROWTH, "default"
        else:                                     # never above the risk-free rate in the same currency
            tg = entry.rate if res.rf is None else min(entry.rate, res.rf)
            origin["terminal_growth"] = "table"
    if horizon_years is None:
        horizon_years = LONG_HORIZON if g0 > tg else SHORT_HORIZON

    wb = build_wacc(inp.flows, inp.bal, market.market_cap * rate if market.market_cap is not None else None, wacc, res.rf, res.erp, res.beta, warn, origin=res.origin, stale=res.stale)
    origin["wacc"] = wb.source if wb.source == "override" else ("default" if wb.defaults_used else "derived")
    if wb.source == "capm" and not 0.06 <= wb.wacc <= 0.15:
        warnings.append(f"wacc_unusual: computed WACC of {wb.wacc:.1%} is outside the usual 6-15% range; check the inputs.")

    base = ScenarioAssumptions(revenue_growth_start=round(g0, 4), terminal_growth=round(tg, 4),
                               fcff_margin_start=round(margin_start, 4), fcff_margin_target=round(margin_target, 4), wacc=wb.wacc)
    ebitda = _num(inp.flows, "ebitda")
    base_revenue, net_debt = base_revenue / rate, net_debt / rate
    ebitda = ebitda / rate if ebitda is not None else None
    try:
        results = {n: value_scenario(n, base_revenue, a, horizon_years, net_debt, shares, price_for_upside, ebitda)
                   for n, a in _scenario_set(base).items()}
        table = sensitivity_grid(base_revenue, base, horizon_years, net_debt, shares)
    except ValueError as exc:
        raise ValuationError(f"invalid_assumptions: {exc}") from exc
    ordered = {k: results[k] for k in ("bear", "base", "bull")}
    reverse: Optional[ReverseDCF] = None
    if price_for_upside:                                     # needs a price in the same currency as the DCF value
        try:
            reverse = solve_reverse_dcf(base_revenue, base, horizon_years, net_debt, shares, price_for_upside)
        except (ValueError, ZeroDivisionError):
            reverse = None
    centre = len(table.cols_terminal_growth) // 2           # the base terminal-growth column
    wacc_points = [WaccPoint(wacc=w, value_per_share=row[centre],
                             upside_vs_price=round(row[centre] / price_for_upside - 1, 4) if row[centre] is not None and price_for_upside else None)
                   for w, row in zip(table.rows_wacc, table.value_per_share)]

    vals = [ordered[k].value_per_share for k in ("bear", "base", "bull")]
    weighted = round(sum(v * w for v, w in zip(vals, scenario_weights)), 2) if all(v is not None for v in vals) else None

    b = ordered["base"]
    if b.terminal_value_share is not None and b.terminal_value_share > TV_SHARE_WARN:
        warnings.append(f"terminal_value_dominates: {b.terminal_value_share:.0%} of base enterprise value is terminal value; "
                        "the result is very sensitive to WACC and terminal growth.")
    for name, r in ordered.items():
        if r.equity_value <= 0:
            warnings.append(f"non_positive_equity_value: the {name} scenario implies equity value <= 0.")
    if origin["revenue_growth_start"] == "derived" and inp.basis == "fiscal_year":
        warnings.append("fiscal_year_basis: projection starts from the last fiscal year, which may be several months old.")
    warnings += sorted(warn)

    return DCFReport(
        ticker=ticker, basis_used=inp.basis, currency=report_currency,
        statement_currency=loaded.currency, fx_rate=rate if rate != 1.0 else None,  # type: ignore[arg-type]
        as_of=pd.Timestamp.now(tz="UTC").isoformat(), price=market.price, shares_used=round(shares), shares_source=shares_src,
        base_revenue=_r0(base_revenue), flow_period_end=inp.flow_end, horizon_years=horizon_years, deduct_sbc=deduct_sbc,
        wacc=wb, assumptions_origin=origin, scenarios=ordered,
        scenario_weights=dict(zip(("bear", "base", "bull"), scenario_weights)), weighted_value_per_share=weighted,
        sensitivity=table, wacc_sensitivity=wacc_points, reverse_dcf=reverse, warnings=warnings,
    )

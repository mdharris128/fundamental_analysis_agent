"""Offline tests: yfinance is mocked, so no network is needed.  Run: pytest -q"""
import pandas as pd
import pytest

from fundamentals import statements, call_tool, anthropic_tools, openai_tools
from fundamentals.schemas import BalanceSheetPeriod, CashFlowPeriod, IncomeStatementPeriod

D = pd.to_datetime(["2025-09-30", "2024-09-30", "2023-09-30"])


def _frame(rows: dict) -> pd.DataFrame:
    return pd.DataFrame({d: [v[i] for v in rows.values()] for i, d in enumerate(D)}, index=list(rows))


class FakeTicker:
    income_stmt = _frame({"Total Revenue": [400e9, 380e9, 360e9], "Cost Of Revenue": [210e9, 200e9, 190e9],
                          "Operating Income": [120e9, 115e9, 110e9], "Net Income": [100e9, 95e9, 90e9]})
    balance_sheet = _frame({"Total Assets": [500e9, 480e9, 470e9], "Current Assets": [150e9, 140e9, 130e9],
                            "Current Liabilities": [100e9, 100e9, 90e9], "Total Debt": [100e9, 105e9, 110e9],
                            "Cash And Cash Equivalents": [30e9, 28e9, 25e9],
                            "Total Liabilities Net Minority Interest": [300e9, 295e9, 290e9],
                            "Stockholders Equity": [200e9, 185e9, 180e9]})
    cashflow = _frame({"Operating Cash Flow": [110e9, 100e9, 95e9], "Capital Expenditure": [-10e9, -9e9, -9e9]})
    info = {"financialCurrency": "USD"}

    def __init__(self, *_):
        pass


TEST_TABLE = """
[risk_free.USD]
govt_yield = 0.045
default_spread = 0.005
as_of = 2026-01-15
source = "test table"

[risk_free.INR]
govt_yield = 0.0740
default_spread = 0.0187
as_of = 2026-01-15
source = "test table"

[erp."United States"]
total = 0.05
country_risk_premium = 0.0
mature = 0.05
as_of = 2026-01-15
source = "test table"

[erp."India"]
total = 0.0708
country_risk_premium = 0.0208
mature = 0.05
as_of = 2026-01-15
source = "test table"

[currency_country]
USD = "United States"
INR = "India"

[market_index]
US = "^GSPC"
".NS" = "^NSEI"
"""


@pytest.fixture(autouse=True)
def mock_yf(monkeypatch, tmp_path):
    from datetime import date as _date
    from fundamentals import beta as _beta, market_assumptions as _ma, profile as _profile
    table = tmp_path / "market_assumptions.toml"
    table.write_text(TEST_TABLE)
    monkeypatch.setenv(_ma.ENV_VAR, str(table))
    monkeypatch.setattr(_ma, "today", lambda: _date(2026, 1, 20))     # the test table is dated 2026-01-15
    _beta._CACHE.clear()
    _profile._CACHE.clear()
    statements._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(statements.time, "sleep", lambda s: None)


def test_income_derived_metrics():
    df = statements.get_income_statement("aapl", max_periods=3)
    assert df.index[0] > df.index[-1]  # newest first
    assert df["gross_profit"].iloc[0] == pytest.approx(190e9)
    assert df["net_margin"].iloc[0] == pytest.approx(0.25)
    assert df["revenue_growth_yoy"].iloc[0] == pytest.approx(400 / 380 - 1)
    assert df.attrs["currency"] == "USD"


def test_growth_survives_max_periods_truncation():
    df = statements.get_income_statement("AAPL", max_periods=2)
    assert len(df) == 2 and df["revenue_growth_yoy"].notna().all()


def test_balance_derived_metrics():
    df = statements.get_balance_sheet("AAPL")
    assert df["net_debt"].iloc[0] == pytest.approx(70e9)
    assert df["current_ratio"].iloc[0] == pytest.approx(1.5)
    assert df["debt_to_equity"].iloc[0] == pytest.approx(0.5)


def test_cashflow_derives_fcf():
    df = statements.get_cash_flow("AAPL")
    assert df["free_cash_flow"].iloc[0] == pytest.approx(100e9)
    assert df["fcf_growth_yoy"].iloc[0] == pytest.approx(100 / 91 - 1)


def test_columns_are_covered_by_schemas():
    for fn, model in [(statements.get_income_statement, IncomeStatementPeriod),
                      (statements.get_balance_sheet, BalanceSheetPeriod),
                      (statements.get_cash_flow, CashFlowPeriod)]:
        assert set(fn("AAPL").columns) <= set(model.model_fields)
    for spec in statements.SPECS.values():  # no canonical name may be dropped by the schema
        model = {"income_statement": IncomeStatementPeriod, "balance_sheet": BalanceSheetPeriod,
                 "cash_flow": CashFlowPeriod}[spec.kind]
        assert set(spec.fields.values()) <= set(model.model_fields)


def test_tool_success_and_missing_required_flag():
    out = call_tool("get_cash_flow", {"ticker": "AAPL", "period": "annual", "max_periods": 2})
    assert out["ok"] and len(out["data"]["periods"]) == 2
    assert out["data"]["missing_required"] == []
    inc = call_tool("get_income_statement", {"ticker": "AAPL"})
    assert inc["ok"] and inc["data"]["periods"][0]["revenue"] == 400e9


def test_tool_errors_are_structured(monkeypatch):
    assert call_tool("nope", {})["error_type"] == "unknown_tool"
    assert call_tool("get_balance_sheet", {"ticker": "AAPL", "max_periods": 99})["error_type"] == "invalid_arguments"
    assert call_tool("get_balance_sheet", {"ticker": "$$$"})["error_type"] == "invalid_arguments"

    class Empty(FakeTicker):
        balance_sheet = pd.DataFrame()
    monkeypatch.setattr(statements.yf, "Ticker", Empty)
    assert call_tool("get_balance_sheet", {"ticker": "ZZZZ"})["error_type"] == "data_unavailable"


def test_tool_schemas_export():
    a, o = anthropic_tools(), openai_tools()
    assert {t["name"] for t in a} == {t["function"]["name"] for t in o} == {
        "get_income_statement", "get_balance_sheet", "get_cash_flow", "get_data_quality_report",
        "get_market_data", "compute_ratios", "run_dcf", "compute_peer_valuation", "get_company_profile"}
    assert a[0]["input_schema"]["required"] == ["ticker"]


def _frame2(rows: dict) -> pd.DataFrame:
    return pd.DataFrame({d: [v[i] for v in rows.values()] for i, d in enumerate(D)}, index=list(rows))


def test_net_debt_is_consistent_and_ignores_yahoo_value(monkeypatch):
    nan = float("nan")

    class Nvda(FakeTicker):
        balance_sheet = _frame2({
            "Total Debt": [11.0e9, 10.0e9, 11.1e9],
            "Cash And Cash Equivalents": [10.6e9, 8.6e9, 7.3e9],
            "Cash Cash Equivalents And Short Term Investments": [62.6e9, 43.2e9, nan],
            "Net Debt": [nan, nan, 2.4e9],  # Yahoo: sparse, and excludes leases
        })
    monkeypatch.setattr(statements.yf, "Ticker", Nvda)
    df = statements.get_balance_sheet("NVDA")
    assert df["net_debt"].iloc[0] == pytest.approx(11.0e9 - 62.6e9)   # net cash
    assert df["net_debt"].iloc[2] == pytest.approx(11.1e9 - 7.3e9)    # falls back to cash only
    assert df["net_debt"].notna().all()


def test_reported_values_kept_and_gaps_filled_row_wise(monkeypatch):
    nan = float("nan")

    class Partial(FakeTicker):
        cashflow = _frame2({"Operating Cash Flow": [110e9, 100e9, 95e9],
                            "Capital Expenditure": [-10e9, -9e9, -9e9],
                            "Free Cash Flow": [nan, 91e9, 86e9]})
    monkeypatch.setattr(statements.yf, "Ticker", Partial)
    df = statements.get_cash_flow("AAPL")
    assert df["free_cash_flow"].tolist() == pytest.approx([100e9, 91e9, 86e9])


# ----------------------------- data-quality report ------------------------- #
from fundamentals import quality  # noqa: E402
from fundamentals.schemas import NULL_NOTE  # noqa: E402


@pytest.fixture
def fixed_now(monkeypatch):
    monkeypatch.setattr(quality, "_now", lambda: pd.Timestamp("2026-01-15"))


def test_every_schema_field_carries_the_null_note():
    for model in (IncomeStatementPeriod, BalanceSheetPeriod, CashFlowPeriod):
        for name, field in model.model_fields.items():
            if name != "period_end":
                assert NULL_NOTE in field.description, f"{model.__name__}.{name}"


def test_clean_report_passes(fixed_now):
    rep = quality.get_data_quality_report("AAPL")
    assert rep.passed and rep.warnings == []
    assert {c.name: c.status for c in rep.checks} == {
        "balance_identity": "pass", "fcf_identity": "pass", "period_alignment": "pass", "freshness": "pass"}
    bs = rep.statements["balance_sheet"]
    assert "total_assets" in bs.complete_fields
    # fields Yahoo never returned are reported as such, with a hint
    gap = next(g for g in bs.gaps if g.field == "inventory")
    assert gap.status == "not_returned" and gap.pattern is None and gap.missing_periods == []
    assert "label" in rep.legend["not_returned"]


def test_goog_style_inventory_gap_pattern(monkeypatch, fixed_now):
    nan = float("nan")

    class Goog(FakeTicker):
        balance_sheet = FakeTicker.balance_sheet.copy()
    Goog.balance_sheet.loc["Inventory"] = [nan, nan, 2.67e9]  # only the oldest period reported
    monkeypatch.setattr(statements.yf, "Ticker", Goog)
    gap = next(g for g in quality.get_data_quality_report("GOOG").statements["balance_sheet"].gaps
               if g.field == "inventory")
    assert gap.status == "partial" and gap.pattern == "newest_missing"
    assert gap.periods_present == 1 and len(gap.missing_periods) == 2
    assert not gap.required


def test_required_field_missing_is_a_warning(monkeypatch, fixed_now):
    class NoRevenue(FakeTicker):
        income_stmt = FakeTicker.income_stmt.drop(index="Total Revenue")
    monkeypatch.setattr(statements.yf, "Ticker", NoRevenue)
    rep = quality.get_data_quality_report("AAPL")
    assert not rep.passed
    assert rep.statements["income_statement"].required_missing == ["revenue"]
    assert any("revenue" in w for w in rep.warnings)


def test_balance_identity_failure_detected(monkeypatch, fixed_now):
    class Broken(FakeTicker):
        balance_sheet = FakeTicker.balance_sheet.copy()
    Broken.balance_sheet.loc["Stockholders Equity"] = [100e9, 185e9, 180e9]  # newest no longer balances
    monkeypatch.setattr(statements.yf, "Ticker", Broken)
    rep = quality.get_data_quality_report("AAPL")
    bi = next(c for c in rep.checks if c.name == "balance_identity")
    assert bi.status == "fail" and "2025-09-30" in bi.detail and not rep.passed


def test_stale_data_flagged(monkeypatch):
    monkeypatch.setattr(quality, "_now", lambda: pd.Timestamp("2028-01-01"))
    rep = quality.get_data_quality_report("AAPL")
    assert next(c for c in rep.checks if c.name == "freshness").status == "fail"


def test_unavailable_statement_reported_not_raised(monkeypatch, fixed_now):
    class NoCash(FakeTicker):
        cashflow = pd.DataFrame()
    monkeypatch.setattr(statements.yf, "Ticker", NoCash)
    rep = quality.get_data_quality_report("AAPL")
    assert rep.statements["cash_flow"].available is False
    assert next(c for c in rep.checks if c.name == "fcf_identity").status == "skipped"
    assert any("cash_flow" in w for w in rep.warnings)


def test_quality_tool_roundtrip(fixed_now):
    out = call_tool("get_data_quality_report", {"ticker": "AAPL", "period": "annual"})
    assert out["ok"] and out["data"]["passed"] is True
    assert "never zero" in out["data"]["notes"]
    assert "never zero" in {t["name"]: t for t in anthropic_tools()}["get_balance_sheet"]["description"]


# ----------------------------- market data + ratios ------------------------ #
from types import SimpleNamespace  # noqa: E402

from fundamentals import market, ratios  # noqa: E402

QD = pd.to_datetime(["2025-09-30", "2025-06-30", "2025-03-31", "2024-12-31", "2024-09-30"])


def _qframe(rows: dict) -> pd.DataFrame:
    return pd.DataFrame({d: [v[i] for v in rows.values()] for i, d in enumerate(QD)}, index=list(rows))


B = 1e9


class RichTicker(FakeTicker):
    """Hand-checkable numbers: price 50, 25B shares, market cap 1.25T."""
    income_stmt = _frame({
        "Total Revenue": [400*B, 380*B, 360*B], "Cost Of Revenue": [210*B, 200*B, 190*B],
        "Operating Income": [120*B, 115*B, 110*B], "EBIT": [125*B, 118*B, 112*B],
        "EBITDA": [140*B, 132*B, 125*B], "Interest Expense": [5*B, 5*B, 5*B],
        "Pretax Income": [120*B, 112*B, 105*B], "Tax Provision": [20*B, 17*B, 15*B],
        "Net Income": [100*B, 95*B, 90*B], "Diluted EPS": [4.0, 3.7, 3.4]})
    balance_sheet = _frame({
        "Total Assets": [500*B, 480*B, 470*B], "Current Assets": [150*B, 140*B, 130*B],
        "Current Liabilities": [100*B, 100*B, 90*B], "Total Debt": [100*B, 105*B, 110*B],
        "Cash And Cash Equivalents": [30*B, 28*B, 25*B],
        "Cash Cash Equivalents And Short Term Investments": [60*B, 55*B, 50*B],
        "Accounts Receivable": [40*B, 38*B, 36*B],
        "Total Liabilities Net Minority Interest": [300*B, 295*B, 290*B],
        "Stockholders Equity": [200*B, 185*B, 180*B], "Ordinary Shares Number": [25*B, 25*B, 25*B]})
    cashflow = _frame({
        "Operating Cash Flow": [110*B, 100*B, 95*B], "Capital Expenditure": [-10*B, -9*B, -9*B],
        "Stock Based Compensation": [8*B, 7*B, 6*B], "Cash Dividends Paid": [-10*B, -9*B, -8*B]})
    quarterly_income_stmt = _qframe({
        "Total Revenue": [110*B, 105*B, 100*B, 95*B, 90*B], "Net Income": [27*B, 26*B, 24*B, 23*B, 22*B],
        "Diluted EPS": [1.1, 1.05, 0.95, 0.9, 0.85], "EBITDA": [38*B, 36*B, 34*B, 32*B, 30*B]})
    quarterly_balance_sheet = _qframe({
        "Total Assets": [520*B, 510*B, 500*B, 490*B, 480*B], "Stockholders Equity": [210*B, 205*B, 200*B, 195*B, 190*B],
        "Total Debt": [98*B, 100*B, 102*B, 104*B, 105*B], "Cash And Cash Equivalents": [32*B, 31*B, 30*B, 29*B, 28*B],
        "Cash Cash Equivalents And Short Term Investments": [65*B, 63*B, 61*B, 59*B, 57*B],
        "Current Assets": [160*B, 155*B, 150*B, 145*B, 140*B], "Current Liabilities": [102*B, 101*B, 100*B, 99*B, 98*B],
        "Accounts Receivable": [42*B, 41*B, 40*B, 39*B, 38*B],
        "Total Liabilities Net Minority Interest": [310*B, 305*B, 300*B, 295*B, 290*B]})
    quarterly_cashflow = _qframe({
        "Operating Cash Flow": [28*B, 27*B, 27*B, 26*B, 25*B], "Capital Expenditure": [-2.5*B] * 5,
        "Cash Dividends Paid": [-2.5*B] * 5})
    fast_info = SimpleNamespace(last_price=50.0, market_cap=1.25e12, shares=25*B, currency="USD",
                                year_high=60.0, year_low=40.0)


@pytest.fixture
def rich(monkeypatch, fixed_now):
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", RichTicker)


def test_market_data_fields_and_fallbacks(rich, monkeypatch):
    md = market.get_market_data("aapl")
    assert md.price == 50.0 and md.currency == "USD" and md.market_cap == 1.25e12 and md.market_cap_source == "yahoo"

    class NoCap(RichTicker):
        fast_info = SimpleNamespace(last_price=50.0, shares=25*B, currency="USD")
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", NoCap)
    md = market.get_market_data("AAPL")
    assert md.market_cap == pytest.approx(1.25e12) and md.market_cap_source == "price_x_shares"

    class NoPrice(RichTicker):
        fast_info = SimpleNamespace()
        def history(self, **kw):
            return pd.DataFrame({"Close": [49.0, 51.0]})
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", NoPrice)
    assert market.get_market_data("AAPL").price == 51.0  # history fallback

    class Nothing(RichTicker):
        fast_info = SimpleNamespace()
        def history(self, **kw):
            return pd.DataFrame({"Close": []})
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", Nothing)
    with pytest.raises(statements.FinancialDataError):
        market.get_market_data("ZZZZ")


def test_ratios_fiscal_year_hand_checked(rich):
    r = ratios.compute_ratios("AAPL", "fiscal_year")
    assert r.basis_used == "fiscal_year" and r.currency == "USD"
    v, p, h, g, q = r.valuation, r.profitability, r.health, r.growth, r.cash_quality
    assert v.pe == pytest.approx(12.5) and v.earnings_yield == pytest.approx(0.08)
    assert v.price_to_book == pytest.approx(6.25) and v.price_to_sales == pytest.approx(3.125)
    assert r.market.net_debt == pytest.approx(40*B) and r.market.enterprise_value == pytest.approx(1.29e12)
    assert v.ev_to_ebitda == pytest.approx(9.2143, abs=1e-3) and v.fcf_yield == pytest.approx(0.08)
    assert v.dividend_yield == pytest.approx(0.008)
    assert p.gross_margin == pytest.approx(0.475) and p.roe == pytest.approx(100 / 192.5, abs=1e-3)
    assert p.roa == pytest.approx(100 / 490, abs=1e-3) and p.roic is not None
    assert h.debt_to_equity == pytest.approx(0.5) and h.net_debt_to_ebitda == pytest.approx(40 / 140, abs=1e-3)
    assert h.interest_coverage == pytest.approx(25.0) and h.current_ratio == pytest.approx(1.5)
    assert h.quick_ratio == pytest.approx(1.0)  # (60 + 40) / 100, no inventory needed
    assert g.revenue_growth_yoy == pytest.approx(400 / 380 - 1, abs=1e-3)
    assert g.revenue_cagr == pytest.approx((400 / 360) ** 0.5 - 1, abs=1e-3) and g.cagr_years == 2
    assert q.cash_conversion == pytest.approx(1.1) and q.capex_to_revenue == pytest.approx(0.025)
    assert r.data_quality is not None


def test_ratios_ttm_uses_last_four_quarters(rich):
    r = ratios.compute_ratios("AAPL")  # default basis = ttm
    assert r.basis_used == "ttm" and str(r.flow_period_end) == "2025-09-30"
    assert r.valuation.pe == pytest.approx(12.5)                     # EPS: 1.1 + 1.05 + 0.95 + 0.9 = 4.0
    assert r.valuation.price_to_sales == pytest.approx(1.25e12 / 410e9, abs=1e-3)
    assert r.profitability.roe == pytest.approx(0.5)                 # 100 / avg(210, 190)
    assert r.valuation.ev_to_ebitda == pytest.approx((1.25e12 + 33*B) / 140e9, abs=1e-3)
    assert not any("ttm_unavailable" in w for w in r.warnings)


def test_ttm_falls_back_to_fiscal_year_with_warning(rich, monkeypatch):
    class NoQuarterly(RichTicker):
        quarterly_income_stmt = pd.DataFrame()
    monkeypatch.setattr(statements.yf, "Ticker", NoQuarterly)
    r = ratios.compute_ratios("AAPL")
    assert r.basis_requested == "ttm" and r.basis_used == "fiscal_year"
    assert any("ttm_unavailable" in w for w in r.warnings)


def test_null_ratios_carry_reasons_not_zero(rich, monkeypatch):
    class Loss(RichTicker):
        income_stmt = RichTicker.income_stmt.copy()
    Loss.income_stmt.loc["Diluted EPS"] = [-1.0, -2.0, 3.4]  # loss now and a loss the year before
    Loss.income_stmt.loc["EBITDA"] = [-5*B, 132*B, 125*B]
    cf = RichTicker.cashflow.copy().drop(index="Cash Dividends Paid")
    Loss.cashflow = cf
    monkeypatch.setattr(statements.yf, "Ticker", Loss)
    r = ratios.compute_ratios("AAPL", "fiscal_year")
    assert r.valuation.pe is None and r.not_computed["pe"] == "negative_earnings"
    assert r.valuation.ev_to_ebitda is None and r.not_computed["ev_to_ebitda"] == "negative_ebitda"
    assert r.valuation.dividend_yield is None and "dividends_paid" in r.not_computed["dividend_yield"]
    assert r.growth.eps_diluted_growth_yoy is None and r.not_computed["eps_diluted_growth_yoy"] == "non_positive_base"


def test_currency_mismatch_skips_price_ratios_only(rich, monkeypatch):
    class Adr(RichTicker):
        fast_info = SimpleNamespace(last_price=50.0, market_cap=1.25e12, shares=25*B, currency="EUR")
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", Adr)
    r = ratios.compute_ratios("AAPL", "fiscal_year")
    assert r.valuation.pe is None and r.not_computed["pe"].startswith("currency_mismatch")
    assert any("currency_mismatch" in w for w in r.warnings)
    assert r.profitability.gross_margin == pytest.approx(0.475)  # statement-only ratios unaffected


def test_shares_mismatch_warning(rich, monkeypatch):
    class Multi(RichTicker):
        fast_info = SimpleNamespace(last_price=50.0, market_cap=2.5e12, shares=50*B, currency="USD")
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", Multi)
    assert any("shares_mismatch" in w for w in ratios.compute_ratios("AAPL", "fiscal_year").warnings)


def test_stale_fiscal_year_warning(rich, monkeypatch):
    monkeypatch.setattr(quality, "_now", lambda: pd.Timestamp("2026-10-29"))
    r = ratios.compute_ratios("AAPL", "fiscal_year")
    assert any("stale_fiscal_year" in w for w in r.warnings)


def test_new_tools_roundtrip(rich):
    out = call_tool("get_market_data", {"ticker": "AAPL"})
    assert out["ok"] and out["data"]["price"] == 50.0
    out = call_tool("compute_ratios", {"ticker": "AAPL", "basis": "fiscal_year"})
    assert out["ok"] and out["data"]["valuation"]["pe"] == pytest.approx(12.5)
    assert "not_computed" in out["data"] and "notes" in out["data"]
    assert call_tool("compute_ratios", {"ticker": "AAPL", "basis": "bogus"})["error_type"] == "invalid_arguments"
    schemas = {t["name"]: t["input_schema"] for t in anthropic_tools()}
    assert schemas["compute_ratios"]["properties"]["basis"]["default"] == "ttm"
    assert list(schemas["get_market_data"]["properties"]) == ["ticker"]

# ----------------------------- DCF ----------------------------------------- #
from fundamentals import dcf, peers, valuation  # noqa: E402
from fundamentals.dcf import ScenarioAssumptions, ValuationError  # noqa: E402


def _flat(**kw):
    base = dict(revenue_growth_start=0.0, terminal_growth=0.0, fcff_margin_start=0.2, fcff_margin_target=0.2, wacc=0.10)
    return ScenarioAssumptions(**{**base, **kw})


def test_dcf_math_hand_checked():
    # flat 20/yr perpetuity at 10% is worth exactly 200; net debt 50 -> equity 150; 10 shares -> 15.00
    r = dcf.value_scenario("base", 100.0, _flat(), 3, 50.0, 10.0, 12.0, 25.0)
    assert r.enterprise_value == 200.0 and r.equity_value == 150.0
    assert r.value_per_share == 15.0 and r.upside_vs_price == pytest.approx(0.25)
    assert r.pv_fcff == pytest.approx(49.0, abs=1) and r.terminal_value == 200.0
    assert r.terminal_value_share == pytest.approx(0.7513, abs=1e-3) and r.implied_ev_to_ebitda == 8.0
    assert [y.fcff for y in r.projection] == [20.0, 20.0, 20.0]


def test_dcf_growth_and_margin_fade_linearly():
    a = _flat(revenue_growth_start=0.10, terminal_growth=0.02, fcff_margin_start=0.10, fcff_margin_target=0.20)
    rows = dcf.value_scenario("base", 100.0, a, 5, 0.0, 10.0, None, None).projection
    assert rows[0].revenue_growth == 0.10 and rows[-1].revenue_growth == 0.02
    assert rows[0].fcff_margin == 0.10 and rows[-1].fcff_margin == 0.20


def test_dcf_rejects_wacc_not_above_growth_and_sensitivity_handles_it():
    with pytest.raises(ValueError):
        dcf.value_scenario("base", 100.0, _flat(wacc=0.025, terminal_growth=0.02), 5, 0.0, 10.0, None, None)
    t = dcf.sensitivity_grid(100.0, _flat(wacc=0.03, terminal_growth=0.02), 5, 0.0, 10.0)
    assert t.value_per_share[0][-1] is None            # wacc 1% vs growth 3%: invalid cell
    centre = dcf.sensitivity_grid(100.0, _flat(), 3, 50.0, 10.0).value_per_share[2][2]
    assert centre == 15.0                              # centre cell equals the base value


def test_dcf_report_derived_assumptions_hand_checked(rich):
    r = dcf.run_dcf("AAPL", "fiscal_year")
    base = r.scenarios["base"].assumptions
    # FY2025: FCFF = 110 + 5*(1 - 20/120) - 10 - 8(SBC) = 96.1667B on 400B revenue
    assert base.fcff_margin_start == pytest.approx(0.2404, abs=1e-3)
    assert base.fcff_margin_target == pytest.approx(0.2341, abs=1e-3)          # median of the 3 fiscal years
    assert base.revenue_growth_start == pytest.approx((400 / 360) ** 0.5 - 1, abs=1e-3)
    assert base.terminal_growth == 0.025 and r.assumptions_origin["terminal_growth"] == "default"
    # WACC: ke = 4% + 1.0 * 5% = 9%; kd = 5/100 = 5%, tax 16.67%; weights E = 1250/1350
    assert r.wacc.source == "capm" and r.wacc.wacc == pytest.approx(0.0864, abs=1e-3)
    assert r.wacc.defaults_used == ["beta"]                                    # rf and ERP come from the table; no price history to regress
    assert r.wacc.risk_free_rate == pytest.approx(0.04) and r.wacc.equity_risk_premium == pytest.approx(0.05)
    assert r.wacc.inputs_origin["risk_free_rate"].startswith("table: USD") and r.wacc.inputs_origin["beta"].startswith("default")
    assert any(w.startswith("wacc_defaults") and "beta" in w for w in r.warnings)
    assert r.scenarios["base"].net_debt == pytest.approx(40*B) and r.shares_used == pytest.approx(25*B)
    vals = [r.scenarios[k].value_per_share for k in ("bear", "base", "bull")]
    assert vals[0] < vals[1] < vals[2]
    assert r.weighted_value_per_share == pytest.approx(0.25*vals[0] + 0.5*vals[1] + 0.25*vals[2], abs=0.01)
    assert r.sensitivity.value_per_share[2][2] == r.scenarios["base"].value_per_share
    assert len(r.sensitivity.value_per_share) == 5 and len(r.sensitivity.value_per_share[0]) == 5


def test_dcf_overrides_are_respected_and_recorded(rich):
    r = dcf.run_dcf("AAPL", "fiscal_year", wacc=0.10, terminal_growth=0.03, revenue_growth_start=0.08,
                    fcff_margin_target=0.22, deduct_sbc=False)
    a = r.scenarios["base"].assumptions
    assert (a.wacc, a.terminal_growth, a.revenue_growth_start, a.fcff_margin_target) == (0.10, 0.03, 0.08, 0.22)
    assert r.wacc.source == "override" and r.wacc.defaults_used == []
    assert r.assumptions_origin["wacc"] == "override" and r.assumptions_origin["revenue_growth_start"] == "override"
    assert not any(w.startswith("wacc_defaults") for w in r.warnings)
    # with SBC not deducted, FCFF margin starts higher: (110 + 4.1667 - 10) / 400
    assert a.fcff_margin_start == pytest.approx(0.2604, abs=1e-3)
    assert r.scenarios["bear"].assumptions.revenue_growth_start == pytest.approx(0.03)   # base - 5pts
    assert r.scenarios["bull"].assumptions.revenue_growth_start == pytest.approx(0.13)


def test_dcf_ttm_basis_and_missing_inputs_warnings(rich):
    r = dcf.run_dcf("AAPL")  # ttm: quarterly fake data has no interest/SBC rows
    assert r.basis_used == "ttm"
    assert r.scenarios["base"].assumptions.fcff_margin_start == pytest.approx(98 / 410, abs=1e-3)   # (108 - 10) / 410
    assert any(w.startswith("interest_not_reported") for w in r.warnings)
    assert any(w.startswith("sbc_not_reported") for w in r.warnings)


def test_dcf_not_applicable_when_historical_fcf_is_negative(rich, monkeypatch):
    class Burn(RichTicker):
        cashflow = RichTicker.cashflow.copy()
    Burn.cashflow.loc["Operating Cash Flow"] = [-5*B, -4*B, -3*B]
    monkeypatch.setattr(statements.yf, "Ticker", Burn)
    with pytest.raises(ValuationError, match="non_positive_historical_fcff_margin"):
        dcf.run_dcf("AAPL", "fiscal_year")
    r = dcf.run_dcf("AAPL", "fiscal_year", fcff_margin_target=0.15)      # an explicit view makes it computable
    assert r.scenarios["base"].assumptions.fcff_margin_start < 0 < r.scenarios["base"].assumptions.fcff_margin_target


def test_dcf_invalid_assumptions_and_currency_mismatch(rich, monkeypatch):
    with pytest.raises(ValuationError, match="invalid_assumptions"):
        dcf.run_dcf("AAPL", "fiscal_year", wacc=0.03, terminal_growth=0.025)
    with pytest.raises(ValueError):
        dcf.run_dcf("AAPL", scenario_weights=(0.5, 0.5, 0.5))

    class Adr(RichTicker):
        fast_info = SimpleNamespace(last_price=50.0, market_cap=1.25e12, shares=25*B, currency="EUR")
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", Adr)
    r = dcf.run_dcf("AAPL", "fiscal_year")
    assert r.scenarios["base"].upside_vs_price is None and any("currency_mismatch" in w for w in r.warnings)


# ----------------------------- peers + valuation --------------------------- #
PRICES = {"AAPL": 50.0, "P1": 40.0, "P2": 60.0, "P3": 80.0, "P4": 100.0}


def _make(symbol):
    if symbol == "BAD":
        class Empty(RichTicker):
            income_stmt = pd.DataFrame()
        return Empty()
    price = PRICES.get(symbol, 50.0)
    info = SimpleNamespace(last_price=price, market_cap=price * 25 * B, shares=25 * B, currency="USD",
                           year_high=price * 1.2, year_low=price * 0.8)
    return type("T", (RichTicker,), {"fast_info": info})()


@pytest.fixture
def peer_env(monkeypatch, fixed_now):
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", _make)


def test_peer_valuation_hand_checked(peer_env):
    r = peers.compute_peer_valuation("aapl", ["p1", "P2", "P3", "P4", "AAPL", "p1"])   # target + dupes dropped
    assert r.peers_used == ["P1", "P2", "P3", "P4"] and r.peers_failed == {}
    s = {m.multiple: m for m in r.stats}
    # P/E (TTM EPS 4.0): peers 10 / 15 / 20 / 25 -> median 17.5; target 12.5 trades at a 28.6% discount
    assert s["pe"].median == pytest.approx(17.5) and s["pe"].p25 == pytest.approx(13.75) and s["pe"].p75 == pytest.approx(21.25)
    assert s["pe"].target_vs_median == pytest.approx(12.5 / 17.5 - 1, abs=1e-3)
    assert s["pe"].implied_price_mid == pytest.approx(70.0)                       # 4.0 x 17.5
    assert s["pe"].implied_price_low == pytest.approx(55.0) and s["pe"].implied_price_high == pytest.approx(85.0)
    assert s["price_to_sales"].implied_price_mid == pytest.approx(70.0, abs=0.05)
    assert s["ev_to_ebitda"].implied_price_mid == pytest.approx(70.0, abs=0.05)   # EV bridge: (EV x m - net debt) / shares
    assert r.implied_price_median_of_medians == pytest.approx(70.0, abs=0.05)
    assert r.rows[0].ticker == "P1" and r.rows[0].pe == pytest.approx(10.0)


def test_peer_failures_and_small_sets(peer_env):
    r = peers.compute_peer_valuation("AAPL", ["P1", "BAD", "P2"])
    assert r.peers_used == ["P1", "P2"] and "BAD" in r.peers_failed
    assert all(m.median is None and m.implied_price_mid is None and "fewer_than_3" in m.reason for m in r.stats)
    assert r.implied_price_median_of_medians is None
    assert any(w.startswith("peers_failed") for w in r.warnings) and any(w.startswith("small_peer_set") for w in r.warnings)
    with pytest.raises(ValueError):
        peers.compute_peer_valuation("AAPL", ["AAPL"])
    with pytest.raises(ValueError):
        peers.compute_peer_valuation("AAPL", [f"P{i}" for i in range(11)])


def test_run_valuation_summarizes_ranges_without_blending(peer_env):
    v = valuation.run_valuation("AAPL", ["P1", "P2", "P3", "P4"], "fiscal_year")
    names = [r.method for r in v.ranges]
    assert names[0] == "dcf_bear_base_bull" and {"peers_pe_p25_median_p75", "peers_ev_to_ebitda_p25_median_p75",
                                                  "peers_price_to_sales_p25_median_p75"} <= set(names)
    dcf_range = v.ranges[0]
    assert dcf_range.low < dcf_range.mid < dcf_range.high
    assert v.fifty_two_week_low == pytest.approx(40.0) and v.dcf_error is None and v.peers_error is None
    no_peers = valuation.run_valuation("AAPL", None, "fiscal_year")
    assert no_peers.peers is None and any(w.startswith("no_peers_supplied") for w in no_peers.warnings)


def test_run_valuation_survives_dcf_failure(peer_env, monkeypatch):
    class Burn(RichTicker):
        cashflow = RichTicker.cashflow.copy()
    Burn.cashflow.loc["Operating Cash Flow"] = [-5*B, -4*B, -3*B]
    monkeypatch.setattr(statements.yf, "Ticker", lambda sym: type("B", (Burn,), {"fast_info": _make(sym).fast_info})())
    v = valuation.run_valuation("AAPL", ["P1", "P2", "P3"], "fiscal_year")
    assert v.dcf is None and "non_positive_historical_fcff_margin" in v.dcf_error
    assert v.peers is not None and any(r.method.startswith("peers_") for r in v.ranges)


def test_valuation_tools_roundtrip(peer_env):
    out = call_tool("run_dcf", {"ticker": "AAPL", "basis": "fiscal_year", "wacc": 0.09, "terminal_growth": 0.025})
    assert out["ok"] and set(out["data"]["scenarios"]) == {"bear", "base", "bull"} and out["data"]["wacc"]["source"] == "override"
    assert call_tool("run_dcf", {"ticker": "AAPL", "wacc": 0.5})["error_type"] == "invalid_arguments"
    out = call_tool("compute_peer_valuation", {"ticker": "AAPL", "peers": ["p1", "P2", "P3"], "basis": "fiscal_year"})
    assert out["ok"] and out["data"]["peers_used"] == ["P1", "P2", "P3"]
    assert call_tool("compute_peer_valuation", {"ticker": "AAPL", "peers": []})["error_type"] == "invalid_arguments"
    schemas = {t["name"]: t["input_schema"] for t in anthropic_tools()}
    assert "peers" in schemas["compute_peer_valuation"]["required"]
    assert {"wacc", "terminal_growth", "risk_free_rate", "beta"} <= set(schemas["run_dcf"]["properties"])


def test_dcf_tool_reports_not_applicable(peer_env, monkeypatch):
    class Burn(RichTicker):
        cashflow = RichTicker.cashflow.copy()
    Burn.cashflow.loc["Operating Cash Flow"] = [-5*B, -4*B, -3*B]
    monkeypatch.setattr(statements.yf, "Ticker", lambda sym: type("B", (Burn,), {"fast_info": _make(sym).fast_info})())
    assert call_tool("run_dcf", {"ticker": "AAPL", "basis": "fiscal_year"})["error_type"] == "valuation_not_applicable"

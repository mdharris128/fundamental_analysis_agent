"""Reverse DCF: the discount rate and year-1 growth at which the base DCF equals the current price."""
from types import SimpleNamespace

import pytest

from fundamentals import dcf, market, statements
from fundamentals.agents import valuation_agent as va
from fundamentals.agents._common import extract_tool_runs
from fundamentals.dcf import ScenarioAssumptions
from fundamentals.test_fundamentals import B, RichTicker, call_tool, fixed_now, mock_yf, rich  # noqa: F401
from fundamentals.test_valuation_agent import FakeAgent, _draft, _runs, DCF_OK


def flat(**kw):
    base = dict(revenue_growth_start=0.0, terminal_growth=0.0, fcff_margin_start=0.2, fcff_margin_target=0.2, wacc=0.10)
    return ScenarioAssumptions(**{**base, **kw})


def solve(price, net_debt=50.0, a=None):
    return dcf.solve_reverse_dcf(100.0, a or flat(), 3, net_debt, 10.0, price)


# ----------------------------- solver --------------------------------------- #
def test_raw_value_matches_the_reported_value():
    for a in (flat(), flat(revenue_growth_start=0.12, terminal_growth=0.025, fcff_margin_start=0.1, fcff_margin_target=0.25, wacc=0.09),
              flat(revenue_growth_start=-0.05, fcff_margin_start=-0.02, fcff_margin_target=0.15, wacc=0.12)):
        reported = dcf.value_scenario("base", 100.0, a, 5, 30.0, 7.0, None, None).value_per_share
        assert dcf._raw_value_per_share(100.0, a, 5, 30.0, 7.0) == pytest.approx(reported, abs=0.006)


def test_implied_wacc_hand_checked():
    # flat cash flow of 20 a year forever is worth 20 / WACC, so equity per share = (20 / w - 50) / 10
    at_model = solve(15.0).implied_wacc
    assert (at_model.status, at_model.implied_value, at_model.gap) == ("solved", 0.10, 0.0)
    assert solve(12.0).implied_wacc.implied_value == pytest.approx(20 / 170, abs=1e-4)          # 11.76%: a lower price needs a higher WACC
    assert solve(10.0).implied_wacc.implied_value == pytest.approx(20 / 150, abs=1e-4)
    assert solve(12.0).implied_wacc.gap == pytest.approx(20 / 170 - 0.10, abs=1e-4)
    assert solve(20.0).implied_wacc.implied_value == pytest.approx(20 / 250, abs=1e-4)          # a higher price needs a lower WACC (8%)


def test_implied_growth_reproduces_the_price_and_moves_with_it():
    base = flat()
    at_model = solve(15.0).implied_growth
    assert at_model.status == "solved" and at_model.implied_value == pytest.approx(0.0, abs=1e-4)
    gs = []
    for price in (10.0, 15.0, 18.0, 25.0):
        r = solve(price).implied_growth
        assert r.status == "solved"
        assert dcf._raw_value_per_share(100.0, base.model_copy(update={"revenue_growth_start": r.implied_value}), 3, 50.0, 10.0) == pytest.approx(price, abs=5e-3)   # implied values are reported to 4 decimals (0.01 points)
        gs.append(r.implied_value)
    assert gs == sorted(gs) and gs[0] < 0 < gs[-1]                                              # a higher price asks for more growth


def test_prices_no_input_can_reproduce_are_reported_not_forced():
    cash_rich = solve(1.0, net_debt=-50.0)                       # even at a 40% WACC the value is 10 per share
    assert cash_rich.implied_wacc.status == "above_range" and cash_rich.implied_wacc.implied_value is None and cash_rich.implied_wacc.gap is None
    assert solve(1000.0).implied_wacc.status == "below_range"    # even at the lowest allowed WACC the value is far below 1000
    assert solve(1000.0).implied_growth.status == "above_range"  # 100% growth is not enough either
    assert solve(0.1).implied_growth.status == "below_range"     # the value at -50% growth is still above 0.1
    assert solve(15.0).implied_wacc.search_bounds == [0.01, 0.4] and solve(15.0).implied_growth.search_bounds == [-0.5, 1.0]


# ----------------------------- run_dcf -------------------------------------- #
def test_report_includes_a_consistent_reverse_dcf(rich):
    r = dcf.run_dcf("AAPL", "fiscal_year")
    rev, base = r.reverse_dcf, r.scenarios["base"]
    assert rev.price == 50.0 and rev.implied_wacc.model_value == base.assumptions.wacc
    assert rev.implied_growth.model_value == base.assumptions.revenue_growth_start
    assert rev.implied_wacc.status == "solved" and rev.implied_growth.status == "solved"
    # re-valuing at the implied inputs gives back the price
    a = base.assumptions
    for update in ({"wacc": rev.implied_wacc.implied_value}, {"revenue_growth_start": rev.implied_growth.implied_value}):
        v = dcf.value_scenario("base", r.base_revenue, a.model_copy(update=update), r.horizon_years, base.net_debt, r.shares_used, None, None)
        assert v.value_per_share == pytest.approx(50.0, abs=0.05)
    # direction: value above the price means the price implies a HIGHER WACC and LOWER growth than ours
    above = base.value_per_share > 50.0
    assert (rev.implied_wacc.gap > 0) is above and (rev.implied_growth.gap < 0) is above


def test_no_reverse_dcf_when_the_price_is_in_another_currency(rich, monkeypatch):
    class Adr(RichTicker):
        fast_info = SimpleNamespace(last_price=50.0, market_cap=1.25e12, shares=25 * B, currency="EUR")
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", Adr)
    assert dcf.run_dcf("AAPL", "fiscal_year").reverse_dcf is None


def test_reverse_dcf_reaches_the_agent_tools(rich):
    out = call_tool("run_dcf", {"ticker": "AAPL", "basis": "fiscal_year"})
    rev = out["data"]["reverse_dcf"]
    assert rev["implied_wacc"]["name"] == "wacc" and rev["implied_growth"]["name"] == "revenue_growth_start" and "not a valuation verdict" in rev["note"]


# ----------------------------- ValuationAgent ------------------------------- #
def dcf_with_reverse(wacc_status="solved", growth_status="solved"):
    data = {**DCF_OK["data"], "reverse_dcf": {
        "price": 100.0,
        "implied_wacc": {"name": "wacc", "model_value": 0.086, "implied_value": 0.108 if wacc_status == "solved" else None, "gap": 0.022, "status": wacc_status, "search_bounds": [0.035, 0.4]},
        "implied_growth": {"name": "revenue_growth_start", "model_value": 0.12, "implied_value": 0.07 if growth_status == "solved" else None, "gap": -0.05, "status": growth_status, "search_bounds": [-0.5, 1.0]}}}
    return {"ok": True, "data": data}


def test_numbers_carry_the_reverse_dcf():
    n = va.compute_numbers(extract_tool_runs(_runs(dcf=dcf_with_reverse())))
    assert (n.model_wacc, n.market_implied_wacc, n.market_implied_wacc_status) == (0.086, 0.108, "solved")
    assert (n.model_growth, n.market_implied_growth, n.market_implied_growth_status) == (0.12, 0.07, "solved")
    old = va.compute_numbers(extract_tool_runs(_runs()))                                          # output from before the reverse DCF existed
    assert old.market_implied_wacc is None and old.model_wacc is None


def test_reverse_dcf_does_not_change_the_rating_logic():
    with_rev = va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs(dcf=dcf_with_reverse())))
    without = va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs()))
    assert (with_rev.numbers.fair_value_central, with_rev.numbers.mechanical_rating, with_rev.rating_alignment) == (
        without.numbers.fair_value_central, without.numbers.mechanical_rating, without.rating_alignment)


def test_markdown_rows_for_the_reverse_dcf():
    md = va.to_markdown(va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs(dcf=dcf_with_reverse()))))
    assert "| Reverse DCF: WACC the price implies (ours) | 10.8% (ours 8.6%) |" in md
    assert "| Reverse DCF: year-1 growth the price implies (ours) | 7.0% (ours 12.0%) |" in md
    unsolved = va.to_markdown(va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs(dcf=dcf_with_reverse("above_range", "below_range")))))
    assert "no solution in the search range (above range) (ours 8.6%)" in unsolved and "(below range) (ours 12.0%)" in unsolved
    assert "| Reverse DCF: WACC the price implies (ours) | n/a |" in va.to_markdown(va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs())))


def test_prompt_tells_the_agent_how_to_use_it():
    for must in ("reverse_dcf", "market expectations", "not as a verdict", "below_range or above_range"):
        assert must.lower() in va.SYSTEM_PROMPT.lower()

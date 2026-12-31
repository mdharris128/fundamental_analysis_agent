"""Fixes found by reading real briefs: ADR warning, bank cash measures, and a gap figure for each valuation."""
import pytest

from fundamentals import ratios, sector, tools
from fundamentals.agents._common import ToolRun
from fundamentals.agents.valuation_agent import compute_numbers
from fundamentals.test_fundamentals import fixed_now, mock_yf, rich  # noqa: F401  (fixtures)


def test_bank_loses_industrial_cash_and_debt_measures(rich, monkeypatch):
    for module in (ratios, sector):
        monkeypatch.setattr(module, "company_type", lambda t: ("bank", "Banks - Diversified"))
    r = ratios.compute_ratios("AAPL", "fiscal_year")
    assert r.market.net_debt is None and r.not_computed["cash_conversion"].startswith("not_meaningful")
    assert r.valuation.pe is not None and sector.FINANCIAL_NOTE in r.warnings
    data = tools.call_tool("get_balance_sheet", {"ticker": "AAPL"})["data"]
    assert all("net_debt" not in p for p in data["periods"]) and data["company_note"] == sector.FINANCIAL_NOTE


def test_each_valuation_figure_has_its_own_gap():
    runs = [ToolRun(name="compute_peer_valuation", input={},
                    output={"ok": True, "data": {"price": 100.0, "stats": [{"implied_price_mid": 120.0}]}})]
    n = compute_numbers(runs)
    assert n.peers_mid_upside == pytest.approx(0.2) and n.dcf_base_upside is None

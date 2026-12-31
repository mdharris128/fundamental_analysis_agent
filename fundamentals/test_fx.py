"""Currency conversion: ADRs and London listings."""
from types import SimpleNamespace

import pandas as pd
import pytest

from fundamentals import dcf, fx, market, ratios, statements
from fundamentals.test_fundamentals import B, RichTicker, fixed_now, mock_yf, rich  # noqa: F401  (fixtures)


def test_fx_rate_from_yahoo_or_none(monkeypatch):
    fx._CACHE.clear()
    monkeypatch.setattr(fx.yf, "Ticker", lambda pair: SimpleNamespace(
        history=lambda period: pd.DataFrame({"Close": [31.0, 32.0]} if pair == "USDTWD=X" else {"Close": []})))
    assert fx.get_fx_rate("USD", "TWD") == 32.0 and fx.get_fx_rate("USD", "USD") == 1.0
    assert fx.get_fx_rate("USD", "XXX") is None


def test_pence_quotes_become_pounds(mock_yf, monkeypatch):
    class London(RichTicker):
        fast_info = SimpleNamespace(last_price=5000.0, market_cap=1.25e12, shares=25 * B, currency="GBp",
                                    year_high=6000.0, year_low=4000.0)
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", London)
    md = market.get_market_data("AZN.L")
    assert (md.currency, md.price, md.fifty_two_week_high, md.market_cap) == ("GBP", 50.0, 60.0, 1.25e12)


def test_converted_values_are_in_the_quote_currency(rich, monkeypatch):
    usd_ratios = ratios.compute_ratios("AAPL", "fiscal_year")
    usd = dcf.run_dcf("AAPL", "fiscal_year", wacc=0.10, terminal_growth=0.02)

    class Adr(RichTicker):           # same numbers, but quoted in another currency than the statements
        fast_info = SimpleNamespace(last_price=50.0, market_cap=1.25e12, shares=25 * B, currency="EUR")
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", Adr)
    for module in (ratios, dcf):
        monkeypatch.setattr(module, "get_fx_rate", lambda base, quote: 2.0)   # 2 USD per EUR

    r = ratios.compute_ratios("AAPL", "fiscal_year")
    assert r.valuation.price_to_sales == pytest.approx(2 * usd_ratios.valuation.price_to_sales, rel=1e-3)
    assert r.valuation.pe == pytest.approx(1.25e12 * 2 / (r.market.market_cap / r.valuation.price_to_sales * 2
                                           * r.profitability.net_margin), rel=1e-2)   # market cap / net income
    assert r.market.net_debt == pytest.approx(usd_ratios.market.net_debt / 2)

    eur = dcf.run_dcf("AAPL", "fiscal_year", wacc=0.10, terminal_growth=0.02)
    assert (eur.currency, eur.statement_currency, eur.fx_rate) == ("EUR", "USD", 2.0)
    assert eur.scenarios["base"].value_per_share == pytest.approx(usd.scenarios["base"].value_per_share / 2, abs=0.01)
    assert eur.scenarios["base"].upside_vs_price is not None and eur.reverse_dcf is not None


def test_reverse_dcf_survives_float_rounding_at_two_percent_growth(rich):
    assert dcf.run_dcf("AAPL", "fiscal_year", wacc=0.10, terminal_growth=0.02).reverse_dcf is not None


def test_adr_ratio_is_not_reported_as_unreliable(rich, monkeypatch):
    class Adr(RichTicker):           # market cap / price is a fifth of the statement share count
        fast_info = SimpleNamespace(last_price=250.0, market_cap=1.25e12, shares=5 * B, currency="EUR")
    market._CACHE.clear()
    monkeypatch.setattr(statements.yf, "Ticker", Adr)
    monkeypatch.setattr(ratios, "get_fx_rate", lambda base, quote: 2.0)
    warnings = " ".join(ratios.compute_ratios("AAPL", "fiscal_year").warnings)
    assert "adr_ratio" in warnings and "unreliable" not in warnings

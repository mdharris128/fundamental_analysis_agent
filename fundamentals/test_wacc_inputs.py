"""Beta from price history, and how run_dcf resolves its WACC inputs (caller > table / regression > generic default)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fundamentals import beta, dcf, market, market_assumptions as ma, statements
from fundamentals.dcf import ValuationError
from fundamentals.test_fundamentals import B, RichTicker, TEST_TABLE, fixed_now, mock_yf  # noqa: F401


# ----------------------------- synthetic price history ---------------------- #
def closes(returns, start="2021-01-01", freq="W-FRI", tz=None):
    dates = pd.date_range(start, periods=len(returns) + 1, freq=freq, tz=tz)
    return pd.Series(100 * np.cumprod(np.r_[1.0, 1.0 + np.asarray(returns)]), index=dates)


RNG = np.random.default_rng(7)
MARKET = RNG.normal(0.002, 0.02, 260)                  # five years of weekly index returns


# ----------------------------- regression ---------------------------------- #
def test_exact_relationship_recovers_beta_and_blume_adjusts_it():
    fit = beta.regress_beta(closes(1.5 * MARKET), closes(MARKET))
    raw, r2, se, n = fit
    assert raw == pytest.approx(1.5, abs=1e-9) and r2 == pytest.approx(1.0, abs=1e-9) and se == pytest.approx(0.0, abs=1e-6) and n == 260


def test_noisy_relationship_gives_a_sensible_estimate():
    noise = np.random.default_rng(11).normal(0, 0.01, 260)
    raw, r2, se, n = beta.regress_beta(closes(1.2 * MARKET + noise), closes(MARKET))
    assert 1.0 < raw < 1.4 and 0.5 < r2 < 0.95 and 0 < se < 0.2


def test_weeks_line_up_even_when_dates_and_timezones_differ():
    stock = closes(1.5 * MARKET, start="2021-01-04", freq="7D", tz="America/New_York")      # Mondays, tz-aware
    market_ = closes(MARKET, start="2021-01-08", freq="7D")                                    # Fridays, tz-naive
    assert beta.regress_beta(stock, market_)[0] == pytest.approx(1.5, abs=1e-9)


def test_unusable_data_returns_none():
    assert beta.regress_beta(closes(MARKET[:50]), closes(MARKET[:50])) is None                # under two years
    assert beta.regress_beta(closes(MARKET), closes(np.zeros(260))) is None                   # a flat index has no variance
    assert beta.regress_beta(closes(np.zeros(260)), closes(MARKET)) is None


# ----------------------------- estimate_beta (mocked yfinance) -------------- #
class HistoryTicker:
    calls = []

    def __init__(self, symbol, stock_returns=None, fail=False):
        self.symbol, self.stock_returns, self.fail = symbol, stock_returns, fail

    def history(self, **kw):
        HistoryTicker.calls.append(self.symbol)
        if self.fail:
            raise RuntimeError("yahoo down")
        rets = MARKET if self.symbol.startswith("^") else self.stock_returns
        return pd.DataFrame({"Close": closes(rets)})


@pytest.fixture
def history(monkeypatch):
    HistoryTicker.calls = []
    return lambda stock_returns=1.5 * MARKET, fail=False: monkeypatch.setattr(
        statements.yf, "Ticker", lambda s: HistoryTicker(s, stock_returns, fail))


def test_estimate_uses_the_local_index_and_caches(history):
    history()
    est = beta.estimate_beta("tcs.ns")
    assert (est.index, est.raw_beta, est.adjusted_beta, est.observations) == ("^NSEI", pytest.approx(1.5, abs=1e-4), pytest.approx(1.335, abs=1e-3), 260)
    assert HistoryTicker.calls == ["TCS.NS", "^NSEI"] and "Blume-adjusted 1.33" in est.describe() and "^NSEI" in est.describe()
    beta.estimate_beta("TCS.NS")
    assert len(HistoryTicker.calls) == 2                                                       # second call served from cache


def test_no_index_or_data_problem_returns_none_without_guessing(history):
    history()
    assert beta.estimate_beta("X.ZZ") is None and HistoryTicker.calls == []                    # no mapped index: nothing is fetched
    history(fail=True)
    assert beta.estimate_beta("AAPL") is None
    history(stock_returns=MARKET[:40])
    assert beta.estimate_beta("MSFT") is None                                                  # too little history
    assert beta.estimate_beta("AAPL", use_cache=False) is None


# ----------------------------- run_dcf: resolving the WACC inputs ----------------- #
class DcfTicker(RichTicker):
    stock_returns = 1.5 * MARKET
    history_calls = []

    def __init__(self, symbol="AAPL"):
        self.symbol = symbol

    def history(self, **kw):
        DcfTicker.history_calls.append(self.symbol)
        return pd.DataFrame({"Close": closes(MARKET if self.symbol.startswith("^") else self.stock_returns)})


@pytest.fixture
def env(monkeypatch, fixed_now):
    market._CACHE.clear()
    DcfTicker.history_calls = []
    DcfTicker.stock_returns = 1.5 * MARKET
    monkeypatch.setattr(statements.yf, "Ticker", DcfTicker)
    return monkeypatch


def test_table_and_regression_replace_every_default(env):
    r = dcf.run_dcf("AAPL", "fiscal_year")
    w = r.wacc
    assert w.defaults_used == [] and w.source == "capm" and not any(x.startswith("wacc_defaults") for x in r.warnings)
    assert (w.risk_free_rate, w.equity_risk_premium) == (pytest.approx(0.04), pytest.approx(0.05))
    assert w.beta == pytest.approx(1.335, abs=1e-3)                                           # 0.67 x 1.5 + 0.33
    # ke = 4% + 1.335 x 5% = 10.675%; weights E 1250 / D 100 (+ kd 5% after 16.7% tax) -> 10.19%
    assert w.wacc == pytest.approx(0.1019, abs=5e-4)
    assert w.inputs_origin["risk_free_rate"].startswith("table: USD 10-year government yield 4.50% less default spread 0.50%")
    assert w.inputs_origin["equity_risk_premium"].startswith("table: United States equity risk premium 5.00%")
    assert w.inputs_origin["beta"].startswith("regression: 5y 1wk returns vs ^GSPC") and r.assumptions_origin["wacc"] == "derived"
    assert w.stale_inputs == []


def test_caller_values_beat_the_table_and_skip_the_regression(env):
    r = dcf.run_dcf("AAPL", "fiscal_year", risk_free_rate=0.05, equity_risk_premium=0.06, beta=1.2)
    assert r.wacc.inputs_origin == {"risk_free_rate": "override", "equity_risk_premium": "override", "beta": "override"}
    assert (r.wacc.risk_free_rate, r.wacc.equity_risk_premium, r.wacc.beta) == (0.05, 0.06, 1.2)
    assert DcfTicker.history_calls == []                                                       # beta was supplied: nothing fetched
    r2 = dcf.run_dcf("AAPL", "fiscal_year", wacc=0.09)
    assert r2.wacc.source == "override" and r2.wacc.inputs_origin == {} and r2.assumptions_origin["wacc"] == "override"


def test_company_country_decides_the_equity_risk_premium(env):
    class Indian(DcfTicker):
        info = {"financialCurrency": "USD", "country": "India", "longName": "Acme India Ltd"}
    env.setattr(statements.yf, "Ticker", Indian)
    r = dcf.run_dcf("AAPL", "fiscal_year")
    assert r.wacc.equity_risk_premium == pytest.approx(0.0708) and "India" in r.wacc.inputs_origin["equity_risk_premium"]
    assert r.wacc.risk_free_rate == pytest.approx(0.04)                                        # the risk-free rate follows the cash-flow currency


def test_unknown_market_falls_back_to_defaults_and_says_so(env):
    class Yen(DcfTicker):
        info = {"financialCurrency": "JPY"}
    env.setattr(statements.yf, "Ticker", Yen)
    r = dcf.run_dcf("AAPL", "fiscal_year")
    assert r.wacc.defaults_used == ["risk_free_rate", "equity_risk_premium"]
    assert r.wacc.inputs_origin["risk_free_rate"].startswith("default (generic): no table entry for currency 'JPY'")
    assert any(w.startswith("risk_free_not_in_table") for w in r.warnings) and any(w.startswith("erp_not_in_table") for w in r.warnings)
    assert any(w.startswith("wacc_defaults") for w in r.warnings) and r.assumptions_origin["wacc"] == "default"


def test_stale_table_entries_are_reported(env):
    env.setattr(ma, "today", lambda: pd.Timestamp("2027-06-01").date())
    r = dcf.run_dcf("AAPL", "fiscal_year")
    assert r.wacc.stale_inputs == ["risk_free_rate", "equity_risk_premium"]
    assert any(w.startswith("risk_free_stale") for w in r.warnings) and any(w.startswith("erp_stale") for w in r.warnings)
    env.setattr(ma, "today", lambda: pd.Timestamp("2026-03-20").date())                      # 64 days: rf stale, ERP still fresh
    assert dcf.run_dcf("AAPL", "fiscal_year").wacc.stale_inputs == ["risk_free_rate"]


def test_weak_beta_regressions_are_not_used(env):
    DcfTicker.stock_returns = np.random.default_rng(99).normal(0.002, 0.03, 260)              # unrelated to the market
    r = dcf.run_dcf("AAPL", "fiscal_year")
    assert r.wacc.beta == 1.0 and "beta" in r.wacc.defaults_used and "too weak" in r.wacc.inputs_origin["beta"]
    assert any(w.startswith("beta_unreliable") for w in r.warnings)


def test_broken_table_fails_loudly_unless_wacc_is_supplied(env, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(TEST_TABLE.replace("govt_yield = 0.045", "govt_yield = 4.5"))
    env.setenv(ma.ENV_VAR, str(bad))
    with pytest.raises(ValuationError, match="market_assumptions_invalid"):
        dcf.run_dcf("AAPL", "fiscal_year")
    assert dcf.run_dcf("AAPL", "fiscal_year", wacc=0.09).wacc.source == "override"            # nothing needed from the table


def test_wacc_sensitivity_summary(env):
    r = dcf.run_dcf("AAPL", "fiscal_year")
    pts = r.wacc_sensitivity
    assert len(pts) == 5 and pts[2].wacc == r.wacc.wacc and pts[2].value_per_share == r.scenarios["base"].value_per_share
    assert pts[0].value_per_share > pts[2].value_per_share > pts[4].value_per_share           # a lower WACC is worth more
    assert pts[2].upside_vs_price == pytest.approx(pts[2].value_per_share / 50.0 - 1, abs=1e-3)
    env.setattr(statements.yf, "Ticker", type("Adr", (DcfTicker,), {"fast_info": SimpleNamespace(
        last_price=50.0, market_cap=1.25e12, shares=25 * B, currency="EUR")}))
    env.setattr(dcf, "get_fx_rate", lambda base, quote: None)      # no exchange rate available
    market._CACHE.clear()
    assert all(p.upside_vs_price is None for p in dcf.run_dcf("AAPL", "fiscal_year").wacc_sensitivity)

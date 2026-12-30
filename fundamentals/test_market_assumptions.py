"""Tests for the maintained market-assumptions table (shipped data and loader validation)."""
import os
import re
from datetime import date

import pytest

from fundamentals import market_assumptions as ma
from fundamentals.test_fundamentals import TEST_TABLE, mock_yf  # noqa: F401  (autouse: points the env var at a test table)


def write(tmp_path, text, name="t.toml"):
    p = tmp_path / name
    p.write_text(text)
    return p


# ----------------------------- the shipped table --------------------------- #
def test_shipped_table_is_valid_and_seeded(monkeypatch):
    monkeypatch.delenv(ma.ENV_VAR)
    t = ma.load_table()
    assert t.path == ma.DEFAULT_PATH and {"USD", "GBP", "INR"} <= set(t.risk_free) and {"United States", "United Kingdom", "India"} <= set(t.erp)
    assert t.currency_country == {"USD": "United States", "GBP": "United Kingdom", "INR": "India",
                                  "EUR": "Germany", "JPY": "Japan", "TWD": "Taiwan"}
    for cur, rf in t.risk_free.items():
        assert 0.01 < rf.rate < 0.15 and rf.rate == pytest.approx(rf.govt_yield - rf.default_spread) and rf.source
        assert date(2025, 1, 1) < rf.as_of < date(2030, 1, 1)
    for country, e in t.erp.items():
        assert 0.03 < e.total < 0.15 and e.source and date(2025, 1, 1) < e.as_of < date(2030, 1, 1)
        if e.mature is not None and e.country_risk_premium is not None:          # Damodaran: total = mature + country risk premium
            assert e.total == pytest.approx(e.mature + e.country_risk_premium, abs=1e-4), country
    assert t.risk_free["INR"].rate > t.risk_free["USD"].rate and t.erp["India"].total > t.erp["United States"].total
    assert t.market_index["US"] == "^GSPC" and t.market_index[".NS"] == "^NSEI"


# ----------------------------- lookups ------------------------------------- #
def test_lookups():
    assert ma.risk_free_for("usd").currency == "USD" and ma.risk_free_for("JPY") is None and ma.risk_free_for(None) is None
    assert ma.risk_free_for("USD").rate == pytest.approx(0.04)                    # 4.5% yield less a 0.5% default spread
    assert ma.erp_for("India", "USD").country == "India"                          # the company's country wins
    assert ma.erp_for(None, "INR").country == "India"                             # else the currency's home country
    assert ma.erp_for("Narnia", "usd").country == "United States"
    assert ma.erp_for("Narnia", "JPY") is None and ma.erp_for(None, None) is None
    assert ma.index_for("TCS.NS") == "^NSEI" and ma.index_for("tcs.ns") == "^NSEI" and ma.index_for("AAPL") == "^GSPC"
    assert ma.index_for("BRK-B") == "^GSPC" and ma.index_for("X.ZZ") is None


def test_staleness_boundaries():
    assert not ma.is_stale(date(2026, 1, 1), 60, date(2026, 3, 2))                # exactly 60 days old
    assert ma.is_stale(date(2026, 1, 1), 60, date(2026, 3, 3))
    assert ma.is_stale(date(2026, 1, 1), 400, date(2027, 2, 6)) and not ma.is_stale(date(2026, 1, 1), 400, date(2027, 2, 5))


# ----------------------------- loading + validation ------------------------ #
def test_env_var_explicit_path_and_missing_file(tmp_path, monkeypatch):
    other = write(tmp_path, TEST_TABLE.replace("govt_yield = 0.045", "govt_yield = 0.055"), "other.toml")
    assert ma.load_table().risk_free["USD"].govt_yield == 0.045                   # the autouse fixture's table (via env var)
    assert ma.load_table(other).risk_free["USD"].govt_yield == 0.055             # an explicit path wins
    monkeypatch.setenv(ma.ENV_VAR, str(tmp_path / "nope.toml"))
    with pytest.raises(ma.MarketAssumptionsError, match="cannot read"):
        ma.load_table()


def test_edits_are_picked_up_without_restart(tmp_path):
    p = write(tmp_path, TEST_TABLE)
    assert ma.load_table(p).risk_free["INR"].govt_yield == 0.074
    p.write_text(TEST_TABLE.replace("govt_yield = 0.0740", "govt_yield = 0.0700"))
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))              # make the change visible even on coarse clocks
    assert ma.load_table(p).risk_free["INR"].govt_yield == 0.07


@pytest.mark.parametrize("old,new,message", [
    ("govt_yield = 0.045", "govt_yield = 4.5", "'govt_yield' must be a decimal"),                 # percent instead of decimal
    ("default_spread = 0.005", "default_spread = -0.001", "'default_spread' must be a decimal"),
    ("default_spread = 0.005", "default_spread = 0.045", "must be positive"),                     # yield - spread <= 0
    ("govt_yield = 0.045\n", "", "missing 'govt_yield'"),
    ("as_of = 2026-01-15\nsource = \"test table\"\n\n[risk_free.INR]", "as_of = \"2026-01-15\"\nsource = \"test table\"\n\n[risk_free.INR]", "'as_of' must be a TOML date"),
    ("source = \"test table\"\n\n[risk_free.INR]", "source = \"\"\n\n[risk_free.INR]", "'source' must say where"),
    ("total = 0.05\ncountry_risk_premium = 0.0\nmature = 0.05", "total = 5", "'total' must be a decimal"),
    ("INR = \"India\"", "INR = \"Atlantis\"", "has no [erp.\"Atlantis\"] entry"),
])
def test_invalid_tables_are_rejected_with_a_clear_message(tmp_path, old, new, message):
    assert old in TEST_TABLE
    with pytest.raises(ma.MarketAssumptionsError, match=re.escape(message)):
        ma.load_table(write(tmp_path, TEST_TABLE.replace(old, new, 1)))


def test_unparseable_file(tmp_path):
    with pytest.raises(ma.MarketAssumptionsError, match="cannot parse"):
        ma.load_table(write(tmp_path, "this is = not [valid toml"))

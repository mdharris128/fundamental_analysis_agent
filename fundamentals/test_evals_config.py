"""Evaluation configuration: loading, validation and overrides."""
from pathlib import Path

import pytest

from fundamentals.evals import config as ec
from fundamentals.test_fundamentals import mock_yf  # noqa: F401

EXAMPLE = Path(ec.__file__).parent / "example_tickers.toml"


def raw(**kw):
    base = {"eval": {}, "tickers": [{"ticker": "NVDA"}]}
    base.update(kw)
    return base


def test_the_shipped_example_is_valid():
    cfg = ec.load_config(EXAMPLE)
    assert len(cfg.tickers) == 12 and cfg.name == "baseline" and cfg.repeats == 1 and cfg.analyst_timeout == 900 and cfg.pricing is None
    assert {"US large-cap tech", "India", "US bank", "ADR"} <= {t.group for t in cfg.tickers}
    assert [t.ticker for t in cfg.tickers][:2] == ["AAPL", "NVDA"] and "TCS.NS" in {t.ticker for t in cfg.tickers}


def test_defaults_and_normalisation():
    cfg = ec.config_from_dict({"tickers": [{"ticker": " nvda ", "peers": ["amd", "AVGO", "amd"], "dcf_inputs": {"beta": 1.2}, "note": "n"}, {"ticker": "tcs.ns"}]})
    assert (cfg.name, cfg.repeats, cfg.ticker_workers, cfg.max_concurrency, cfg.analyst_timeout, cfg.pricing) == ("eval", 1, 1, None, None, None)
    a, b = cfg.tickers
    assert (a.ticker, a.group, a.peers, a.dcf_inputs, a.note) == ("NVDA", "ungrouped", ("AMD", "AVGO"), {"beta": 1.2}, "n") and b.ticker == "TCS.NS"
    assert b.peers is None and b.dcf_inputs is None


def test_settings_and_pricing():
    cfg = ec.config_from_dict(raw(eval={"name": "x", "repeats": 3, "ticker_workers": 2, "max_concurrency": 2, "analyst_timeout": 30.5,
                                         "pricing": {"input_per_million": 3, "output_per_million": 15, "currency": "EUR"}}))
    assert (cfg.name, cfg.repeats, cfg.ticker_workers, cfg.max_concurrency, cfg.analyst_timeout) == ("x", 3, 2, 2, 30.5)
    assert cfg.pricing == ec.Pricing(3.0, 15.0, "EUR")


@pytest.mark.parametrize("bad,message", [
    ({"tickers": []}, "at least one"),
    ({"tickers": [{"group": "g"}]}, "missing 'ticker'"),
    ({"tickers": [{"ticker": "$$$"}]}, "Invalid ticker"),
    ({"tickers": [{"ticker": "NVDA"}, {"ticker": "nvda"}]}, "duplicate ticker NVDA"),
    ({"tickers": [{"ticker": "NVDA", "tickr": 1}]}, "unknown key"),
    ({"tickers": [{"ticker": "NVDA", "dcf_inputs": {"price_target": 1}}]}, "unknown dcf_inputs"),
    ({"tickers": [{"ticker": "NVDA", "dcf_inputs": {"beta": "high"}}]}, "must be a number"),
    ({"tickers": [{"ticker": "NVDA", "peers": ["???"]}]}, "Invalid ticker"),
    ({"eval": {"repeat": 2}, "tickers": [{"ticker": "NVDA"}]}, "unknown key"),
    ({"eval": {"repeats": 0}, "tickers": [{"ticker": "NVDA"}]}, "repeats must be between 1 and 20"),
    ({"eval": {"repeats": 2.5}, "tickers": [{"ticker": "NVDA"}]}, "must be an integer"),
    ({"eval": {"ticker_workers": 99}, "tickers": [{"ticker": "NVDA"}]}, "ticker_workers must be between"),
    ({"eval": {"max_concurrency": 0}, "tickers": [{"ticker": "NVDA"}]}, "max_concurrency must be at least 1"),
    ({"eval": {"analyst_timeout": 0}, "tickers": [{"ticker": "NVDA"}]}, "analyst_timeout must be at least"),
    ({"eval": {"pricing": {"input_per_million": 3}}, "tickers": [{"ticker": "NVDA"}]}, "missing 'output_per_million'"),
    ({"eval": {"pricing": {"input_per_million": -1, "output_per_million": 1}}, "tickers": [{"ticker": "NVDA"}]}, "must be at least 0"),
    ({"surprise": 1, "tickers": [{"ticker": "NVDA"}]}, "unknown key"),
])
def test_invalid_configs_are_rejected_clearly(bad, message):
    with pytest.raises(ec.EvalConfigError, match=message):
        ec.config_from_dict(bad)


def test_round_trip_through_a_dict_and_a_toml_file(tmp_path):
    cfg = ec.load_config(EXAMPLE)
    assert ec.config_from_dict(cfg.to_dict()) == cfg
    full = ec.config_from_dict(raw(eval={"repeats": 2, "max_concurrency": 3, "analyst_timeout": 60,
                                         "pricing": {"input_per_million": 1, "output_per_million": 2}},
                                   tickers=[{"ticker": "NVDA", "group": "g", "peers": ["AMD"], "dcf_inputs": {"wacc": 0.09}, "note": "n"}]))
    assert ec.config_from_dict(full.to_dict()) == full
    p = tmp_path / "c.toml"
    p.write_text('[eval]\nrepeats = 2\n[[tickers]]\nticker = "KO"\n')
    assert ec.load_config(p).repeats == 2
    with pytest.raises(ec.EvalConfigError, match="cannot read"):
        ec.load_config(tmp_path / "missing.toml")
    p.write_text("not [valid toml")
    with pytest.raises(ec.EvalConfigError, match="cannot read"):
        ec.load_config(p)


def test_overrides_are_applied_and_revalidated():
    cfg = ec.load_config(EXAMPLE)
    out = ec.override(cfg, repeats=3, ticker_workers=None, max_concurrency=2, analyst_timeout=None)
    assert (out.repeats, out.ticker_workers, out.max_concurrency, out.analyst_timeout) == (3, 1, 2, 900)      # None leaves a setting alone
    with pytest.raises(ec.EvalConfigError, match="repeats must be between"):
        ec.override(cfg, repeats=0)

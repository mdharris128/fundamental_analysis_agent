"""Beta from data: regress the stock's weekly returns on its local benchmark index (5 years), then apply the Blume
adjustment (2/3 raw + 1/3 market beta of 1). The index comes from the ticker's exchange suffix (market_assumptions.toml);
no mapped index, too little history, or any data problem returns None (callers then fall back, never guess).
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from pydantic import BaseModel

from . import market_assumptions as ma
from . import statements as st
from .single_flight import single_flight

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 3600
MIN_OBSERVATIONS = 104       # two years of weekly returns
_CACHE: dict[tuple[str, str], tuple[float, "BetaEstimate"]] = {}


class BetaEstimate(BaseModel):
    ticker: str
    index: str
    raw_beta: float
    adjusted_beta: float
    r_squared: float
    std_error: float
    observations: int
    period: str = "5y"
    interval: str = "1wk"

    def describe(self) -> str:
        return (f"regression: {self.period} {self.interval} returns vs {self.index}; raw {self.raw_beta:.2f}, "
                f"Blume-adjusted {self.adjusted_beta:.2f}, R-squared {self.r_squared:.2f}, n={self.observations}")


def _by_week(close: pd.Series) -> pd.Series:
    """Re-index a price series by calendar week so stock and index bars line up even if their dates differ by a day."""
    close = close.dropna()
    idx = pd.DatetimeIndex(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = pd.Series(close.to_numpy(dtype=float), index=idx.to_period("W"))
    return out[~out.index.duplicated(keep="last")]


def regress_beta(stock_close: pd.Series, market_close: pd.Series, min_obs: int = MIN_OBSERVATIONS) -> Optional[tuple[float, float, float, int]]:
    """OLS slope of stock returns on market returns. Returns (raw beta, R-squared, standard error, observations) or None."""
    both = pd.concat([_by_week(stock_close), _by_week(market_close)], axis=1, join="inner").dropna()
    rets = both.pct_change().dropna()
    n = len(rets)
    if n < min_obs:
        return None
    rs, rm = rets.iloc[:, 0].to_numpy(), rets.iloc[:, 1].to_numpy()
    var_m = float(np.var(rm, ddof=1))
    if var_m <= 0 or float(np.var(rs, ddof=1)) <= 0:
        return None
    beta = float(np.cov(rs, rm, ddof=1)[0, 1] / var_m)
    r2 = float(np.corrcoef(rs, rm)[0, 1] ** 2)
    se = float(np.sqrt(max(1 - r2, 0.0) / (n - 2)) * np.std(rs, ddof=1) / np.std(rm, ddof=1))
    return beta, r2, se, n


@single_flight
def estimate_beta(ticker: str, *, period: str = "5y", interval: str = "1wk", min_obs: int = MIN_OBSERVATIONS,
                  use_cache: bool = True) -> Optional[BetaEstimate]:
    """Blume-adjusted beta vs the ticker's local index, or None if it can't be estimated."""
    ticker = st.normalize_ticker(ticker)
    index = ma.index_for(ticker)           # may raise MarketAssumptionsError: a broken table should be loud
    if index is None:
        return None
    key = (ticker, index)
    if use_cache and key in _CACHE and time.time() - _CACHE[key][0] < CACHE_TTL_SECONDS:
        return _CACHE[key][1]
    try:
        stock = yf.Ticker(ticker).history(period=period, interval=interval)["Close"]
        market = yf.Ticker(index).history(period=period, interval=interval)["Close"]
        fit = regress_beta(stock, market, min_obs)
    except Exception as exc:  # yfinance raises assorted network/parse errors
        logger.warning("%s: beta estimation failed (%s)", ticker, exc)
        return None
    if fit is None:
        return None
    raw, r2, se, n = fit
    est = BetaEstimate(ticker=ticker, index=index, raw_beta=round(raw, 4), adjusted_beta=round(0.67 * raw + 0.33, 4),
                       r_squared=round(r2, 4), std_error=round(se, 4), observations=n, period=period, interval=interval)
    if use_cache:
        _CACHE[key] = (time.time(), est)
    return est

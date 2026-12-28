"""Maintained market assumptions for discount rates: risk-free rates by currency, equity risk premiums by country,
and the benchmark index used to estimate beta. The data lives in data/market_assumptions.toml (every number has a
source and an as_of date); set FUNDAMENTALS_MARKET_ASSUMPTIONS to use another file. Stale entries are flagged by callers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Optional

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ENV_VAR = "FUNDAMENTALS_MARKET_ASSUMPTIONS"
DEFAULT_PATH = Path(__file__).parent / "data" / "market_assumptions.toml"
RF_MAX_AGE_DAYS = 60
ERP_MAX_AGE_DAYS = 400
_CACHE: dict[tuple[str, int], "Table"] = {}


class MarketAssumptionsError(Exception):
    """The market assumptions file is missing or invalid."""


@dataclass(frozen=True)
class RiskFree:
    currency: str
    govt_yield: float
    default_spread: float
    as_of: date
    source: str

    @property
    def rate(self) -> float:
        """Risk-free rate = government bond yield minus the government's default spread."""
        return self.govt_yield - self.default_spread


@dataclass(frozen=True)
class Erp:
    country: str
    total: float
    country_risk_premium: Optional[float]
    mature: Optional[float]
    as_of: date
    source: str


@dataclass(frozen=True)
class TerminalGrowth:
    currency: str
    rate: float
    as_of: date
    source: str


@dataclass(frozen=True)
class Table:
    risk_free: dict[str, RiskFree]
    erp: dict[str, Erp]
    currency_country: dict[str, str]
    market_index: dict[str, str]
    path: Path
    terminal_growth: dict[str, TerminalGrowth]


def today() -> date:  # separate function so tests can pin the date
    return date.today()


def is_stale(as_of: date, max_age_days: int, now: Optional[date] = None) -> bool:
    return ((now or today()) - as_of).days > max_age_days


# ----------------------------- loading + validation ------------------------ #
def _fail(where: str, problem: str) -> MarketAssumptionsError:
    return MarketAssumptionsError(f"{where}: {problem}")


def _number(entry: dict, key: str, where: str, lo: float, hi: float, required: bool = True) -> Optional[float]:
    if key not in entry:
        if required:
            raise _fail(where, f"missing '{key}'")
        return None
    v = entry[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise _fail(where, f"'{key}' must be a decimal between {lo} and {hi} (0.05 = 5%), got {v!r}")
    return float(v)


def _meta(entry: dict, where: str) -> tuple[date, str]:
    as_of, source = entry.get("as_of"), entry.get("source")
    if not isinstance(as_of, date):
        raise _fail(where, f"'as_of' must be a TOML date such as 2026-01-05, got {as_of!r}")
    if not isinstance(source, str) or not source.strip():
        raise _fail(where, "'source' must say where the number came from")
    return as_of, source.strip()


def _parse(raw: dict[str, Any], path: Path) -> Table:
    risk_free: dict[str, RiskFree] = {}
    for cur, e in (raw.get("risk_free") or {}).items():
        where = f"risk_free.{cur}"
        y = _number(e, "govt_yield", where, 0.0, 0.5)
        s = _number(e, "default_spread", where, 0.0, 0.5)
        if y - s <= 0:  # type: ignore[operator]
            raise _fail(where, "govt_yield minus default_spread must be positive")
        as_of, source = _meta(e, where)
        risk_free[cur.upper()] = RiskFree(cur.upper(), y, s, as_of, source)  # type: ignore[arg-type]

    erp: dict[str, Erp] = {}
    for country, e in (raw.get("erp") or {}).items():
        where = f"erp.{country}"
        total = _number(e, "total", where, 0.0, 0.6)
        as_of, source = _meta(e, where)
        erp[country] = Erp(country, total, _number(e, "country_risk_premium", where, 0.0, 0.5, False),  # type: ignore[arg-type]
                           _number(e, "mature", where, 0.0, 0.2, False), as_of, source)

    currency_country = {str(k).upper(): str(v) for k, v in (raw.get("currency_country") or {}).items()}
    for cur, country in currency_country.items():
        if country not in erp:
            raise _fail(f"currency_country.{cur}", f"country '{country}' has no [erp.\"{country}\"] entry")
    market_index = {str(k).upper(): str(v) for k, v in (raw.get("market_index") or {}).items()}
    growth: dict[str, TerminalGrowth] = {}
    for cur, e in (raw.get("terminal_growth") or {}).items():
        where = f"terminal_growth.{cur}"
        rate = _number(e, "rate", where, 0.0, 0.08)
        as_of, source = _meta(e, where)
        growth[cur.upper()] = TerminalGrowth(cur.upper(), rate, as_of, source)  # type: ignore[arg-type]
    return Table(risk_free, erp, currency_country, market_index, path, growth)


def load_table(path: Optional[Path | str] = None) -> Table:
    """Load and validate the assumptions (explicit path, else $FUNDAMENTALS_MARKET_ASSUMPTIONS, else the bundled file).

    Cached per file modification time, so edits take effect without restarting.
    """
    p = Path(path or os.environ.get(ENV_VAR) or DEFAULT_PATH)
    try:
        key = (str(p.resolve()), p.stat().st_mtime_ns)
    except OSError as exc:
        raise MarketAssumptionsError(f"cannot read {p}: {exc}") from exc
    if key not in _CACHE:
        try:
            raw = tomllib.loads(p.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise MarketAssumptionsError(f"cannot parse {p}: {exc}") from exc
        try:
            _CACHE[key] = _parse(raw, p)
        except MarketAssumptionsError as exc:
            raise MarketAssumptionsError(f"{p.name}: {exc}") from exc
    return _CACHE[key]


# ----------------------------- lookups ------------------------------------- #
def risk_free_for(currency: Optional[str], table: Optional[Table] = None) -> Optional[RiskFree]:
    return (table or load_table()).risk_free.get((currency or "").upper()) if currency else None


def terminal_growth_for(currency: Optional[str], table: Optional[Table] = None) -> Optional[TerminalGrowth]:
    return (table or load_table()).terminal_growth.get((currency or "").upper()) if currency else None


def erp_for(country: Optional[str], currency: Optional[str], table: Optional[Table] = None) -> Optional[Erp]:
    """ERP for the company's country; falls back to the home country of the reporting currency."""
    t = table or load_table()
    if country and country in t.erp:
        return t.erp[country]
    home = t.currency_country.get((currency or "").upper())
    return t.erp.get(home) if home else None


def index_for(ticker: str, table: Optional[Table] = None) -> Optional[str]:
    """Benchmark index for a Yahoo ticker, from its exchange suffix ('TCS.NS' -> '^NSEI'; no suffix -> the US index)."""
    t = table or load_table()
    key = ticker[ticker.rfind("."):].upper() if "." in ticker else "US"
    return t.market_index.get(key)

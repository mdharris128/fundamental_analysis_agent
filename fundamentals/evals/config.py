"""Evaluation configuration: which tickers to run, how, and (optionally) what the model costs. Loaded from TOML."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from ..agents.valuation_agent import ALLOWED_DCF_INPUTS
from ..statements import normalize_ticker

EVAL_KEYS = {"name", "repeats", "ticker_workers", "max_concurrency", "analyst_timeout", "pricing"}
TICKER_KEYS = {"ticker", "group", "peers", "dcf_inputs", "note"}
PRICING_KEYS = {"input_per_million", "output_per_million", "currency"}


class EvalConfigError(Exception):
    """The evaluation configuration is invalid."""


@dataclass(frozen=True)
class TickerSpec:
    ticker: str
    group: str = "ungrouped"
    peers: Optional[tuple[str, ...]] = None
    dcf_inputs: Optional[dict[str, float]] = None
    note: str = ""


@dataclass(frozen=True)
class Pricing:
    """What one million tokens cost, from your own price list (nothing is assumed)."""

    input_per_million: float
    output_per_million: float
    currency: str = "USD"


@dataclass(frozen=True)
class EvalConfig:
    tickers: tuple[TickerSpec, ...]
    name: str = "eval"
    repeats: int = 1                              # runs per ticker (2+ enables the stability metrics)
    ticker_workers: int = 1                       # tickers processed at the same time
    max_concurrency: Optional[int] = None         # analysts running at once, per ticker (None = all four)
    analyst_timeout: Optional[float] = None       # seconds to wait for one analyst
    pricing: Optional[Pricing] = None

    def to_dict(self) -> dict[str, Any]:
        eval_: dict[str, Any] = {"name": self.name, "repeats": self.repeats, "ticker_workers": self.ticker_workers}
        if self.max_concurrency is not None:
            eval_["max_concurrency"] = self.max_concurrency
        if self.analyst_timeout is not None:
            eval_["analyst_timeout"] = self.analyst_timeout
        if self.pricing is not None:
            eval_["pricing"] = {"input_per_million": self.pricing.input_per_million, "output_per_million": self.pricing.output_per_million,
                                "currency": self.pricing.currency}
        tickers = []
        for t in self.tickers:
            d: dict[str, Any] = {"ticker": t.ticker, "group": t.group}
            if t.peers:
                d["peers"] = list(t.peers)
            if t.dcf_inputs:
                d["dcf_inputs"] = dict(t.dcf_inputs)
            if t.note:
                d["note"] = t.note
            tickers.append(d)
        return {"eval": eval_, "tickers": tickers}


def _number(value: Any, where: str, *, minimum: float, integer: bool = False, maximum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (integer and int(value) != value):
        raise EvalConfigError(f"{where} must be {'an integer' if integer else 'a number'}, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        raise EvalConfigError(f"{where} must be between {minimum:g} and {maximum:g}, got {value!r}" if maximum is not None
                              else f"{where} must be at least {minimum:g}, got {value!r}")
    return int(value) if integer else float(value)


def _reject_unknown(table: dict, allowed: set, where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise EvalConfigError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def config_from_dict(raw: dict[str, Any]) -> EvalConfig:
    """Validate a config dictionary (the structure of the TOML file) and build the EvalConfig."""
    _reject_unknown(raw, {"eval", "tickers"}, "config")
    e = raw.get("eval") or {}
    _reject_unknown(e, EVAL_KEYS, "[eval]")
    pricing = None
    if "pricing" in e:
        p = e["pricing"]
        _reject_unknown(p, PRICING_KEYS, "[eval.pricing]")
        for key in ("input_per_million", "output_per_million"):
            if key not in p:
                raise EvalConfigError(f"[eval.pricing]: missing '{key}'")
        pricing = Pricing(_number(p["input_per_million"], "[eval.pricing] input_per_million", minimum=0),
                          _number(p["output_per_million"], "[eval.pricing] output_per_million", minimum=0), str(p.get("currency", "USD")))

    entries = raw.get("tickers")
    if not isinstance(entries, list) or not entries:
        raise EvalConfigError("config needs at least one [[tickers]] entry")
    specs, seen = [], set()
    for i, t in enumerate(entries, 1):
        where = f"[[tickers]] #{i}"
        _reject_unknown(t, TICKER_KEYS, where)
        if "ticker" not in t:
            raise EvalConfigError(f"{where}: missing 'ticker'")
        try:
            ticker = normalize_ticker(str(t["ticker"]))
            peers = tuple(dict.fromkeys(normalize_ticker(str(p)) for p in t["peers"])) if t.get("peers") else None
        except ValueError as exc:
            raise EvalConfigError(f"{where}: {exc}") from exc
        if ticker in seen:
            raise EvalConfigError(f"{where}: duplicate ticker {ticker}")
        seen.add(ticker)
        dcf = t.get("dcf_inputs")
        if dcf is not None:
            bad = sorted(set(dcf) - set(ALLOWED_DCF_INPUTS))
            if bad:
                raise EvalConfigError(f"{where}: unknown dcf_inputs {bad}; allowed: {list(ALLOWED_DCF_INPUTS)}")
            dcf = {k: _number(v, f"{where} dcf_inputs.{k}", minimum=-1.0) for k, v in dcf.items()}
        specs.append(TickerSpec(ticker, str(t.get("group", "ungrouped")), peers, dcf or None, str(t.get("note", ""))))

    return EvalConfig(
        tickers=tuple(specs), name=str(e.get("name", "eval")),
        repeats=_number(e.get("repeats", 1), "[eval] repeats", minimum=1, maximum=20, integer=True),            # type: ignore[arg-type]
        ticker_workers=_number(e.get("ticker_workers", 1), "[eval] ticker_workers", minimum=1, maximum=16, integer=True),  # type: ignore[arg-type]
        max_concurrency=_number(e["max_concurrency"], "[eval] max_concurrency", minimum=1, integer=True) if "max_concurrency" in e else None,  # type: ignore[arg-type]
        analyst_timeout=_number(e["analyst_timeout"], "[eval] analyst_timeout", minimum=0.001) if "analyst_timeout" in e else None,
        pricing=pricing,
    )


def load_config(path: Path | str) -> EvalConfig:
    p = Path(path)
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalConfigError(f"cannot read {p}: {exc}") from exc
    return config_from_dict(raw)


def override(config: EvalConfig, **changes: Any) -> EvalConfig:
    """Apply command-line overrides (None means 'leave as is') and re-validate."""
    changes = {k: v for k, v in changes.items() if v is not None}
    return config_from_dict(replace(config, **changes).to_dict())

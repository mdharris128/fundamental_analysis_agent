"""Reuse recent analyst reports and briefs instead of paying for them again.

One JSON file per entry under .cache/reports (or $FUNDAMENTALS_CACHE_DIR). Each analyst has its own time to live, because
news moves in hours and financial statements in months. An entry is also ignored once its inputs change: caller peers and
DCF inputs, the saved peer set, the model id, or any code or assumptions file of this package.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)
ENV_VAR = "FUNDAMENTALS_CACHE_DIR"
PACKAGE = Path(__file__).resolve().parent
TTL_HOURS = {"news_sentiment": 3.0, "valuation": 6.0, "financial_health": 24.0, "risk": 24.0, "brief": 24.0}


def fingerprint() -> str:
    """Changes whenever the package's code or bundled data changes."""
    h = hashlib.sha256()
    files = [p for p in PACKAGE.rglob("*") if p.suffix in (".py", ".toml") and not p.name.startswith("test_")]
    override = os.environ.get("FUNDAMENTALS_MARKET_ASSUMPTIONS")
    for p in sorted(files) + ([Path(override)] if override and Path(override).exists() else []):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


class ReportCache:
    def __init__(self, path: Optional[Path | str] = None, *, max_age_hours: Optional[float] = None, refresh: bool = False,
                 clock: Callable[[], float] = time.time):
        self.path = Path(path or os.environ.get(ENV_VAR) or PACKAGE.parent / ".cache" / "reports")
        self.max_age_hours, self.refresh, self.clock = max_age_hours, refresh, clock
        self.reused: dict[str, float] = {}      # kind -> age in hours, for telling the user

    def _file(self, ticker: str, kind: str, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in ".-" else "_" for c in ticker)
        return self.path / f"{safe}__{kind}__{key}.json"

    def get(self, ticker: str, kind: str, key: str, cls: type[BaseModel]) -> Optional[Any]:
        if self.refresh:
            return None
        ttl = TTL_HOURS[kind] if self.max_age_hours is None else min(TTL_HOURS[kind], self.max_age_hours)
        try:
            entry = json.loads(self._file(ticker, kind, key).read_text(encoding="utf-8"))
            age = (self.clock() - entry["saved_at"]) / 3600
            if age >= ttl:
                return None
            report = cls.model_validate(entry["report"])
        except (OSError, ValueError, KeyError, TypeError, ValidationError):
            return None                          # missing or unreadable: compute it again
        self.reused[kind] = age
        return report

    def put(self, ticker: str, kind: str, key: str, report: BaseModel) -> None:
        data = report.model_dump(mode="json")
        if "usage" in data:
            data["usage"] = None                 # a reused report costs no tokens
        target = self._file(ticker, kind, key)
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps({"saved_at": self.clock(), "report": data}), encoding="utf-8")
            os.replace(tmp, target)
        except OSError as exc:
            logger.warning("could not write the report cache: %s", exc)


def worth_keeping(report: Any) -> bool:
    """A report without a rating, or with a failed news call, is often a passing data or network problem: do not keep it."""
    return getattr(report, "rating", None) is not None and not any("news call for tab" in f for f in getattr(report, "flags", []))

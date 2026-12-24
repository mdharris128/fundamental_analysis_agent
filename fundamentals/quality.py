"""Data-quality report: which fields are missing, where, and do the statements agree?

Purpose: feed the agent's verifier stage and let it tell "the company doesn't report this"
from "the data source dropped it". The report states facts and gives hints; it does not guess values.
A null/missing field always means "not reported", never zero.
"""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from . import statements as st

NOTES = (
    "Null/missing means not reported, never zero. Patterns are hints, not proof: confirm borderline "
    "cases against the filing (SEC EDGAR) before drawing conclusions."
)

Status = Literal["complete", "partial", "all_null", "not_returned"]
Pattern = Literal["newest_missing", "oldest_missing", "interior"]

_HINTS = {
    "not_returned": "The data source returned no row for this line: the company may not report it, or the source's label changed.",
    "all_null": "Row exists but is empty for every period: most likely not reported by the company.",
    "newest_missing": "Reported in older periods but not the newest: line may have been discontinued or folded into another "
                      "line (e.g. Alphabet's inventory after 2022), or the latest filing isn't loaded yet.",
    "oldest_missing": "Missing for the oldest periods: likely a source history limit or a line introduced later.",
    "interior": "Gaps in the middle of the series: likely a line reported only in some years.",
}

BALANCE_TOLERANCE = 0.02   # |assets - (liabilities + equity)| / assets
FCF_TOLERANCE = 0.01       # |reported FCF - (CFO + capex)| / |CFO|
MAX_AGE_DAYS = {"annual": 460, "quarterly": 200}


def _now() -> pd.Timestamp:  # separate function so tests can pin the date
    return pd.Timestamp.now()


# ----------------------------- models -------------------------------------- #
class FieldCoverage(BaseModel):
    field: str
    status: Status
    required: bool
    periods_present: int
    periods_total: int
    missing_periods: list[date] = Field(
        default_factory=list, description="Only listed for partial fields; all/none-returned fields lack every period."
    )
    pattern: Optional[Pattern] = Field(None, description="Where the gaps sit (partial fields only).")


class StatementQuality(BaseModel):
    kind: str
    available: bool
    error: Optional[str] = None
    periods: list[date] = Field(default_factory=list)
    complete_fields: list[str] = Field(default_factory=list)
    gaps: list[FieldCoverage] = Field(default_factory=list, description="Only fields that are not fully populated.")
    required_missing: list[str] = Field(default_factory=list)


class Check(BaseModel):
    name: str
    status: Literal["pass", "fail", "skipped"]
    detail: str


class DataQualityReport(BaseModel):
    ticker: str
    period: Literal["annual", "quarterly"]
    as_of: str
    passed: bool = Field(..., description="True only if there are no warnings.")
    warnings: list[str]
    statements: dict[str, StatementQuality]
    checks: list[Check]
    legend: dict[str, str] = Field(
        default_factory=dict, description="Meaning of each status/pattern value used in the gaps above."
    )
    notes: str = NOTES


# ----------------------------- coverage ------------------------------------ #
def _pattern(missing: list[int], n: int) -> Pattern:
    k = len(missing)  # index 0 = newest period
    if missing == list(range(k)):
        return "newest_missing"
    if missing == list(range(n - k, n)):
        return "oldest_missing"
    return "interior"


def _coverage(spec: st.StatementSpec, df: pd.DataFrame) -> StatementQuality:
    n = len(df)
    dates = [d.date() for d in df.index]
    complete: list[str] = []
    gaps: list[FieldCoverage] = []

    for field in spec.fields.values():
        required = field in spec.required
        if field not in df.columns:
            status, pattern, present = "not_returned", None, [False] * n
        else:
            present = df[field].notna().tolist()
            if all(present):
                complete.append(field)
                continue
            if not any(present):
                status, pattern = "all_null", None
            else:
                status = "partial"
                pattern = _pattern([i for i, p in enumerate(present) if not p], n)
        gaps.append(FieldCoverage(
            field=field, status=status, required=required,
            periods_present=sum(present), periods_total=n,
            missing_periods=[d for d, p in zip(dates, present) if not p] if status == "partial" else [],
            pattern=pattern,
        ))

    required_missing = [g.field for g in gaps if g.required and g.status in ("not_returned", "all_null")]
    return StatementQuality(
        kind=spec.kind, available=True, periods=dates,
        complete_fields=complete, gaps=gaps, required_missing=required_missing,
    )


# ----------------------------- cross-checks -------------------------------- #
def _check_balance_identity(bs: Optional[pd.DataFrame]) -> Check:
    name, need = "balance_identity", ["total_assets", "total_liabilities", "stockholders_equity"]
    if bs is None or not set(need) <= set(bs.columns) or bs[need].dropna().empty:
        return Check(name=name, status="skipped", detail="Balance sheet fields unavailable.")
    sub = bs[need].dropna()
    gap = ((sub["total_assets"] - sub["total_liabilities"] - sub["stockholders_equity"]).abs()
           / sub["total_assets"].abs())
    bad = gap[gap > BALANCE_TOLERANCE]
    if bad.empty:
        return Check(name=name, status="pass", detail=f"Assets = liabilities + equity within {BALANCE_TOLERANCE:.0%} for all periods.")
    return Check(name=name, status="fail", detail=(
        "Assets differ from liabilities + equity by more than "
        f"{BALANCE_TOLERANCE:.0%} in: " + ", ".join(f"{d.date()} ({v:.1%})" for d, v in bad.items())
        + ". Could be minority interest or a bad line mapping."))


def _check_fcf_identity(cf: Optional[pd.DataFrame]) -> Check:
    name, need = "fcf_identity", ["operating_cash_flow", "capital_expenditure", "free_cash_flow"]
    if cf is None or not set(need) <= set(cf.columns) or cf[need].dropna().empty:
        return Check(name=name, status="skipped", detail="Cash flow fields unavailable.")
    sub = cf[need].dropna()
    gap = ((sub["free_cash_flow"] - (sub["operating_cash_flow"] + sub["capital_expenditure"])).abs()
           / sub["operating_cash_flow"].abs().clip(lower=1))
    bad = gap[gap > FCF_TOLERANCE]
    if bad.empty:
        return Check(name=name, status="pass", detail="Free cash flow = operating cash flow + capex for all periods.")
    return Check(name=name, status="fail", detail=(
        "Free cash flow doesn't equal operating cash flow + capex in: " + ", ".join(str(d.date()) for d in bad.index)))


def _check_period_alignment(frames: dict[str, Optional[pd.DataFrame]]) -> Check:
    name = "period_alignment"
    sets = {k: set(df.index) for k, df in frames.items() if df is not None}
    if len(sets) < 2:
        return Check(name=name, status="skipped", detail="Fewer than two statements available.")
    common = set.intersection(*sets.values())
    union = set.union(*sets.values())
    if common == union:
        return Check(name=name, status="pass", detail="All statements cover the same period-end dates.")
    diffs = {k: sorted(str(d.date()) for d in union - s) for k, s in sets.items() if union - s}
    return Check(name=name, status="fail", detail=f"Statements cover different periods; missing per statement: {diffs}.")


def _check_freshness(frames: dict[str, Optional[pd.DataFrame]], period: str) -> Check:
    name = "freshness"
    newest = [df.index.max() for df in frames.values() if df is not None and len(df)]
    if not newest:
        return Check(name=name, status="skipped", detail="No data.")
    latest = max(newest)
    age = (_now() - latest).days
    limit = MAX_AGE_DAYS[period]
    if age <= limit:
        return Check(name=name, status="pass", detail=f"Latest period ends {latest.date()} ({age} days old).")
    return Check(name=name, status="fail", detail=(
        f"Latest period ends {latest.date()} ({age} days old, limit {limit}): data may be stale, "
        "or the company stopped filing/was delisted."))


# ----------------------------- public API ---------------------------------- #
def get_data_quality_report(ticker: str, period: st.Period = "annual", max_periods: int = 4) -> DataQualityReport:
    """Build a data-quality report across income statement, balance sheet and cash flow."""
    ticker = st.normalize_ticker(ticker)
    getters = {
        "income_statement": st.get_income_statement,
        "balance_sheet": st.get_balance_sheet,
        "cash_flow": st.get_cash_flow,
    }
    frames: dict[str, Optional[pd.DataFrame]] = {}
    statements: dict[str, StatementQuality] = {}
    warnings: list[str] = []

    for kind, fn in getters.items():
        try:
            df = fn(ticker, period, max_periods)
        except st.FinancialDataError as exc:
            frames[kind] = None
            statements[kind] = StatementQuality(kind=kind, available=False, error=str(exc))
            warnings.append(f"{kind}: unavailable ({exc})")
            continue
        frames[kind] = df
        statements[kind] = _coverage(st.SPECS[kind], df)
        if statements[kind].required_missing:
            warnings.append(f"{kind}: required field(s) not reported: {', '.join(statements[kind].required_missing)}")

    if all(df is None for df in frames.values()):
        raise st.FinancialDataError(f"No statements available for '{ticker}'.")

    checks = [
        _check_balance_identity(frames["balance_sheet"]),
        _check_fcf_identity(frames["cash_flow"]),
        _check_period_alignment(frames),
        _check_freshness(frames, period),
    ]
    warnings += [f"{c.name}: {c.detail}" for c in checks if c.status == "fail"]

    used = {(g.pattern or g.status) for sq in statements.values() for g in sq.gaps}
    return DataQualityReport(
        legend={k: _HINTS[k] for k in _HINTS if k in used},
        ticker=ticker, period=period,
        as_of=pd.Timestamp.now(tz="UTC").isoformat(),
        passed=not warnings, warnings=warnings, statements=statements, checks=checks,
    )

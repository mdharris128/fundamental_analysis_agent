"""Re-check a finished run's brief against its analysts' reports with the *current* figure checker, without any model call.

The run artifacts keep every analyst report and the brief, so the data the synthesis step saw can be rebuilt and the checker
(or the metrics) improved and applied to runs that were already paid for.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Optional

from ..agents import financial_data_agent as fa
from ..agents import news_sentiment_agent as na
from ..agents import risk_agent as ra
from ..agents import synthesis_agent as sa
from ..agents import valuation_agent as va

REPORT_MODELS = {"financial_health": fa.FinancialAnalysis, "news_sentiment": na.NewsSentimentAssessment,
                 "risk": ra.RiskAssessment, "valuation": va.ValuationAssessment}


def rebuild(rec: dict[str, Any]) -> Optional[tuple[sa.SynthesisDraft, dict]]:
    """The brief (as its draft) and the bundle of analyst data the synthesis agent was given; None if the artifact can't be rebuilt."""
    try:
        reports = rec.get("reports") or {}
        analysts = {n: (REPORT_MODELS[n].model_validate(reports[n]) if reports.get(n) else None) for n in sa.ANALYSTS}
        brief = rec["brief"]
        bundle = sa.build_bundle(
            rec["ticker"], analysts, rec.get("errors") or {}, [sa.Signal(**s) for s in brief["signals"]],
            [sa.Conflict(**c) for c in brief["conflicts"]], brief["agreement"], date.fromisoformat(str(brief["as_of"])[:10]))
        return sa.InvestmentBrief.model_validate(brief), bundle
    except Exception:                                  # an artifact from an older version of the models: skip it, don't crash the report
        return None


def regrade_figures(rec: dict[str, Any], limit: int = 200) -> Optional[tuple[list[str], list[str]]]:
    """(ungrounded, reformatted) figures in this run's brief under the current checker, or None if it can't be rebuilt."""
    rebuilt = rebuild(rec)
    if rebuilt is None:
        return None
    draft, bundle = rebuilt
    return sa.find_figures(sa._texts(draft), bundle, limit)


def figure_context(rec: dict[str, Any], figure: str, before: int = 50, after: int = 30) -> str:
    """The words around the first occurrence of `figure` in the brief, so a flagged figure can be judged at a glance."""
    rebuilt = rebuild(rec)
    if rebuilt is None:
        return ""
    for text in sa._texts(rebuilt[0]):
        i = text.find(figure)
        if i >= 0:
            return ("..." if i > before else "") + " ".join(text[max(0, i - before): i + len(figure) + after].split()) + "..."
    return ""

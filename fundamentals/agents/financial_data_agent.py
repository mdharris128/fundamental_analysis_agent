"""FinancialDataAgent: analyse a company's reported financials and rate its financial health.

Built with the AWS Strands Agents SDK on Amazon Bedrock. Tools: get_income_statement, get_balance_sheet,
get_cash_flow, compute_ratios. Output is a validated `FinancialAnalysis` (rating + analysis text + four
evidence-backed pillar assessments) that a synthesis agent can consume directly.

    uv run financial-agent NVDA            # markdown report
    uv run financial-agent NVDA --json     # structured JSON
"""
from __future__ import annotations

import sys
from datetime import date
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, model_validator
from strands import Agent

from ..statements import normalize_ticker
from ._common import MODEL_ID, REGION, AgentError, apply_tool_coverage, build_agent, model_id_of, run_structured_with_usage, Usage
from .strands_tools import compute_ratios, get_balance_sheet, get_cash_flow, get_income_statement

FINANCIAL_TOOLS = ("get_income_statement", "get_balance_sheet", "get_cash_flow", "compute_ratios")

HealthRating = Literal["STRONG", "SOLID", "MIXED", "WEAK"]
Confidence = Literal["low", "medium", "high"]
PillarLevel = Literal["strong", "adequate", "mixed", "weak", "unclear"]
Source = Literal["get_income_statement", "get_balance_sheet", "get_cash_flow", "compute_ratios"]

SYSTEM_PROMPT = """\
You are FinancialDataAgent, a fundamental analyst. You assess a listed company's FINANCIAL HEALTH from its reported
statements and computed ratios. You do not give investment advice, price targets or buy/sell views, and you do not
assess valuation, stock price, news or event risk.

## Procedure
1. get_income_statement(ticker, period="annual", max_periods=4)
2. get_balance_sheet(ticker, period="annual", max_periods=4)
3. get_cash_flow(ticker, period="annual", max_periods=4)
4. compute_ratios(ticker): trailing-twelve-month (TTM) ratios. Read its `warnings`, `not_computed` and `data_quality`
   fields and let them lower your confidence where relevant.
5. Assess the four pillars, rate overall financial health, and report using the structured output.
Call all four tools. If a tool returns ok=false, record that under data_gaps and continue with what you have.

## Ground rules
- Every number you cite must come from tool output. Never recall or estimate figures from memory.
- Do not do your own arithmetic. Use the derived fields the tools provide (margins, growth, net_debt, current_ratio,
  debt_to_equity, fcf_growth_yoy, CAGR, cash_conversion, ...). To describe a change between periods, quote both
  values or the tool's growth field instead of computing a new figure.
- Null or absent means "not reported", NOT zero. Do not judge a pillar from a missing value; list it under data_gaps.
- Statement values are raw currency units (not millions). Write them readably (for example "215.9B USD") and say
  which fiscal period each figure covers. Ratios are decimals (0.25 = 25%): write percentages; multiples as "x".
- Say which basis each number uses: annual fiscal-year statements or the TTM ratios. Do not mix them without saying so.
- Banks, insurers and REITs are not comparable on these metrics: say so and lower confidence.
- Stay in scope: financial health only, from the data. No forecasts, no valuation, no advice.
- Be balanced: for each pillar, report both strengths and weaknesses where they exist.

## The four pillars
- profitability: gross/operating/net margin levels and direction across years; ROE, ROA, ROIC; consistency; losses.
- growth: revenue growth and CAGR, earnings/EPS/FCF growth; acceleration or slowdown; consistency; small-base effects.
- balance_sheet: leverage (debt/equity, net debt/EBITDA, interest coverage), liquidity (current and quick ratio),
  net cash or net debt, equity trend, working capital.
- cash_flow: operating cash flow trend, free cash flow and FCF margin, cash conversion (CFO / net income),
  capex intensity, stock-based compensation, buybacks and dividends relative to FCF, debt issued or repaid.

Reference heuristics (adjust for the industry and say when you do): net debt/EBITDA above 3x or interest coverage
below 3x is a weakness; net cash is a strength. A current ratio below 1.0 deserves a note (some models run lower).
Cash conversion near or above 0.9 is healthy; persistently below 0.8 is a flag. Negative operating margin, net losses
or negative FCF are significant weaknesses. Double-digit revenue growth is a strength unless it is shrinking fast.

## Rating scale (overall financial health)
STRONG: strong on most pillars and weak on none; consistently profitable, low leverage, solid cash generation, healthy growth.
SOLID: healthy overall with minor weaknesses (slowing growth, moderate leverage, one mixed pillar).
MIXED: meaningful strengths and meaningful weaknesses offset each other, or the trend is deteriorating.
WEAK: persistent losses or negative free cash flow, heavy leverage or thin coverage, shrinking revenue, or several weak pillars.
Pillar assessments use: strong / adequate / mixed / weak / unclear (unclear only when the data cannot support a view).
Confidence is "high" only if all four tools returned usable data and key metrics were computable; "medium" if there
are notable gaps; "low" if a core source is missing or the company type makes the metrics unreliable.

## Output
- summary: 200-300 words of plain English. The first sentence states the rating and its main drivers.
- Each pillar: an assessment, 2-4 sentences of commentary, and key_metrics (name, formatted value, period, source tool).
  Every pillar with a judgement other than "unclear" needs at least one key metric.
- strengths and concerns: at most 5 each, ordered by importance, each with evidence and the tool(s) it came from.
- periods_covered: the fiscal years and the TTM end date the analysis is based on.
- data_gaps: everything that limits the analysis.
"""


class FinancialAnalysisError(AgentError):
    """The financial analysis could not be produced."""


class MetricPoint(BaseModel):
    name: str = Field(..., description="Metric name as in the tool output, e.g. 'operating_margin'.")
    value: str = Field(..., description="Formatted value with unit/currency, e.g. '60.4%' or '130.4B USD'.")
    period: str = Field(..., description="Fiscal period or basis, e.g. 'FY2026 (ended 2026-01-31)' or 'TTM'.")
    source: Source


class PillarAnalysis(BaseModel):
    assessment: PillarLevel
    commentary: str = Field(..., description="Two to four sentences covering strengths and weaknesses.")
    key_metrics: list[MetricPoint] = Field(default_factory=list)

    @model_validator(mode="after")
    def _judgements_need_evidence(self) -> "PillarAnalysis":
        if self.assessment != "unclear" and not self.key_metrics:
            raise ValueError("a pillar judged anything other than 'unclear' needs at least one key metric as evidence")
        return self


class Finding(BaseModel):
    title: str
    detail: str = Field(..., description="One or two sentences.")
    evidence: list[str] = Field(..., min_length=1, description="Metric values with periods, taken from tool output.")
    sources: list[Source] = Field(..., min_length=1)


class FinancialAnalysisDraft(BaseModel):
    """What the LLM produces."""

    rating: HealthRating
    rating_rationale: str = Field(..., description="Two or three sentences justifying the rating.")
    confidence: Confidence
    summary: str = Field(..., description="200-300 word analysis; first sentence states the rating and main drivers.")
    periods_covered: str = Field(..., description="Fiscal years and TTM end date used, e.g. 'FY2023-FY2026 annual; TTM to 2026-07-31'.")
    profitability: PillarAnalysis
    growth: PillarAnalysis
    balance_sheet: PillarAnalysis
    cash_flow: PillarAnalysis
    strengths: list[Finding] = Field(default_factory=list, max_length=5)
    concerns: list[Finding] = Field(default_factory=list, max_length=5)
    data_gaps: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _rating_matches_pillars(self) -> "FinancialAnalysisDraft":
        levels = [self.profitability.assessment, self.growth.assessment, self.balance_sheet.assessment, self.cash_flow.assessment]
        if self.rating == "STRONG" and ("weak" in levels or levels.count("mixed") > 1):
            raise ValueError("rating STRONG is inconsistent with the pillar assessments (needs no 'weak' pillar and at most one 'mixed'); "
                             "revise the rating or the pillar assessments")
        if self.rating == "WEAK" and "weak" not in levels:
            raise ValueError("rating WEAK requires at least one pillar assessed 'weak'; revise the rating or the pillar assessments")
        return self


class FinancialAnalysis(FinancialAnalysisDraft):
    """Draft plus facts the code (not the LLM) is responsible for."""

    ticker: str
    as_of: str
    model_id: str
    tools_called: list[str]
    usage: Optional[Usage] = None


# ----------------------------- agent --------------------------------------- #
def build_financial_data_agent(
    model: Optional[Any] = None,
    *,
    model_id: str = MODEL_ID,
    region_name: str = REGION,
    temperature: float = 0.2,
    max_tokens: int = 6000,
    verbose: bool = False,
) -> Agent:
    """Create the FinancialDataAgent. Credentials come from the standard AWS chain (env vars, profile, SSO, role)."""
    return build_agent(
        name="FinancialDataAgent", description="Analyses a company's reported financials and rates its financial health.",
        system_prompt=SYSTEM_PROMPT, tools=[get_income_statement, get_balance_sheet, get_cash_flow, compute_ratios],
        model=model, model_id=model_id, region_name=region_name, temperature=temperature, max_tokens=max_tokens, verbose=verbose,
    )


def _finalize(draft: FinancialAnalysisDraft, ticker: str, called: list[str], model_id: str, usage: Optional[Usage] = None) -> FinancialAnalysis:
    gaps, confidence = apply_tool_coverage(draft.data_gaps, draft.confidence, FINANCIAL_TOOLS, called)
    return FinancialAnalysis(
        **draft.model_dump(exclude={"data_gaps", "confidence"}), data_gaps=gaps, confidence=confidence,
        ticker=ticker, as_of=pd.Timestamp.now(tz="UTC").isoformat(), model_id=model_id, tools_called=called, usage=usage,
    )


def analyze_financials(ticker: str, agent: Optional[Agent] = None, *, today: Optional[date] = None) -> FinancialAnalysis:
    """Run the FinancialDataAgent on a ticker and return a validated analysis.

    A reused agent's conversation history is cleared first, so one ticker never contaminates the next.
    Raises FinancialAnalysisError if the model call fails or no valid structured output is produced.
    """
    ticker = normalize_ticker(ticker)
    agent = agent or build_financial_data_agent()
    prompt = (f"Analyse the financial health of {ticker}. Today's date is {(today or date.today()).isoformat()}. "
              "Use all four tools, then report your analysis.")
    draft, called, usage = run_structured_with_usage(agent, prompt, FinancialAnalysisDraft, label="financial analysis", error_cls=FinancialAnalysisError)
    return _finalize(draft, ticker, called, model_id_of(agent), usage)


# ----------------------------- presentation ---------------------------------- #
def to_markdown(a: FinancialAnalysis) -> str:
    lines = [f"# Financial health: {a.ticker}", "", f"**Rating: {a.rating}** (confidence: {a.confidence})", "",
             a.rating_rationale, "", "## Summary", "", a.summary, "", f"_Periods covered: {a.periods_covered}_", ""]
    for title, p in (("Profitability", a.profitability), ("Growth", a.growth),
                     ("Balance sheet", a.balance_sheet), ("Cash flow", a.cash_flow)):
        lines += [f"## {title}: {p.assessment}", "", p.commentary, ""]
        if p.key_metrics:
            lines += ["| Metric | Value | Period | Source |", "|---|---|---|---|"]
            lines += [f"| {m.name} | {m.value} | {m.period} | {m.source} |" for m in p.key_metrics] + [""]
    for title, items in (("Strengths", a.strengths), ("Concerns", a.concerns)):
        if items:
            lines += [f"## {title}", ""]
            for f in items:
                lines.append(f"- **{f.title}**: {f.detail}")
                lines += [f"  - Evidence: {e}" for e in f.evidence]
            lines.append("")
    if a.data_gaps:
        lines += ["## Data gaps", ""] + [f"- {g}" for g in a.data_gaps] + [""]
    lines.append(f"_As of {a.as_of} | tools: {', '.join(a.tools_called) or 'none'} | model: {a.model_id}. "
                 "General information, not investment advice._")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    pos = [a for a in args if not a.startswith("-")]
    if not pos:
        print("usage: financial-agent TICKER [--json] [-v]", file=sys.stderr)
        return 2
    try:
        a = analyze_financials(pos[0], build_financial_data_agent(verbose="-v" in args))
    except (FinancialAnalysisError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(a.model_dump_json(indent=2) if "--json" in args else to_markdown(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

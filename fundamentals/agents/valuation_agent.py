"""ValuationAgent: value a company with a scenario DCF and peer multiples, choosing and justifying its own peers.

Built with the AWS Strands Agents SDK on Amazon Bedrock. Tools: get_company_profile, run_dcf,
compute_peer_valuation. The agent proposes comparable peers (with a rationale for each), evaluates them, replaces
peers that fail to load, and rates the stock SIGNIFICANTLY UNDERVALUED ... SIGNIFICANTLY OVERVALUED.

Code, not the LLM, owns the numbers: after the run it reads the tools' actual outputs from the conversation, computes
the fair-value range and a mechanical rating from them, logs every peer request and result, and flags any rating that
disagrees with the numbers.

    uv run valuation-agent NVDA                           # agent proposes peers
    uv run valuation-agent NVDA --peers=AMD,AVGO,QCOM     # caller-suggested peers (agent still justifies them)
    uv run valuation-agent NVDA --json
"""
from __future__ import annotations

import statistics
import sys
from datetime import date
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, model_validator
from strands import Agent

from ..peer_store import PeerStore
from ..statements import normalize_ticker
from ._common import (MODEL_ID, REGION, AgentError, ToolRun, apply_tool_coverage, build_agent, extract_tool_runs,
                      model_id_of, run_structured_with_usage, Usage)
from ..peers import MIN_PEERS
from .strands_tools import compute_peer_valuation, get_company_profile, run_dcf

VALUATION_TOOLS = ("get_company_profile", "run_dcf", "compute_peer_valuation")
METHOD_SPREAD = 2.0    # highest / lowest implied price across peer multiples above this: they do not agree
ALLOWED_DCF_INPUTS = ("wacc", "terminal_growth", "risk_free_rate", "equity_risk_premium", "beta",
                      "revenue_growth_start", "fcff_margin_target")

ValuationRating = Literal["SIGNIFICANTLY UNDERVALUED", "SLIGHTLY UNDERVALUED", "FAIRLY VALUED",
                          "SLIGHTLY OVERVALUED", "SIGNIFICANTLY OVERVALUED"]
RATINGS: tuple[str, ...] = ("SIGNIFICANTLY UNDERVALUED", "SLIGHTLY UNDERVALUED", "FAIRLY VALUED",
                            "SLIGHTLY OVERVALUED", "SIGNIFICANTLY OVERVALUED")
Confidence = Literal["low", "medium", "high"]
Reliability = Literal["high", "medium", "low", "not_available"]
Comparability = Literal["high", "medium", "low"]
Source = Literal["get_company_profile", "run_dcf", "compute_peer_valuation"]

SYSTEM_PROMPT = """\
You are ValuationAgent, an equity valuation analyst. You estimate whether a listed company's share price is below,
near or above a fair-value range, using a scenario DCF and peer multiples. A valuation is a set of conclusions that
follow from explicit assumptions; it is not a price forecast. You give no investment advice and no buy/sell views.

## Procedure
1. get_company_profile(ticker): understand the business (what it sells, sector, industry, size, country, currency).
   If it fails, say so under data_gaps and rely on what the ticker clearly is, with lower confidence.
Always pass the target ticker exactly as given to run_dcf and compute_peer_valuation. Never substitute another listing
(an ADR, a home-market share) to get round a currency mismatch: report the method as not_available instead.

2. Choose 4-8 peers and explain why (see "Choosing peers"). If the caller suggested peers, evaluate those first and
   keep or drop each with a reason; you may add others.
3. compute_peer_valuation(ticker, peers). Check `peers_used`, `peers_failed`, each multiple's `n` (medians need 3+) and
   `warnings`. If fewer than 3 peers loaded or a multiple has n < 3, replace failed or unusable peers and call it again.
   At most 2 extra rounds. Your last call must contain exactly the peers you list in peer_selection.
   If the request gives a SAVED PEER SET, call it once with exactly that list: do not add, drop or replace peers, even if some
   multiples have few values (say so under caveats). Each call evaluates every listed peer (slow): never exceed 10 peers in a call.
4. run_dcf(ticker): first with defaults (assumptions derived from the company's history; beta is estimated from price
   history, and the risk-free rate and equity risk premium come from a maintained table by currency and country). Read
   `assumptions_origin`, `wacc.inputs_origin`, `wacc.defaults_used`, `wacc.stale_inputs`, `wacc_sensitivity`, `reverse_dcf`
   (the WACC and the year-1 revenue growth at which our DCF would equal the current price, versus ours), `warnings`,
   `terminal_value_share`, `implied_ev_to_ebitda` and the sensitivity table. Pass optional inputs (wacc, terminal_growth,
   risk_free_rate, equity_risk_premium, beta, ...) ONLY if the caller supplied them in the request; pass those unchanged and
   say they were user-supplied. Never supply rates, betas or growth figures from memory. If run_dcf fails with
   valuation_not_applicable, explain why and rely on peers.
5. Reconcile the two methods, rate, and report using the structured output.

## Choosing peers
- Peers are listed companies a sensible investor would compare directly: the same business model and revenue drivers,
  the same or adjacent industry, similar growth and margin profile, similar size (roughly 0.1x-10x market cap when
  possible), and the same region or accounting regime where possible.
- Use Yahoo Finance symbols: plain for US listings ("MSFT"), exchange suffix elsewhere ("SAP.DE", "NESN.SW", "7203.T",
  "RELIANCE.NS"). Use primary listings, not ADRs, when both exist.
- Only propose companies you are confident exist and are currently listed. Never include the target, its parent or
  subsidiaries, recently IPO'd or delisted companies, or conglomerates with a different business mix.
- For each peer give a one- or two-sentence rationale and a comparability level (high/medium/low). Record candidates you
  rejected (or that failed to load) with the reason. Say how the final set was chosen in peer_selection_rationale.
- Mixing currencies is fine for multiples (they are unitless); mixing business models is not.

## Ground rules
- Every number you cite comes from tool output, never from memory. Do not recompute figures: quote the tools' values
  (scenario values per share, upside_vs_price, implied prices, medians, shares of terminal value).
- Null or absent means "not available", NOT zero.
- Use `reverse_dcf` in your reconciliation as a statement about market expectations, not as a verdict and not as a rating
  input. If the implied WACC is within about 1 point of ours, the price is consistent with our assumptions; a large gap means
  the market is more optimistic (implied WACC below ours, or implied growth below ours) or more pessimistic (above ours) than
  we assumed. Say which, and whether the implied figures look plausible. A status of below_range or above_range means no
  plausible value reproduces the price: say so.
- Be explicit about what drives the answer: terminal value share, defaulted WACC inputs, capped growth, number of peers,
  dispersion of peer multiples, differences between the target and its peers.
- Judge method reliability honestly (high/medium/low). The DCF is weaker when terminal value exceeds 80% of enterprise
  value, WACC inputs are defaults, cash flows are volatile or negative, or the history is short. Peer multiples are weaker
  with few peers, wide dispersion, mixed bases or poor comparability. P/E is unreliable when earnings are depressed;
  EV/EBITDA suits capital-intensive or leveraged companies; P/S is only a cross-check.
- Banks, insurers and REITs: run_dcf refuses them and compute_peer_valuation uses only P/E and P/B (see `company_type`).
  A multiple marked `information_only` is context: it is not part of the fair value.
  Choose peers of the same kind; confidence is "low".
- Outlier peer values are screened out by code (`stats[].excluded`): say which were dropped.
- Stay in scope: no forecasts, no recommendations.

## Rating
The central fair value is the median of the DCF base value per share and the peer median-implied price (code computes it
from the tool outputs after your run). Rating bands for central fair value versus the current price:
  upside of 25% or more: SIGNIFICANTLY UNDERVALUED     upside +10% to +25%: SLIGHTLY UNDERVALUED
  between -10% and +10%: FAIRLY VALUED
  downside -10% to -25%: SLIGHTLY OVERVALUED           downside of 25% or more: SIGNIFICANTLY OVERVALUED
You may move the rating by at most ONE notch if you cite specific evidence (for example heavy terminal-value dependence or
a thin peer set). Larger departures are flagged and lower confidence. The band is set by the median of the two values with
equal weight: preferring one method is a reason to lower confidence, not to move further. The published rating is set by
code from the bands; yours is recorded beside it as your own view, so use rating_rationale to say what the bands miss. If neither method produced a value, set rating to
null with confidence "low".
Confidence is "high" only if both methods ran with reliable inputs; "medium" if one method is weak; "low" if one method is
missing and the other is weak, or the data are poor. Do not lower confidence merely because WACC inputs came from the table,
a regression or defaults: code caps confidence when WACC uncertainty actually changes the rating (it re-rates the stock
across a +/-1 point WACC range). Do describe where each WACC input came from under key_assumptions, and say in your
reasoning how much the DCF value moves across `wacc_sensitivity`.

## Output
- summary: 200-300 words of plain English. The first sentence states the rating and the central evidence.
- peer_selection: the final peers with rationale and comparability; excluded_candidates; peer_selection_rationale.
- dcf and peers: reliability, commentary and key_figures (name, value, source tool) for each method.
- reconciliation: how the methods compare and which you weight more, and why.
- key_assumptions (at most 8, each saying whether it was derived, default or user-supplied), caveats, data_gaps.
"""


class ValuationAgentError(AgentError):
    """The valuation could not be produced."""


class PeerChoice(BaseModel):
    ticker: str = Field(..., description="Yahoo Finance symbol.")
    name: str
    rationale: str = Field(..., description="One or two sentences on why this is a comparable company.")
    comparability: Comparability


class ExcludedPeer(BaseModel):
    ticker: str
    reason: str


class FigurePoint(BaseModel):
    name: str
    value: str = Field(..., description="Formatted value with unit/currency, e.g. '118.40 USD' or '12.6x'.")
    source: Source


class MethodView(BaseModel):
    reliability: Reliability
    commentary: str = Field(..., description="Two to four sentences: what the method says and how much to trust it.")
    key_figures: list[FigurePoint] = Field(default_factory=list)

    @model_validator(mode="after")
    def _evidence_when_available(self) -> "MethodView":
        if self.reliability != "not_available" and not self.key_figures:
            raise ValueError("a method that produced a result needs at least one key figure as evidence")
        return self


class ValuationAgentDraft(BaseModel):
    """What the LLM produces."""

    rating: Optional[ValuationRating] = Field(None, description="Null only if neither method produced a value.")
    rating_rationale: str = Field(..., description="Two or three sentences justifying the rating (or why none is possible).")
    confidence: Confidence
    summary: str = Field(..., description="200-300 word analysis; first sentence states the rating and central evidence.")
    business_context: str = Field(..., description="One or two sentences on what the company does, from the profile.")
    peer_selection: list[PeerChoice] = Field(default_factory=list, max_length=10)
    peer_selection_rationale: str = Field(..., description="How and why the final peer set was chosen.")
    excluded_candidates: list[ExcludedPeer] = Field(default_factory=list)
    dcf: MethodView
    peers: MethodView
    reconciliation: str
    key_assumptions: list[str] = Field(default_factory=list, max_length=8)
    caveats: list[str] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> "ValuationAgentDraft":
        none_available = self.dcf.reliability == "not_available" and self.peers.reliability == "not_available"
        if none_available and self.rating is not None:
            raise ValueError("no valuation method produced a result, so rating must be null")
        if self.rating is None and self.confidence != "low":
            raise ValueError("a null rating requires confidence 'low'")
        if self.peers.reliability != "not_available" and not self.peer_selection:
            raise ValueError("peers were used, so peer_selection must list them with rationales")
        return self


# ----------------------------- code-owned facts ------------------------------ #
class WaccRating(BaseModel):
    wacc: float
    central: Optional[float] = None
    rating: Optional[ValuationRating] = None


class ValuationNumbers(BaseModel):
    """Computed by code from the tools' actual outputs, not by the LLM."""

    price: Optional[float] = None
    currency: Optional[str] = None
    dcf_bear: Optional[float] = None
    dcf_base: Optional[float] = None
    dcf_bull: Optional[float] = None
    dcf_comparable: bool = Field(True, description="False if the DCF value is in a different currency from the price.")
    peers_low: Optional[float] = Field(None, description="Median across multiples of the peer 25th-percentile implied price.")
    peers_mid: Optional[float] = Field(None, description="Median across multiples of the peer-median implied price.")
    peers_high: Optional[float] = Field(None, description="Median across multiples of the peer 75th-percentile implied price.")
    company_type: Optional[str] = Field(None, description="'bank', 'insurer' or 'reit'; no DCF, P/E and P/B only.")
    peer_multiple_spread: Optional[float] = Field(None, description="Highest / lowest peer-median implied price across multiples.")
    fair_value_central: Optional[float] = Field(None, description="Median of the DCF base value and the peer-median implied price.")
    fair_value_low: Optional[float] = Field(None, description="Lowest of the DCF bear value and the peers' low value.")
    fair_value_high: Optional[float] = Field(None, description="Highest of the DCF bull value and the peers' high value.")
    implied_upside: Optional[float] = Field(None, description="fair_value_central / price - 1.")
    dcf_base_upside: Optional[float] = Field(None, description="dcf_base / price - 1.")
    peers_mid_upside: Optional[float] = Field(None, description="peers_mid / price - 1.")
    mechanical_rating: Optional[ValuationRating] = Field(None, description="Rating implied by implied_upside under the bands in the prompt.")
    rating_by_wacc: list[WaccRating] = Field(default_factory=list, description="Central fair value and mechanical rating at each WACC in the DCF's sensitivity table (base terminal growth).")
    wacc_rating_spread: Optional[int] = Field(None, description="Notches between the highest and lowest mechanical rating across WACC +/-1 point. Null if the DCF is missing or not comparable.")
    wacc_defaults_used: list[str] = Field(default_factory=list, description="WACC inputs that fell back to generic defaults.")
    wacc_stale_inputs: list[str] = Field(default_factory=list, description="WACC inputs taken from table entries older than their freshness limit.")
    wacc_inputs_origin: dict[str, str] = Field(default_factory=dict, description="Where each CAPM input came from, as reported by run_dcf.")
    model_wacc: Optional[float] = Field(None, description="The base-case WACC used by run_dcf.")
    market_implied_wacc: Optional[float] = Field(None, description="The WACC at which the base DCF equals the current price (reverse DCF).")
    market_implied_wacc_status: Optional[str] = None
    model_growth: Optional[float] = Field(None, description="The base-case year-1 revenue growth.")
    market_implied_growth: Optional[float] = Field(None, description="The year-1 revenue growth at which the base DCF equals the current price (reverse DCF).")
    market_implied_growth_status: Optional[str] = None


class PeerRun(BaseModel):
    requested: list[str]
    used: list[str]
    failed: dict[str, str]
    basis: Optional[str] = None
    ok: bool = True


class ValuationAssessment(ValuationAgentDraft):
    """`rating` is set by code from the fair-value bands; the agent's own view is kept in agent_rating / agent_commentary."""

    agent_rating: Optional[ValuationRating] = None
    agent_commentary: str = ""
    ticker: str
    as_of: str
    model_id: str
    tools_called: list[str]
    numbers: ValuationNumbers
    peer_runs: list[PeerRun]
    dcf_runs: int
    rating_alignment: Literal["agrees", "adjusted_one_notch", "diverges", "not_checkable"]
    flags: list[str] = Field(default_factory=list)
    usage: Optional[Usage] = None


# ----------------------------- numbers from tool output ---------------------- #
METHOD_GAP = 0.5      # DCF and peer upsides this far apart: the average between them means little


def mechanical_rating(upside: float) -> str:
    if upside >= 0.25:
        return RATINGS[0]
    if upside >= 0.10:
        return RATINGS[1]
    if upside > -0.10:
        return RATINGS[2]
    if upside > -0.25:
        return RATINGS[3]
    return RATINGS[4]


def _last_ok(runs: list[ToolRun], name: str) -> Optional[dict]:
    for r in reversed(runs):
        if r.name == name and r.output and r.output.get("ok") is True:
            return r.output.get("data") or None
    return None


def _num(x: Any) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _ticker_of(run: ToolRun) -> str:
    return str(run.input.get("ticker") or "").strip().upper()


def compute_numbers(runs: list[ToolRun], ticker: Optional[str] = None, peer_set: Optional[list[str]] = None) -> ValuationNumbers:
    """Fair-value range and mechanical rating from the last successful run_dcf and compute_peer_valuation results."""
    if ticker:                                           # results for any other listing or company never count
        runs = [r for r in runs if _ticker_of(r) in ("", ticker)]
    if peer_set and any(_matches(r, peer_set) for r in runs):
        runs = [r for r in runs if r.name != "compute_peer_valuation" or _matches(r, peer_set)]
    dcf, peers = _last_ok(runs, "run_dcf"), _last_ok(runs, "compute_peer_valuation")
    n = ValuationNumbers(price=_num((peers or {}).get("price")) or _num((dcf or {}).get("price")),
                         currency=(peers or {}).get("currency") or (dcf or {}).get("currency"))
    mids: list[float] = []
    lows: list[float] = []
    highs: list[float] = []

    if dcf:
        sc = dcf.get("scenarios") or {}
        n.dcf_bear, n.dcf_base, n.dcf_bull = (_num((sc.get(k) or {}).get("value_per_share")) for k in ("bear", "base", "bull"))
        # a missing upside next to a present value means the DCF currency differs from the quote currency
        n.dcf_comparable = (sc.get("base") or {}).get("upside_vs_price") is not None
        if n.dcf_comparable:
            mids += [v for v in (n.dcf_base,) if v is not None]
            lows += [v for v in (n.dcf_bear,) if v is not None]
            highs += [v for v in (n.dcf_bull,) if v is not None]
    if peers:
        stats = [s for s in peers.get("stats") or [] if _num(s.get("implied_price_mid")) is not None and not s.get("information_only")]
        n.company_type = peers.get("company_type")
        implied = [_num(s.get("implied_price_mid")) for s in stats]
        if len(implied) >= 2 and min(implied) > 0:
            n.peer_multiple_spread = round(max(implied) / min(implied), 2)
        pick = lambda key: [_num(s.get(key)) for s in stats if _num(s.get(key)) is not None]  # noqa: E731
        for attr, key, bucket in (("peers_low", "implied_price_low", lows), ("peers_mid", "implied_price_mid", mids),
                                  ("peers_high", "implied_price_high", highs)):
            vals = pick(key)
            if vals:
                setattr(n, attr, round(statistics.median(vals), 2))
                bucket.append(round(statistics.median(vals), 2))
    if dcf:
        w = dcf.get("wacc") or {}
        n.wacc_defaults_used = [str(x) for x in w.get("defaults_used") or []]
        n.wacc_stale_inputs = [str(x) for x in w.get("stale_inputs") or []]
        n.wacc_inputs_origin = {str(k): str(v) for k, v in (w.get("inputs_origin") or {}).items()}
        n.rating_by_wacc, n.wacc_rating_spread = _wacc_robustness(dcf, n)
        rev = dcf.get("reverse_dcf") or {}
        for key, prefix in (("implied_wacc", "wacc"), ("implied_growth", "growth")):
            item = rev.get(key) or {}
            setattr(n, f"model_{prefix}", _num(item.get("model_value")))
            setattr(n, f"market_implied_{prefix}", _num(item.get("implied_value")))
            setattr(n, f"market_implied_{prefix}_status", str(item["status"]) if item.get("status") else None)
    if n.price and n.price > 0:
        if n.dcf_base is not None and n.dcf_comparable:
            n.dcf_base_upside = round(n.dcf_base / n.price - 1, 4)
        if n.peers_mid is not None:
            n.peers_mid_upside = round(n.peers_mid / n.price - 1, 4)
    if mids:
        n.fair_value_central = round(statistics.median(mids), 2)
        n.fair_value_low, n.fair_value_high = min(lows or mids), max(highs or mids)
        if n.price and n.price > 0:
            n.implied_upside = round(n.fair_value_central / n.price - 1, 4)
            n.mechanical_rating = mechanical_rating(n.implied_upside)  # type: ignore[assignment]
    return n


def _wacc_robustness(dcf: dict, n: "ValuationNumbers") -> tuple[list[WaccRating], Optional[int]]:
    """Re-rate the stock at each WACC in the DCF's sensitivity table: central value = median of that DCF value and the peers' mid."""
    sens = dcf.get("sensitivity") or {}
    rows, grid = sens.get("rows_wacc") or [], sens.get("value_per_share") or []
    base_wacc = _num((((dcf.get("scenarios") or {}).get("base") or {}).get("assumptions") or {}).get("wacc"))
    if not (n.dcf_comparable and n.price and n.price > 0 and rows and grid and base_wacc is not None):
        return [], None
    points: list[WaccRating] = []
    for w, row in zip(rows, grid):
        v = _num(row[len(row) // 2]) if row else None            # the base terminal-growth column
        if v is None or _num(w) is None:
            continue
        central = round(statistics.median([v] + ([n.peers_mid] if n.peers_mid is not None else [])), 2)
        points.append(WaccRating(wacc=float(w), central=central, rating=mechanical_rating(central / n.price - 1)))  # type: ignore[arg-type]
    near = [RATINGS.index(p.rating) for p in points if p.rating and abs(p.wacc - base_wacc) <= 0.0101]
    return points, (max(near) - min(near) if len(near) >= 2 else None)


def _cap(confidence: str, cap: str) -> str:
    order = {"low": 0, "medium": 1, "high": 2}
    return cap if order[confidence] > order[cap] else confidence


def _matches(run: ToolRun, peer_set: list[str]) -> bool:
    """A successful peer call that asked for exactly this set."""
    requested = {str(p).strip().upper() for p in run.input.get("peers") or []}
    return run.name == "compute_peer_valuation" and bool(run.output and run.output.get("ok")) and requested == set(peer_set)


def _peer_runs(runs: list[ToolRun]) -> list[PeerRun]:
    out: list[PeerRun] = []
    for r in runs:
        if r.name != "compute_peer_valuation":
            continue
        requested = [str(p).upper() for p in (r.input.get("peers") or [])]
        data = (r.output or {}).get("data") if r.output and r.output.get("ok") else None
        out.append(PeerRun(requested=requested, used=list((data or {}).get("peers_used") or []),
                           failed=dict((data or {}).get("peers_failed") or {}), basis=(data or {}).get("basis"),
                           ok=data is not None))
    return out


def _lower(confidence: str) -> str:
    return {"high": "medium", "medium": "low"}.get(confidence, "low")


# ----------------------------- agent --------------------------------------- #
def build_valuation_agent(
    model: Optional[Any] = None,
    *,
    model_id: str = MODEL_ID,
    region_name: str = REGION,
    temperature: float = 0.2,
    max_tokens: int = 8000,
    verbose: bool = False,
) -> Agent:
    """Create the ValuationAgent. Credentials come from the standard AWS chain (env vars, profile, SSO, role)."""
    return build_agent(
        name="ValuationAgent", description="Values a company with a scenario DCF and self-chosen peer multiples.",
        system_prompt=SYSTEM_PROMPT, tools=[get_company_profile, run_dcf, compute_peer_valuation], model=model,
        model_id=model_id, region_name=region_name, temperature=temperature, max_tokens=max_tokens, verbose=verbose,
    )


def _finalize(draft: ValuationAgentDraft, ticker: str, called: list[str], model_id: str, runs: list[ToolRun],
              usage: Optional[Usage] = None, peer_set: Optional[list[str]] = None) -> ValuationAssessment:
    numbers, peer_runs = compute_numbers(runs, ticker, peer_set), _peer_runs([r for r in runs if _ticker_of(r) in ("", ticker)])
    gaps, confidence = apply_tool_coverage(draft.data_gaps, draft.confidence, VALUATION_TOOLS, called)
    flags: list[str] = []

    others = sorted({_ticker_of(r) for r in runs if r.name in ("run_dcf", "compute_peer_valuation")} - {"", ticker})
    if others:
        flags.append(f"Ignored tool results for another ticker ({', '.join(others)}): only {ticker} is being valued.")
    if peer_set and not any(_matches(r, peer_set) for r in runs if _ticker_of(r) in ("", ticker)):
        flags.append("The saved peer set was not evaluated as given, so this result is not comparable with earlier runs.")

    alignment = "not_checkable"
    if draft.rating and numbers.mechanical_rating:
        diff = abs(RATINGS.index(draft.rating) - RATINGS.index(numbers.mechanical_rating))
        alignment = "agrees" if diff == 0 else "adjusted_one_notch" if diff == 1 else "diverges"
        if alignment == "diverges":
            flags.append(f"The analyst's own view, {draft.rating}, is {diff} notches from the mechanical rating "
                         f"{numbers.mechanical_rating} (implied upside {numbers.implied_upside:+.1%}), which is the rating shown.")
            confidence = _lower(confidence)
    weak = numbers.wacc_defaults_used + numbers.wacc_stale_inputs
    if weak and numbers.wacc_rating_spread:
        cap = "medium" if numbers.wacc_rating_spread == 1 else "low"
        confidence = _cap(confidence, cap)
        flags.append(f"WACC input(s) {', '.join(weak)} are defaulted or stale, and the mechanical rating moves "
                     f"{numbers.wacc_rating_spread} notch(es) across a +/-1 point WACC range, so confidence is capped at {cap}.")
    rating, rationale = numbers.mechanical_rating, draft.rating_rationale
    if rating:
        rationale = (f"Set by code from the fair-value bands: central value {_money(numbers.fair_value_central, numbers.currency)} against "
                     f"a price of {_money(numbers.price, numbers.currency)} ({numbers.implied_upside:+.1%}).")
        if draft.rating != rating:
            rationale += f" The analyst's own view was {draft.rating or 'not to rate the stock'}."
        if draft.rating is None:
            confidence = "low"
        if numbers.dcf_comparable and numbers.dcf_base is not None and numbers.peers_mid is not None and numbers.price:
            dcf_up, peer_up = numbers.dcf_base / numbers.price - 1, numbers.peers_mid / numbers.price - 1
            if abs(dcf_up - peer_up) >= METHOD_GAP:
                confidence = "low"
                flags.append(f"The two methods disagree widely (DCF {dcf_up:+.1%}, peers {peer_up:+.1%} against the price), "
                             "so the rating rests on an average of very different values.")
    if numbers.company_type:
        confidence = "low"
        flags.append(f"Valued as a {numbers.company_type}: no DCF, peer multiples only, so confidence is low.")
    if numbers.peer_multiple_spread and numbers.peer_multiple_spread > METHOD_SPREAD:
        confidence = "low"
        flags.append(f"The peer multiples disagree widely (highest implied price is {numbers.peer_multiple_spread:.1f}x the "
                     "lowest), so confidence is low.")
    if numbers.fair_value_central is None:
        confidence = "low"
        rating = None
        if draft.rating:
            flags.append(f"A rating was given but no fair-value range could be computed from the tool outputs, so {draft.rating} was removed.")
            rationale = "No rating: neither method produced a value comparable with the share price."
    if numbers.price and not numbers.dcf_comparable:
        flags.append("The DCF value is in a different currency from the share price, so it was excluded from the fair-value range.")

    evaluated = {p for r in peer_runs if r.ok for p in r.used}
    declared = {p.ticker.strip().upper() for p in draft.peer_selection}
    unverified = sorted(declared - evaluated)
    if unverified:
        flags.append(f"Peers listed in peer_selection but never successfully evaluated by the tools: {', '.join(unverified)}.")

    return ValuationAssessment(
        **draft.model_dump(exclude={"data_gaps", "confidence", "rating", "rating_rationale"}), data_gaps=gaps, confidence=confidence,
        rating=rating, rating_rationale=rationale, agent_rating=draft.rating, agent_commentary=draft.rating_rationale,
        ticker=ticker, as_of=pd.Timestamp.now(tz="UTC").isoformat(), model_id=model_id, tools_called=called,
        numbers=numbers, peer_runs=peer_runs, dcf_runs=sum(r.name == "run_dcf" for r in runs),
        rating_alignment=alignment, flags=flags, usage=usage,  # type: ignore[arg-type]
    )


def assess_valuation(
    ticker: str,
    agent: Optional[Agent] = None,
    *,
    peers: Optional[list[str]] = None,
    dcf_inputs: Optional[dict[str, float]] = None,
    today: Optional[date] = None,
    peer_store: Optional[PeerStore] = None,
) -> ValuationAssessment:
    """Run the ValuationAgent on a ticker and return a validated assessment.

    peers: optional caller-suggested peers (the agent evaluates them first and still justifies keeping or dropping each).
    dcf_inputs: optional DCF inputs the agent must pass to run_dcf unchanged (keys: wacc, terminal_growth, risk_free_rate,
    equity_risk_premium, beta, revenue_growth_start, fcff_margin_target), as decimals.
    peer_store: if given (and no peers are suggested), a ticker's saved peer set is reused unchanged; on its first run the
    set the agent evaluated is saved. This keeps the peer-implied value comparable between runs.
    A reused agent's conversation history is cleared first. Raises ValuationAgentError on model or output failure.
    """
    ticker = normalize_ticker(ticker)
    bad = sorted(set(dcf_inputs or {}) - set(ALLOWED_DCF_INPUTS))
    if bad:
        raise ValueError(f"unknown dcf_inputs {bad}; allowed: {list(ALLOWED_DCF_INPUTS)}")
    prompt = f"Value {ticker}. Today's date is {(today or date.today()).isoformat()}."
    if peers:
        suggested = ", ".join(dict.fromkeys(normalize_ticker(p) for p in peers))
        prompt += f" The caller suggests these peers: {suggested}. Evaluate them first and justify keeping or dropping each."
    saved = peer_store.get(ticker) if peer_store and not peers else None
    if saved:
        prompt += f" SAVED PEER SET: {', '.join(saved)}."
    if dcf_inputs:
        prompt += (" The caller supplied these DCF inputs (decimals); pass them to run_dcf unchanged and describe them as "
                   "user-supplied: " + ", ".join(f"{k}={v}" for k, v in dcf_inputs.items()) + ".")
    agent = agent or build_valuation_agent()
    draft, called, usage = run_structured_with_usage(agent, prompt, ValuationAgentDraft, label="valuation assessment", error_cls=ValuationAgentError)
    result = _finalize(draft, ticker, called, model_id_of(agent), extract_tool_runs(getattr(agent, "messages", [])), usage, saved)
    if peer_store and not peers and not saved and result.numbers.peers_mid is not None:   # never pin a set that gave no value
        used = next((r.used for r in reversed(result.peer_runs) if r.ok), [])
        if len(used) >= MIN_PEERS:
            peer_store.save(ticker, used)
    return result


# ----------------------------- presentation ---------------------------------- #
def _money(v: Optional[float], cur: Optional[str]) -> str:
    return "n/a" if v is None else f"{v:,.2f}{' ' + cur if cur else ''}"


def _implied(implied: Optional[float], model: Optional[float], status: Optional[str]) -> str:
    if model is None:
        return "n/a"
    if implied is None:
        return f"no solution in the search range ({(status or 'unsolved').replace('_', ' ')}) (ours {model:.1%})"
    return f"{implied:.1%} (ours {model:.1%})"


def to_markdown(a: ValuationAssessment) -> str:
    n, cur = a.numbers, a.numbers.currency
    lines = [f"# Valuation: {a.ticker}", "", f"**Rating: {a.rating or 'NOT DETERMINED'}** (confidence: {a.confidence})", "",
             a.rating_rationale, "", *([f"**Analyst's view ({a.agent_rating or 'no rating'}):** {a.agent_commentary}", ""] if a.agent_commentary else []),
             "## Summary", "", a.summary, "", f"_{a.business_context}_", "",
             "## Fair-value range (computed by code from tool output)", "",
             "| | Value per share |", "|---|---|",
             f"| Current price | {_money(n.price, cur)} |",
             f"| DCF bear / base / bull | {_money(n.dcf_bear, cur)} / {_money(n.dcf_base, cur)} / {_money(n.dcf_bull, cur)} |",
             f"| Peer multiples low / median / high | {_money(n.peers_low, cur)} / {_money(n.peers_mid, cur)} / {_money(n.peers_high, cur)} |",
             f"| Central fair value | {_money(n.fair_value_central, cur)} |",
             f"| Range | {_money(n.fair_value_low, cur)} to {_money(n.fair_value_high, cur)} |",
             f"| Implied upside | {'n/a' if n.implied_upside is None else f'{n.implied_upside:+.1%}'} |",
             f"| Mechanical rating | {n.mechanical_rating or 'n/a'} (agent rating alignment: {a.rating_alignment}) |",
             f"| Rating across WACC +/-1 point | {'n/a' if n.wacc_rating_spread is None else f'{n.wacc_rating_spread} notch(es)'}"
             f"{'; weak inputs: ' + ', '.join(n.wacc_defaults_used + n.wacc_stale_inputs) if n.wacc_defaults_used or n.wacc_stale_inputs else ''} |",
             f"| Reverse DCF: WACC the price implies (ours) | {_implied(n.market_implied_wacc, n.model_wacc, n.market_implied_wacc_status)} |",
             f"| Reverse DCF: year-1 growth the price implies (ours) | {_implied(n.market_implied_growth, n.model_growth, n.market_implied_growth_status)} |", ""]
    for title, m in (("DCF", a.dcf), ("Peer multiples", a.peers)):
        lines += [f"## {title}: reliability {m.reliability}", "", m.commentary, ""]
        if m.key_figures:
            lines += ["| Figure | Value | Source |", "|---|---|---|"] + [f"| {f.name} | {f.value} | {f.source} |" for f in m.key_figures] + [""]
    lines += ["## Peers", "", a.peer_selection_rationale, ""]
    if a.peer_selection:
        lines += ["| Peer | Company | Comparability | Why |", "|---|---|---|---|"]
        lines += [f"| {p.ticker} | {p.name} | {p.comparability} | {p.rationale} |" for p in a.peer_selection] + [""]
    if a.excluded_candidates:
        lines += ["Excluded or failed:", ""] + [f"- {e.ticker}: {e.reason}" for e in a.excluded_candidates] + [""]
    if a.peer_runs:
        lines += ["Peer evaluation log:", ""]
        lines += [f"- Round {i}: requested {', '.join(r.requested) or 'none'}; used {', '.join(r.used) or 'none'}"
                  + (f"; failed {', '.join(r.failed)}" if r.failed else "") + ("" if r.ok else " (call failed)")
                  for i, r in enumerate(a.peer_runs, 1)] + [""]
    lines += ["## Reconciliation", "", a.reconciliation, ""]
    for title, items in (("Key assumptions", a.key_assumptions), ("Caveats", a.caveats), ("Flags", a.flags), ("Data gaps", a.data_gaps)):
        if items:
            lines += [f"## {title}", ""] + [f"- {i}" for i in items] + [""]
    lines.append(f"_As of {a.as_of} | DCF runs: {a.dcf_runs} | tools: {', '.join(a.tools_called) or 'none'} | model: {a.model_id}. "
                 "Scenario analysis under explicit assumptions, not a forecast or investment advice._")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    pos = [a for a in args if not a.startswith("-")]
    if not pos:
        print("usage: valuation-agent TICKER [--peers=A,B,C] [--json] [-v]", file=sys.stderr)
        return 2
    peers = next((a.split("=", 1)[1].split(",") for a in args if a.startswith("--peers=")), None)
    try:
        a = assess_valuation(pos[0], build_valuation_agent(verbose="-v" in args), peers=peers, peer_store=PeerStore())
    except (ValuationAgentError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(a.model_dump_json(indent=2) if "--json" in args else to_markdown(a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

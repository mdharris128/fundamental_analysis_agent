"""Agent-facing tool registry: JSON schemas for the LLM + a safe dispatcher.

Usage with Anthropic:   client.messages.create(..., tools=anthropic_tools())
Usage with OpenAI:      client.chat.completions.create(..., tools=openai_tools())
Then, for each tool call the model makes:  result = call_tool(name, arguments)
and return `result` (a JSON-serializable dict) as the tool result.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd
from pydantic import BaseModel, ValidationError

from . import dcf, market, peers, profile, quality, ratios, sector, statements
from .schemas import (
    BalanceSheetResponse,
    CashFlowResponse,
    DCFRequest,
    IncomeStatementResponse,
    PeerRequest,
    RatiosRequest,
    StatementRequest,
    TickerRequest,
    df_to_response,
)

logger = logging.getLogger(__name__)

NULL_HINT = "Absent/null fields mean 'not reported', never zero."


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[Any], BaseModel]
    request_cls: type[BaseModel] = StatementRequest


def _statement_tool(
    name: str, description: str, fetch: Callable[..., pd.DataFrame], response_cls: type[BaseModel]
) -> Tool:
    def run(req: StatementRequest) -> BaseModel:
        return df_to_response(fetch(req.ticker, req.period, req.max_periods), response_cls)

    return Tool(name, f"{description} {NULL_HINT}", run)


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        _statement_tool(
            "get_income_statement",
            "Fetch a company's income statement (revenue, margins, operating income, net income, EPS) "
            "for recent annual or quarterly periods, with derived margins and revenue growth.",
            statements.get_income_statement,
            IncomeStatementResponse,
        ),
        _statement_tool(
            "get_balance_sheet",
            "Fetch a company's balance sheet (assets, liabilities, debt, cash, equity) for recent periods, "
            "with derived net debt, current ratio and debt-to-equity.",
            statements.get_balance_sheet,
            BalanceSheetResponse,
        ),
        _statement_tool(
            "get_cash_flow",
            "Fetch a company's cash flow statement (operating/investing/financing cash flow, capex, free "
            "cash flow, buybacks, dividends) for recent periods, with derived FCF growth.",
            statements.get_cash_flow,
            CashFlowResponse,
        ),
        Tool(
            "get_data_quality_report",
            "Check how complete and internally consistent the financial statement data is for a ticker: which "
            "fields are missing and in what pattern, whether assets = liabilities + equity and FCF = CFO + capex, "
            "whether the statements cover the same periods, and whether the data is stale. Call this after "
            "fetching statements and before drawing conclusions from fields that look missing. "
            + NULL_HINT,
            lambda req: quality.get_data_quality_report(req.ticker, req.period, req.max_periods),
        ),
        Tool(
            "get_market_data",
            "Fetch the latest share price, currency, market capitalization and 52-week range for a ticker. "
            "Check `currency` before combining the price with statement figures. " + NULL_HINT,
            lambda req: market.get_market_data(req.ticker),
            request_cls=TickerRequest,
        ),
        Tool(
            "get_company_profile",
            "Fetch a best-effort company profile: name, sector, industry, country, exchange, currency, market cap and a "
            "short business description. Use it to understand what a company does, for example before choosing comparable "
            "peers. " + NULL_HINT,
            lambda req: profile.get_company_profile(req.ticker),
            request_cls=TickerRequest,
        ),
        Tool(
            "compute_ratios",
            "Compute valuation (P/E, P/B, P/S, EV/EBITDA, FCF yield, dividend yield), profitability (margins, ROE, ROA, "
            "ROIC), financial-health (debt/equity, net debt/EBITDA, interest coverage, current/quick ratio), growth and "
            "cash-quality ratios for a ticker, using trailing-twelve-month figures by default. Ratios that can't be "
            "computed are null with a reason in `not_computed`; read `warnings` before trusting the numbers.",
            lambda req: ratios.compute_ratios(req.ticker, req.basis),
            request_cls=RatiosRequest,
        ),
        Tool(
            "run_dcf",
            "Run a bear/base/bull discounted-cash-flow valuation (free cash flow to the firm) with a WACC x terminal-growth "
            "sensitivity table. Base-case drivers are derived from the company's own history unless overridden; bear/bull "
            "are shifted from the base. This is scenario analysis, not a forecast. Beta is estimated from price history and the "
            "risk-free rate and equity risk premium come from a maintained table by currency and country; generic defaults are "
            "used only where those are unavailable. Read `wacc.inputs_origin`, `wacc.defaults_used`, `wacc.stale_inputs`, "
            "`wacc_sensitivity`, `reverse_dcf` (the WACC and year-1 growth the current price implies), `assumptions_origin` and "
            "`warnings` in the result and report them. Not suitable for banks "
            "or insurers. May fail with valuation_not_applicable (e.g. negative historical cash flows).",
            lambda req: dcf.run_dcf(req.ticker, req.basis, **req.model_dump(exclude={"ticker", "basis"})),
            request_cls=DCFRequest,
        ),
        Tool(
            "compute_peer_valuation",
            "Value a company against peers you choose (3-10 comparable listed companies): peer P/E, EV/EBITDA and P/S "
            "(25th/median/75th percentile) applied to the target to give implied share prices (banks, insurers and REITs: "
            "P/E and P/B only; outlier peer values are screened out). Choose peers with a similar "
            "business model, growth, margins, size and geography, and state your peer choice. " + NULL_HINT,
            lambda req: peers.compute_peer_valuation(req.ticker, req.peers, req.basis),
            request_cls=PeerRequest,
        ),
    ]
}


def anthropic_tools() -> list[dict]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.request_cls.model_json_schema()}
        for t in TOOLS.values()
    ]


def openai_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.request_cls.model_json_schema()},
        }
        for t in TOOLS.values()
    ]


def call_tool(name: str, arguments: dict) -> dict:
    """Validate arguments, run the tool, and return {"ok": ..., "data" | "error"}.

    Never raises: failures come back as structured errors the LLM can reason about.
    """
    tool = TOOLS.get(name)
    if tool is None:
        return {"ok": False, "error_type": "unknown_tool", "error": f"No tool named '{name}'.", "available": list(TOOLS)}
    try:
        req = tool.request_cls.model_validate(arguments)
        response = tool.run(req)
        if name in ("get_balance_sheet", "get_cash_flow") and sector.company_type(req.ticker)[0] in ("bank", "insurer"):
            for period in response.periods:
                for field in ("net_debt", "current_ratio", "free_cash_flow", "fcf_growth_yoy"):
                    if field in type(period).model_fields:
                        setattr(period, field, None)
            response.company_note = sector.FINANCIAL_NOTE
        return {"ok": True, "data": response.model_dump(mode="json", exclude_none=True)}
    except ValidationError as exc:
        return {"ok": False, "error_type": "invalid_arguments", "error": str(exc.errors(include_url=False))}
    except ValueError as exc:  # e.g. bad ticker format from normalize_ticker
        return {"ok": False, "error_type": "invalid_arguments", "error": str(exc)}
    except dcf.ValuationError as exc:
        return {"ok": False, "error_type": "valuation_not_applicable", "error": str(exc)}
    except statements.FinancialDataError as exc:
        return {"ok": False, "error_type": "data_unavailable", "error": str(exc)}
    except Exception:
        logger.exception("Unexpected error in tool %s", name)
        return {"ok": False, "error_type": "internal_error", "error": "Unexpected error while fetching data."}

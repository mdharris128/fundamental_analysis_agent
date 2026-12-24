"""Offline tests for the FinancialDataAgent (no AWS, no network). The real Bedrock test needs RUN_BEDROCK_TESTS=1."""
import json
import os
from datetime import date
from types import SimpleNamespace

import pytest
from botocore.exceptions import NoCredentialsError
from pydantic import ValidationError
from strands.types.exceptions import StructuredOutputException

from fundamentals.agents import financial_data_agent as fa
from fundamentals.agents import risk_agent as ra
from fundamentals.agents import strands_tools as stl
# importing these fixtures activates the yfinance mock (autouse) and the RichTicker data
from fundamentals.test_fundamentals import RichTicker, fixed_now, mock_yf, rich  # noqa: F401


# ----------------------------- tools --------------------------------------- #
def test_new_tool_wrappers_return_json_strings(rich):
    inc = json.loads(stl.get_income_statement("aapl", "annual", 2))
    assert inc["ok"] and len(inc["data"]["periods"]) == 2 and inc["data"]["periods"][0]["revenue"] == 400e9
    assert "never zero" in stl.get_income_statement.tool_spec["description"]
    cf = json.loads(stl.get_cash_flow("AAPL"))
    assert cf["ok"] and cf["data"]["periods"][0]["free_cash_flow"] is not None
    assert json.loads(stl.get_cash_flow("AAPL", "daily"))["error_type"] == "invalid_arguments"
    spec = stl.get_income_statement.tool_spec["inputSchema"]["json"]
    assert spec["required"] == ["ticker"] and set(spec["properties"]) == {"ticker", "period", "max_periods"}


# ----------------------------- agent --------------------------------------- #
def test_build_agent_wires_model_tools_and_prompt():
    agent = fa.build_financial_data_agent()
    assert sorted(agent.tool_names) == sorted(fa.FINANCIAL_TOOLS)
    cfg = agent.model.get_config()
    assert cfg["model_id"] == "global.anthropic.claude-sonnet-4-6" and agent.model.client.meta.region_name == "us-west-2"
    for must in ("never recall", "do not do your own arithmetic", "NOT zero", "STRONG:", "SOLID:", "MIXED:", "WEAK:",
                 "profitability", "growth", "balance_sheet", "cash_flow", "data_gaps"):
        assert must.lower() in fa.SYSTEM_PROMPT.lower()


def _pillar(level="strong", with_metric=True):
    metrics = [fa.MetricPoint(name="operating_margin", value="60.4%", period="FY2026", source="get_income_statement")] if with_metric else []
    return fa.PillarAnalysis(assessment=level, commentary="Margins are high and stable.", key_metrics=metrics)


def _draft(**kw):
    base = dict(
        rating="STRONG", rating_rationale="Strong on every pillar.", confidence="high", summary="Strong financial health ...",
        periods_covered="FY2023-FY2026 annual; TTM to 2026-07-31",
        profitability=_pillar(), growth=_pillar(), balance_sheet=_pillar(), cash_flow=_pillar(),
        strengths=[fa.Finding(title="Margins", detail="Operating margin above 60%.", evidence=["operating_margin 60.4% (FY2026)"],
                              sources=["get_income_statement"])],
        concerns=[], data_gaps=[])
    return fa.FinancialAnalysisDraft(**{**base, **kw})


class FakeAgent:
    def __init__(self, draft=None, tools=fa.FINANCIAL_TOOLS, exc=None):
        self.messages = [{"role": "user", "content": [{"text": "old ticker"}]}]
        self.draft, self.tools, self.exc, self.prompt, self.model_arg = draft, tools, exc, None, None
        self.model = SimpleNamespace(get_config=lambda: {"model_id": "fake-model"})

    def __call__(self, prompt, structured_output_model=None):
        self.prompt, self.model_arg = prompt, structured_output_model
        if self.exc:
            raise self.exc
        return SimpleNamespace(structured_output=self.draft, metrics=SimpleNamespace(tool_metrics={t: object() for t in self.tools}))


def test_analyze_financials_adds_code_owned_fields():
    agent = FakeAgent(_draft())
    a = fa.analyze_financials(" nvda ", agent, today=date(2026, 10, 31))
    assert a.ticker == "NVDA" and a.model_id == "fake-model" and a.tools_called == list(fa.FINANCIAL_TOOLS)
    assert a.confidence == "high" and a.data_gaps == [] and a.as_of
    assert "NVDA" in agent.prompt and "2026-10-31" in agent.prompt and agent.model_arg is fa.FinancialAnalysisDraft
    assert agent.messages == []


def test_missing_tools_lower_confidence_and_are_recorded():
    three = fa.analyze_financials("NVDA", FakeAgent(_draft(), tools=fa.FINANCIAL_TOOLS[:3]))
    assert three.confidence == "medium" and any("compute_ratios was not called" in g for g in three.data_gaps)
    two = fa.analyze_financials("NVDA", FakeAgent(_draft(), tools=fa.FINANCIAL_TOOLS[:2]))
    assert two.confidence == "low" and len(two.data_gaps) == 2


def test_failure_modes():
    with pytest.raises(fa.FinancialAnalysisError, match="valid financial analysis"):
        fa.analyze_financials("NVDA", FakeAgent(exc=StructuredOutputException("bad")))
    with pytest.raises(fa.FinancialAnalysisError, match="Bedrock call failed"):
        fa.analyze_financials("NVDA", FakeAgent(exc=NoCredentialsError()))
    with pytest.raises(fa.FinancialAnalysisError, match="without structured output"):
        fa.analyze_financials("NVDA", FakeAgent(draft=None))
    with pytest.raises(ValueError):
        fa.analyze_financials("$$$", FakeAgent(_draft()))


def test_schema_constraints_and_rating_consistency():
    with pytest.raises(ValidationError):
        _draft(rating="GOOD")
    with pytest.raises(ValidationError, match="needs at least one key metric"):
        _draft(profitability=_pillar("strong", with_metric=False))
    _draft(rating="MIXED", profitability=_pillar("unclear", with_metric=False))              # unclear needs no metric
    with pytest.raises(ValidationError, match="STRONG is inconsistent"):
        _draft(rating="STRONG", balance_sheet=_pillar("weak"))
    with pytest.raises(ValidationError, match="STRONG is inconsistent"):
        _draft(rating="STRONG", growth=_pillar("mixed"), cash_flow=_pillar("mixed"))
    _draft(rating="STRONG", growth=_pillar("mixed"))                                          # one mixed pillar is allowed
    with pytest.raises(ValidationError, match="WEAK requires"):
        _draft(rating="WEAK")
    _draft(rating="WEAK", balance_sheet=_pillar("weak"))
    with pytest.raises(ValidationError):
        _draft(strengths=_draft().strengths * 6)
    with pytest.raises(ValidationError):
        fa.Finding(title="t", detail="d", evidence=[], sources=["compute_ratios"])


def test_a_shared_risk_agent_error_hierarchy():
    assert issubclass(fa.FinancialAnalysisError, fa.AgentError) and issubclass(ra.RiskAgentError, fa.AgentError)


def test_markdown_rendering():
    a = fa.analyze_financials("NVDA", FakeAgent(_draft(rating="MIXED", growth=_pillar("mixed"),
                                                      data_gaps=["inventory not reported"])))
    md = fa.to_markdown(a)
    for part in ("# Financial health: NVDA", "**Rating: MIXED**", "## Profitability: strong", "## Growth: mixed",
                 "| Metric | Value | Period | Source |", "| operating_margin | 60.4% | FY2026 | get_income_statement |",
                 "## Strengths", "Evidence: operating_margin 60.4%", "## Data gaps", "not investment advice"):
        assert part in md
    assert "## Concerns" not in md                       # empty sections are omitted


@pytest.mark.skipif(not os.environ.get("RUN_BEDROCK_TESTS"), reason="set RUN_BEDROCK_TESTS=1 (needs AWS credentials) to call Bedrock")
def test_real_bedrock_end_to_end(rich):
    a = fa.analyze_financials("AAPL")
    assert a.rating in ("STRONG", "SOLID", "MIXED", "WEAK") and a.summary
    assert {"get_income_statement", "get_balance_sheet", "get_cash_flow", "compute_ratios"} <= set(a.tools_called)

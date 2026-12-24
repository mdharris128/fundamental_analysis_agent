"""Model-usage capture: every analyst (and the synthesis step) reports the tokens its own invocation used."""
from types import SimpleNamespace

import json
import logging

import pytest
from pydantic import BaseModel
from strands import Agent
from strands.models import Model

from fundamentals import test_financial_data_agent as tfa
from fundamentals import test_news_sentiment_agent as tna
from fundamentals import test_risk_agent as tra
from fundamentals import test_synthesis_agent as ts
from fundamentals import test_valuation_agent as tva
from fundamentals.agents import _common as common
from fundamentals.agents import financial_data_agent as fa
from fundamentals.agents import risk_agent as ra
from fundamentals.agents import synthesis_agent as sa
from fundamentals.agents import valuation_agent as va
from fundamentals.test_fundamentals import mock_yf  # noqa: F401  (autouse)

EXPECTED = common.Usage(input_tokens=1000, output_tokens=200, total_tokens=1200, model_calls=2)


class Metered:
    """Wraps a fake agent and bumps Strands-style cumulative metrics on every call, like a real Agent does."""

    def __init__(self, inner, input_tokens=1000, output_tokens=200, calls=2):
        self.inner, self.step = inner, (input_tokens, output_tokens, calls)
        self.event_loop_metrics = SimpleNamespace(accumulated_usage={"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}, cycle_count=0)

    messages = property(lambda self: self.inner.messages)
    model = property(lambda self: self.inner.model)

    def __call__(self, prompt, structured_output_model=None):
        result = self.inner(prompt, structured_output_model=structured_output_model)
        i, o, c = self.step
        u = self.event_loop_metrics.accumulated_usage
        u["inputTokens"] += i
        u["outputTokens"] += o
        u["totalTokens"] += i + o
        self.event_loop_metrics.cycle_count += c
        return result


def test_usage_between_snapshots():
    snap = lambda i, o, t, c, **extra: ({"inputTokens": i, "outputTokens": o, "totalTokens": t, **extra}, c)  # noqa: E731
    assert common._usage_between(snap(100, 20, 120, 1), snap(1100, 220, 1320, 3, cacheReadInputTokens=50)) == common.Usage(
        input_tokens=1000, output_tokens=200, total_tokens=1200, cache_read_tokens=50, model_calls=2)
    assert common._usage_between(None, snap(1, 1, 2, 1)) is None and common._usage_between(snap(1, 1, 2, 1), None) is None
    assert common._usage_between(snap(5, 5, 10, 2), snap(3, 3, 6, 1)).total_tokens == 0           # never negative
    assert common._usage_snapshot(SimpleNamespace()) is None
    assert common._usage_snapshot(SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage="bad"))) is None


def test_only_this_invocations_usage_is_counted_for_a_reused_agent():
    agent = Metered(tra.FakeAgent(tra._draft()))
    first = ra.assess_risk("NVDA", agent)
    second = ra.assess_risk("NVDA", agent)
    assert first.usage == EXPECTED and second.usage == EXPECTED                      # the second does not include the first
    assert agent.event_loop_metrics.accumulated_usage["totalTokens"] == 2400


def test_usage_is_none_when_the_agent_does_not_report_metrics():
    assert ra.assess_risk("NVDA", tra.FakeAgent(tra._draft())).usage is None


def test_every_analyst_and_the_synthesis_step_carry_their_usage():
    assert fa.analyze_financials("NVDA", Metered(tfa.FakeAgent(tfa._draft()))).usage == EXPECTED
    assert ra.assess_risk("NVDA", Metered(tra.FakeAgent(tra._draft()))).usage == EXPECTED
    assert tna.na.assess_sentiment("NVDA", Metered(tna.FakeAgent(tna._draft(), run_messages=tna.msgs(tna.news_call(tna.A)))), today=tna.TODAY).usage == EXPECTED
    assert va.assess_valuation("NVDA", Metered(tva.FakeAgent(tva._draft(), messages=tva._runs()))).usage == EXPECTED
    brief = sa.synthesize("NVDA", ts.team(), Metered(ts.FakeAgent(ts.sdraft()), 3000, 800, 1), today=ts.TODAY)
    assert brief.usage == common.Usage(input_tokens=3000, output_tokens=800, total_tokens=3800, model_calls=1)
    assert ts.brief().usage is None


def test_usage_survives_a_json_round_trip():
    rep = ra.assess_risk("NVDA", Metered(tra.FakeAgent(tra._draft())))
    assert rep.model_dump(mode="json")["usage"] == {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200,
                                                    "cache_read_tokens": 0, "cache_write_tokens": 0, "model_calls": 2}
    assert type(rep).model_validate(rep.model_dump(mode="json")).usage == EXPECTED


def test_run_structured_still_returns_two_values_for_older_callers():
    draft, called = common.run_structured(tra.FakeAgent(tra._draft()), "p", ra.RiskAssessmentDraft, label="risk assessment", error_cls=ra.RiskAgentError)
    assert isinstance(draft, ra.RiskAssessmentDraft) and called == list(ra.RISK_TOOLS)


# ----------------------------- a real Strands Agent against a stub model ------------ #
class Out(BaseModel):
    answer: str


class StubModel(Model):
    """Answers every request by calling the structured-output tool and reports Bedrock-style usage, like BedrockModel does."""

    def __init__(self, input_tokens=100, output_tokens=20):
        self.cfg, self.usage, self.calls = {"model_id": "stub"}, (input_tokens, output_tokens), 0

    def update_config(self, **c):
        self.cfg.update(c)

    def get_config(self):
        return self.cfg

    async def structured_output(self, output_model, prompt, system_prompt=None, **kw):
        yield {"output": output_model(answer="direct")}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        self.calls += 1
        i, o = self.usage
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{self.calls}", "name": "Out"}}}}
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"answer": "hello"})}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}
        yield {"metadata": {"usage": {"inputTokens": i, "outputTokens": o, "totalTokens": i + o}, "metrics": {"latencyMs": 5}}}


def test_usage_is_captured_from_a_real_strands_agent_and_is_per_invocation():
    agent = Agent(model=StubModel(), callback_handler=None, tools=[])
    draft, called, first = common.run_structured_with_usage(agent, "hello", Out, label="x")
    assert draft.answer == "hello" and called == ["Out"]
    assert first == common.Usage(input_tokens=100, output_tokens=20, total_tokens=120, model_calls=1)
    _, _, second = common.run_structured_with_usage(agent, "again", Out, label="x")             # the same agent, used again
    assert second == first and agent.event_loop_metrics.accumulated_usage["totalTokens"] == 240   # cumulative on the agent, per-invocation in the result
    assert common._usage_from_result(SimpleNamespace(metrics=agent.event_loop_metrics)) == first   # the second source agrees with the first


def test_the_second_source_is_used_when_the_cumulative_counters_cannot_be_read(caplog):
    class Broken(Metered):
        def __init__(self, inner):
            super().__init__(inner)
            self.event_loop_metrics = SimpleNamespace(accumulated_usage="unreadable", cycle_count=0)

        def __call__(self, prompt, structured_output_model=None):
            result = self.inner(prompt, structured_output_model=structured_output_model)
            result.metrics = SimpleNamespace(agent_invocations=[SimpleNamespace(usage={"inputTokens": 7, "outputTokens": 3, "totalTokens": 10}, cycles=[1, 2])])
            return result

    report = ra.assess_risk("NVDA", Broken(tra.FakeAgent(tra._draft())))
    assert report.usage == common.Usage(input_tokens=7, output_tokens=3, total_tokens=10, model_calls=2)


def test_unreadable_usage_is_null_and_warned_about_once(caplog):
    class Opaque(Metered):
        def __init__(self, inner):
            super().__init__(inner)
            self.event_loop_metrics = SimpleNamespace(accumulated_usage=None, cycle_count=0)

        def __call__(self, prompt, structured_output_model=None):
            return self.inner(prompt, structured_output_model=structured_output_model)

    common._WARNED_USAGE = False
    with caplog.at_level(logging.WARNING, logger=common.logger.name):
        first = ra.assess_risk("NVDA", Opaque(tra.FakeAgent(tra._draft())))
        second = ra.assess_risk("NVDA", Opaque(tra.FakeAgent(tra._draft())))
    assert first.usage is None and second.usage is None
    assert [r.message for r in caplog.records if "Token usage could not be read" in r.message] == [caplog.records[0].message]      # once, not per run
    common._WARNED_USAGE = False
    with caplog.at_level(logging.WARNING, logger=common.logger.name):
        caplog.clear()
        ra.assess_risk("NVDA", tra.FakeAgent(tra._draft()))                                     # a fake agent has no metrics at all: nothing to warn about
    assert not caplog.records

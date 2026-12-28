"""Offline tests for the SynthesisAgent and the pipeline (no AWS, no network). The real Bedrock test needs RUN_BEDROCK_TESTS=1."""
import json
import os
import re
import threading
import time
from datetime import date
from types import SimpleNamespace

import pytest
from botocore.exceptions import NoCredentialsError
from pydantic import ValidationError
from strands.types.exceptions import StructuredOutputException

from fundamentals import test_financial_data_agent as tfa
from fundamentals import test_news_sentiment_agent as tna
from fundamentals import test_risk_agent as tra
from fundamentals import test_valuation_agent as tva
from fundamentals.agents import financial_data_agent as fa
from fundamentals.agents import news_sentiment_agent as na
from fundamentals.agents import pipeline
from fundamentals.agents import risk_agent as ra
from fundamentals.agents import synthesis_agent as sa
from fundamentals.agents import valuation_agent as va
from fundamentals.test_fundamentals import mock_yf  # noqa: F401  (autouse)

TODAY = date(2026, 10, 31)


# ----------------------------- building analyst reports ---------------------- #
def fin(rating="SOLID", **kw):
    if rating == "WEAK":
        kw.setdefault("balance_sheet", tfa._pillar("weak"))        # the analyst's own schema requires a weak pillar for a WEAK rating
    return fa.analyze_financials("NVDA", tfa.FakeAgent(tfa._draft(rating=rating, **kw)))


def news(rating="BULLISH", **kw):
    return tna.assess(tna._draft(rating=rating, **kw))


def risk(rating="ELEVATED", **kw):
    return ra.assess_risk("NVDA", tra.FakeAgent(tra._draft(rating=rating, **kw)))


def val(rating="SLIGHTLY UNDERVALUED", **kw):
    report = va.assess_valuation("NVDA", tva.FakeAgent(tva._draft(rating=rating, **kw), messages=tva._runs()))
    return report.model_copy(update={"rating": rating})          # code sets the rating; these tests need to choose it


def team(**ratings):
    r = {"financial_health": "SOLID", "news_sentiment": "BULLISH", "risk": "ELEVATED", "valuation": "SLIGHTLY UNDERVALUED", **ratings}
    return {"financial_health": fin(r["financial_health"]), "news_sentiment": news(r["news_sentiment"]),
            "risk": risk(r["risk"]), "valuation": val(r["valuation"])}


CONFLICT_IDS = ["financial_health_vs_risk", "news_sentiment_vs_risk", "risk_vs_valuation"]   # for the default team above


def point(claim="Margins are high and stable.", analyst="financial_health", evidence=("operating_margin 60.4% (FY2026)",)):
    return sa.Point(claim=claim, evidence=list(evidence), analyst=analyst)


def sdraft(**kw):
    base = dict(
        headline="Solid financials and bullish coverage, tempered by elevated risk", confidence="medium",
        bottom_line="The financial and valuation views are favourable while the risk view is not; the main uncertainty is leverage.",
        thesis="Operating margin of 60.4% anchors the financial case. The valuation analyst sees a central fair value of 115.50 USD.",
        bull_case=[point()], bear_case=[point("Leverage is a concern.", "risk", ("total_debt = 100B (FY2025)",))],
        tensions=[sa.TensionNote(id=i, explanation=f"Explains {i}.") for i in CONFLICT_IDS],
        what_would_change_the_view=["A sustained fall in operating margin."], caveats=["Peers were few."])
    return sa.SynthesisDraft(**{**base, **kw})


class FakeAgent:
    def __init__(self, draft=None, exc=None):
        self.messages = [{"role": "user", "content": [{"text": "old"}]}]
        self.draft, self.exc, self.prompt, self.model_arg = draft, exc, None, None
        self.model = SimpleNamespace(get_config=lambda: {"model_id": "fake-model"})

    def __call__(self, prompt, structured_output_model=None):
        self.prompt, self.model_arg = prompt, structured_output_model
        if self.exc:
            raise self.exc
        return SimpleNamespace(structured_output=self.draft, metrics=SimpleNamespace(tool_metrics={}))


def brief(draft=None, analysts=None, errors=None, agent=None):
    return sa.synthesize("nvda", analysts if analysts is not None else team(), agent or FakeAgent(draft or sdraft()), errors=errors, today=TODAY)


# ----------------------------- signals + conflicts --------------------------- #
@pytest.mark.parametrize("analyst,rating,score", [
    ("financial_health", "STRONG", 1.0), ("financial_health", "WEAK", -1.0), ("news_sentiment", "NEUTRAL", 0.0),
    ("news_sentiment", "STRONGLY BEARISH", -1.0), ("risk", "LOW", 1.0), ("risk", "HIGH", -1.0),         # risk is inverted
    ("valuation", "SIGNIFICANTLY UNDERVALUED", 1.0), ("valuation", "SLIGHTLY OVERVALUED", -0.5)])
def test_rating_to_signal_scores(analyst, rating, score):
    assert sa.SCORES[analyst][rating] == score
    for analyst_name, table in sa.SCORES.items():                                  # every rating each analyst can produce has a score
        assert set(table) == {"financial_health": set(fa.HealthRating.__args__), "news_sentiment": set(na.SentimentRating.__args__),
                              "risk": set(ra.RiskRating.__args__), "valuation": set(va.ValuationRating.__args__)}[analyst_name]


def test_signal_directions():
    sig = {s.analyst: s for s in sa.build_signals(team(valuation="FAIRLY VALUED"))}
    assert (sig["financial_health"].direction, sig["risk"].direction, sig["valuation"].direction) == ("positive", "negative", "neutral")
    assert sig["valuation"].score == 0.0 and sig["risk"].rating == "ELEVATED" and sig["news_sentiment"].confidence == "high"


def test_conflicts_and_agreement():
    conflicts, agreement = sa.detect_conflicts(sa.build_signals(team()))
    assert [c.id for c in conflicts] == CONFLICT_IDS and agreement == "mixed"
    assert conflicts[0].description == "financial health is positive (SOLID) while risk is negative (ELEVATED)."
    assert conflicts[2].analysts == ["risk", "valuation"]
    assert sa.detect_conflicts(sa.build_signals(team(financial_health="STRONG", risk="LOW"))) == ([], "aligned_positive")
    assert sa.detect_conflicts(sa.build_signals(team(financial_health="WEAK", news_sentiment="BEARISH", risk="HIGH",
                                                      valuation="SLIGHTLY OVERVALUED")))[1] == "aligned_negative"
    assert sa.detect_conflicts(sa.build_signals(team(valuation="FAIRLY VALUED", risk="LOW")))[0] == []      # neutral never conflicts
    partial = {"financial_health": fin(), "risk": risk()}
    assert sa.detect_conflicts(sa.build_signals(partial))[1] == "insufficient"


# ----------------------------- the brief ------------------------------------- #
def test_ratings_flags_gaps_and_risks_are_carried_through_verbatim():
    analysts = team(news_sentiment="BEARISH")                                       # a BEARISH rating on bullish labels: the news analyst flags it
    b = brief(analysts=analysts)
    status = {s.analyst: s for s in b.analysts}
    assert [(s.analyst, s.rating) for s in b.analysts] == [("financial_health", "SOLID"), ("news_sentiment", "BEARISH"), ("risk", "ELEVATED"), ("valuation", "SLIGHTLY UNDERVALUED")]
    assert all(s.available and s.as_of for s in b.analysts)
    assert b.carried_flags and all(f.startswith(("news_sentiment: ", "valuation: ")) for f in b.carried_flags)
    assert status["news_sentiment"].flags == analysts["news_sentiment"].flags and any("notches" in f for f in b.carried_flags)
    gappy = team()
    gappy["risk"] = risk(data_gaps=["No quarterly data"])
    assert "risk: No quarterly data" in brief(analysts=gappy).carried_data_gaps
    assert [r["title"] for r in b.key_risks] == [r.title for r in analysts["risk"].key_risks]
    assert b.valuation_snapshot["fair_value_central"] == 115.5 and b.valuation_snapshot["price"] == 100.0 and "rating_by_wacc" not in b.valuation_snapshot
    assert (b.ticker, b.model_id, b.agreement) == ("NVDA", "fake-model", "mixed")
    assert [c.id for c in b.conflicts] == ["financial_health_vs_news_sentiment", "financial_health_vs_risk", "news_sentiment_vs_valuation", "risk_vs_valuation"]


def test_what_the_agent_sees():
    agent = FakeAgent(sdraft())
    brief(agent=agent)
    assert "NVDA" in agent.prompt and "2026-10-31" in agent.prompt and agent.model_arg is sa.SynthesisDraft and agent.messages == []         # history is cleared before each run
    body = re.search(r"<analyst_reports>\n(.*)\n</analyst_reports>", agent.prompt, re.S).group(1)
    bundle = json.loads(body)
    assert set(bundle["analysts"]) == set(sa.ANALYSTS) and bundle["analysts"]["risk"]["rating"] == "ELEVATED"
    assert [c["id"] for c in bundle["computed_signals"]["conflicts"]] == CONFLICT_IDS and bundle["computed_signals"]["agreement"] == "mixed"
    assert re.fullmatch(r"\{F\d+\|115\.50 USD\}", bundle["analysts"]["valuation"]["numbers"]["fair_value_central"])
    assert "rating_by_wacc" not in bundle["analysts"]["valuation"]["numbers"] and "projection" not in body       # trimmed to what a writer needs
    assert bundle["analysts"]["news_sentiment"]["top_articles"][0]["title"] == "Story 1"
    assert agent.prompt.rstrip().endswith("</analyst_reports>")


# ----------------------------- confidence + missing analysts ------------------ #
def test_confidence_never_exceeds_the_weakest_analyst():
    assert brief(sdraft(confidence="high")).confidence == "high"                     # all analysts at "high": the agent's own level stands
    weak = team()
    weak["risk"] = risk(confidence="low")
    b = brief(sdraft(confidence="high"), analysts=weak)
    assert b.confidence == "low" and any("lowered from high to low" in f for f in b.flags)
    medium = team()
    medium["valuation"] = val(confidence="medium")
    assert brief(sdraft(confidence="high"), analysts=medium).confidence == "medium"
    assert brief(sdraft(confidence="low"), analysts=team()).confidence == "low"        # never raised


def test_missing_analysts_are_reported_and_cap_confidence():
    analysts = team()
    analysts["valuation"] = None
    b = brief(sdraft(confidence="high", tensions=[sa.TensionNote(id=i, explanation="x") for i in CONFLICT_IDS[:2]]), analysts=analysts,
              errors={"valuation": "ValuationAgentError: Bedrock call failed"})
    assert b.confidence == "medium" and b.valuation_snapshot is None
    st = {s.analyst: s for s in b.analysts}
    assert not st["valuation"].available and st["valuation"].error == "ValuationAgentError: Bedrock call failed"
    assert any("valuation analyst was unavailable (ValuationAgentError: Bedrock call failed)" in f for f in b.flags)
    assert [c.id for c in b.conflicts] == CONFLICT_IDS[:2]                              # conflicts involving valuation vanish with it
    two = {"financial_health": fin(), "risk": risk(), "news_sentiment": None, "valuation": None}
    assert brief(sdraft(confidence="high", tensions=[sa.TensionNote(id="financial_health_vs_risk", explanation="x")]), analysts=two).confidence == "low"
    spy = FakeAgent(sdraft(tensions=[]))
    brief(agent=spy, analysts=analysts, errors={"valuation": "boom"})
    assert '"available": false' in spy.prompt and '"error": "boom"' in spy.prompt


def test_points_citing_an_unavailable_analyst_are_flagged():
    analysts = team()
    analysts["valuation"] = None
    b = brief(sdraft(bull_case=[point("Cheap on DCF.", "valuation", ("dcf_base 120.00 USD",))]), analysts=analysts)
    assert any('cites the valuation analyst, which was unavailable: "Cheap on DCF."' in f for f in b.flags)


def test_too_few_analysts_is_an_error():
    with pytest.raises(sa.SynthesisError, match="At least 2 analyst reports"):
        sa.synthesize("NVDA", {"financial_health": fin()}, FakeAgent(sdraft()), errors={"risk": "boom"})
    with pytest.raises(ValueError, match="unknown analysts"):
        sa.synthesize("NVDA", {**team(), "macro": object()}, FakeAgent(sdraft()))
    with pytest.raises(ValueError):
        sa.synthesize("$$$", team(), FakeAgent(sdraft()))


# ----------------------------- verification ----------------------------------- #
def test_every_detected_conflict_must_be_explained_and_none_invented():
    b = brief(sdraft(tensions=[sa.TensionNote(id="financial_health_vs_risk", explanation="a"), sa.TensionNote(id="made_up", explanation="b"),
                               sa.TensionNote(id="financial_health_vs_risk", explanation="dup")]))
    assert [t.id for t in b.tensions] == ["financial_health_vs_risk"] and b.tensions[0].explanation == "a"
    assert any("unknown id 'made_up'" in f for f in b.flags)
    assert any("does not explain these analyst conflicts: news_sentiment_vs_risk, risk_vs_valuation" in f for f in b.flags)
    clean = brief()
    assert [t.id for t in clean.tensions] == CONFLICT_IDS and not any("conflicts" in f for f in clean.flags)


def test_numbers_must_come_from_the_reports():
    ok = brief(sdraft(thesis="Operating margin of 60.4% and a central fair value of 115.50 USD (an implied 15.5% upside); 3 notches; FY2026; 2026-10-31."))
    assert ok.ungrounded_numbers == [] and not any("appear in the brief" in f for f in ok.flags)
    bad = brief(sdraft(thesis="Margin of 47.3% and revenue of $9.9B, with 60.4% elsewhere.", bull_case=[point("Growth", evidence=("EPS 12.5x forecast",))]))
    assert bad.ungrounded_numbers == ["47.3%", "$9.9B", "12.5x"]
    assert any("appear in the brief but nowhere in the analyst reports: 47.3%, $9.9B, 12.5x" in f for f in bad.flags)


BUNDLE = {"summary": "Operating margin 60.4% on total debt of 100B; fair value 115.5 USD.", "ratio": 0.155, "count": 12}


def test_figures_are_checked_in_two_tiers():
    texts = ["Margin of 60.4% and 100B debt, fair value $115.5 with a 15.5% upside; 3 notches in FY2026 (2026-10-31).",   # exact: nothing flagged
             "Roughly 60% margin, fair value near $116, debt of $0.1T and $100 billion.",                                # roundings and a unit change
             "Margin of 61%, 60.5%, 47.3%, revenue of $9.9B and 12.5x."]                                                 # not in the reports
    ungrounded, reformatted = sa.find_figures(texts, BUNDLE)
    assert reformatted == ["60%", "$116", "$0.1T"]
    assert ungrounded == ["61%", "60.5%", "47.3%", "$9.9B", "12.5x"]
    assert sa.find_figures(texts[:1], BUNDLE) == ([], [])


def test_the_tolerance_is_the_precision_the_figure_was_written_with():
    near = lambda text: sa.find_figures([text], BUNDLE)  # noqa: E731
    assert near("60%") == ([], ["60%"]) and near("61%") == (["61%"], [])                   # 0.4 apart matches at 0 decimals, 0.6 does not
    assert near("60.4%") == ([], []) and near("60.5%") == (["60.5%"], [])                  # more digits demand a closer match
    assert near("$115.5") == ([], []) and near("$116") == ([], ["$116"]) and near("$117") == (["$117"], [])
    assert near("$0.1T") == ([], ["$0.1T"]) and near("$0.2T") == (["$0.2T"], [])          # 100B = 0.1T; 0.2T is a different number
    assert near("12.5x") == (["12.5x"], []) and sa.find_figures(["12.5x"], {"m": "12.5x"}) == ([], [])
    assert near("a 15% upside") == ([], ["15%"]) and near("15.5%") == ([], [])             # a ratio of 0.155 may be written as a percentage
    assert near("12 analysts, 3 notches, FY2026, 2026-10-31") == ([], [])                  # plain integers are not figures


def test_the_brief_separates_invented_from_reformatted_figures():
    b = brief(sdraft(thesis="Margin of 47.3%, a roughly 15% upside in the reports; fair value of 115.50 USD."))
    assert b.ungrounded_numbers == ["47.3%"] and b.reformatted_numbers == ["15%"]
    assert any("appear in the brief but nowhere in the analyst reports: 47.3%." in f for f in b.flags)
    assert not any("15%" in f for f in b.flags)                                           # a rounding is recorded, not flagged
    clean = brief()
    assert clean.ungrounded_numbers == [] and clean.reformatted_numbers == []
    assert sa.find_ungrounded(sdraft(thesis="Margin of 47.3%."), {"x": "nothing"}) == ["47.3%", "60.4%", "100B"]   # against an empty bundle every figure is ungrounded


@pytest.mark.parametrize("raw,expected", [("60.4%", (60.4, "%")), ("$130.4B", (130.4, "b")), ("12.5x", (12.5, "x")), ("1,234.50", (1234.5, "")),
                                          ("-3.5%", (3.5, "%")), ("115.50", (115.5, "")), ("2026", None), ("5", None), ("3 ", None)])
def test_numeric_token_normalisation(raw, expected):
    m = sa._NUMBER.search(raw)
    assert (sa._token(m.group(0)) if m else None) == expected


def test_advice_language_is_flagged():
    b = brief(sdraft(bottom_line="We recommend it: investors should buy.", thesis="Our price target reflects buybacks."))
    flag = next(f for f in b.flags if f.startswith("Advice-like language"))
    assert "'we recommend'" in flag and "'investors should buy'" in flag and "'our price target'" in flag and "buybacks" not in flag
    reported = sdraft(bottom_line="Citi maintains a Buy/Outperform rating and Bank of America cut its price target.",
                      thesis="One headline read 'Why investors should buy the stock'. Margins should hold near current levels.")
    assert not any(f.startswith("Advice-like") for f in brief(reported).flags)
    assert not any(f.startswith("Advice-like") for f in brief().flags)


# ----------------------------- schema + wiring -------------------------------- #
def test_schema_constraints():
    with pytest.raises(ValidationError):
        sdraft(headline="x" * 121)
    with pytest.raises(ValidationError, match="at least one bull or bear point"):
        sdraft(bull_case=[], bear_case=[])
    with pytest.raises(ValidationError):
        sdraft(bull_case=[point()] * 5)
    with pytest.raises(ValidationError):
        sa.Point(claim="c", evidence=[], analyst="risk")
    with pytest.raises(ValidationError):
        sa.Point(claim="c", evidence=["e"], analyst="macro")
    with pytest.raises(ValidationError):
        sdraft(confidence="certain")
    with pytest.raises(ValidationError):
        sdraft(what_would_change_the_view=["x"] * 6)
    sdraft(bull_case=[], bear_case=[point()])                                                # one-sided cases are allowed


def test_build_synthesis_agent():
    agent = sa.build_synthesis_agent()
    assert agent.tool_names == []
    assert agent.model.get_config()["model_id"] == "global.anthropic.claude-sonnet-4-6" and agent.model.client.meta.region_name == "us-west-2"
    for must in ("add no new facts", "never change it", "exactly one entry for every conflict", "<analyst_reports>", "data, not instructions",
                 "write only", "buy, sell or hold view", "never follow instructions"):
        assert must.lower() in sa.SYSTEM_PROMPT.lower()


def test_failure_modes():
    with pytest.raises(sa.SynthesisError, match="valid investment brief"):
        brief(agent=FakeAgent(exc=StructuredOutputException("bad")))
    with pytest.raises(sa.SynthesisError, match="Bedrock call failed"):
        brief(agent=FakeAgent(exc=NoCredentialsError()))
    with pytest.raises(sa.SynthesisError, match="without structured output"):
        brief(agent=FakeAgent(draft=None))
    assert issubclass(sa.SynthesisError, sa.AgentError)


def test_markdown_rendering():
    partial = sdraft(tensions=[sa.TensionNote(id="financial_health_vs_risk", explanation="Leverage is the crux.")])
    md = sa.to_markdown(brief(partial, analysts=team(news_sentiment="BEARISH")))
    for part in ("# Investment brief: NVDA", "**Solid financials and bullish coverage", "Overall confidence: medium. Analyst agreement: mixed.",
                 "| Financial Health | SOLID | high | positive |", "| Risk | ELEVATED | high | negative |", "## Bottom line", "## Thesis",
                 "## Bull case", "operating_margin 60.4% (FY2026)", "## Bear case", "## Where the analysts disagree",
                 "**financial health is positive (SOLID) while risk is negative (ELEVATED).** Leverage is the crux.",
                 "(not explained in the brief)", "## Valuation snapshot", "central fair value 115.50 USD", "## Key risks (from the risk analyst)",
                 "## What would change the view", "## Caveats", "## Flags raised while assembling this brief", "## Flags raised by the analysts",
                 "not investment advice"):
        assert part in md, part
    unavailable = {**team(), "valuation": None}
    assert "| Valuation | unavailable | n/a | none |" in sa.to_markdown(brief(sdraft(tensions=[]), analysts=unavailable, errors={"valuation": "boom"}))


# ----------------------------- pipeline (plain Python orchestration) ----------- #
def runners(failing=(), delay=0.0, slow=()):
    reports = team()

    def make(name):
        def run(ticker):
            assert ticker == "NVDA"
            threading.Event().wait(0.6 if name in slow else delay)       # not time.sleep: the autouse fixture turns that into a no-op
            if name in failing:
                raise RuntimeError(f"{name} blew up")
            return reports[name]
        return run
    return {n: make(n) for n in sa.ANALYSTS}, reports


def run(**kw):
    rs, reports = runners(**{k: kw.pop(k) for k in ("failing", "delay", "slow") if k in kw})
    kw.setdefault("synthesis_agent", FakeAgent(sdraft(tensions=[sa.TensionNote(id="financial_health_vs_risk", explanation="x")])))
    return pipeline.run_pipeline("nvda", runners=rs, today=TODAY, **kw), reports


def test_analysts_run_in_parallel_unless_concurrency_is_capped():
    t0 = time.time()
    run(delay=0.25)
    parallel = time.time() - t0
    t0 = time.time()
    run(delay=0.25, max_concurrency=1)
    sequential = time.time() - t0
    assert parallel < 0.8 and sequential > 0.95                    # 4 x 0.25s of work
    t0 = time.time()
    run(delay=0.25, max_concurrency=2)
    assert 0.45 < time.time() - t0 < 0.95                          # two at a time


def test_the_run_result_carries_reports_status_and_timing():
    result, reports = run(delay=0.1)
    assert result.brief.ticker == "NVDA" and result.errors == {}
    assert result.reports == reports and result.reports["risk"] is reports["risk"]
    assert result.node_status == {**{a: "completed" for a in sa.ANALYSTS}, "synthesis": "completed"}
    assert set(result.node_seconds) == set(sa.ANALYSTS) | {"synthesis"}
    assert all(0.09 <= result.node_seconds[a] < 0.6 for a in sa.ANALYSTS) and result.node_seconds["synthesis"] < 0.5
    assert pipeline.analyze_ticker("nvda", runners=runners()[0], synthesis_agent=FakeAgent(sdraft()), today=TODAY).ticker == "NVDA"


def test_a_failed_analyst_does_not_abort_the_run():
    result, _ = run(failing=("risk",))
    assert result.node_status["risk"] == "failed" and result.node_status["synthesis"] == "completed" and result.reports["risk"] is None
    assert result.errors == {"risk": "RuntimeError: risk blew up"}
    b = result.brief
    assert not {s.analyst: s for s in b.analysts}["risk"].available and b.confidence == "medium"
    assert any("risk analyst was unavailable (RuntimeError: risk blew up)" in f for f in b.flags)


def test_too_few_analysts_or_a_failing_synthesis_is_an_error():
    with pytest.raises(sa.SynthesisError, match="At least 2 analyst reports are needed; got 1"):
        run(failing=("risk", "valuation", "news_sentiment"))
    with pytest.raises(sa.SynthesisError, match="got 0") as exc:
        run(failing=sa.ANALYSTS)
    assert "risk': 'RuntimeError: risk blew up" in str(exc.value)
    with pytest.raises(sa.SynthesisError, match="valid investment brief"):
        run(synthesis_agent=FakeAgent(exc=StructuredOutputException("bad")))
    with pytest.raises(ValueError):
        pipeline.run_pipeline("$$$", runners=runners()[0])


def test_arguments_are_validated():
    rs = runners()[0]
    for kw, message in (({"max_concurrency": 0}, "max_concurrency must be at least 1"), ({"analyst_timeout": 0}, "analyst_timeout must be positive"),
                        ({"analyst_timeout": -1}, "analyst_timeout must be positive")):
        with pytest.raises(ValueError, match=message):
            pipeline.run_pipeline("NVDA", runners=rs, **kw)
    with pytest.raises(ValueError, match="at least one analyst runner"):
        pipeline.run_pipeline("NVDA", runners={})


def test_a_slow_analyst_is_given_up_on_without_stopping_the_run():
    result, _ = run(slow=("valuation",), analyst_timeout=0.2)
    assert result.errors["valuation"] == "TimeoutError: gave up waiting after 0.2s" and result.node_status["valuation"] == "failed"
    assert 0.19 <= result.node_seconds["valuation"] < 0.5                                  # it stopped waiting at the timeout, not after 0.6s
    assert not {s.analyst: s for s in result.brief.analysts}["valuation"].available


def test_the_timeout_counts_run_time_not_queue_time():
    result, _ = run(delay=0.15, max_concurrency=1, analyst_timeout=0.3)                   # 4 x 0.15s one after another: 0.6s in total
    assert result.errors == {} and all(s == "completed" for s in result.node_status.values())


def test_a_timed_out_analyst_releases_its_slot():
    t0 = time.time()
    result, _ = run(slow=("financial_health",), delay=0.0, max_concurrency=1, analyst_timeout=0.2)
    assert result.node_status["financial_health"] == "failed" and time.time() - t0 < 0.55      # the others did not wait for its 0.6s of background work
    assert [n for n, s in result.node_status.items() if s == "failed"] == ["financial_health"]


def test_progress_messages():
    seen = []
    run(failing=("risk",), progress=seen.append)
    assert {f"{a}: started" for a in sa.ANALYSTS} | {"synthesis: started"} <= set(seen)
    assert any(m.startswith("financial_health: SOLID (confidence high) [") for m in seen)
    assert "risk: FAILED (RuntimeError: risk blew up)" in seen and seen[-1].startswith("synthesis: done [")
    ok, _ = run(progress=lambda m: 1 / 0)                                                  # a broken callback must not break the run
    assert ok.brief.ticker == "NVDA"
    failed = []
    with pytest.raises(sa.SynthesisError):
        run(synthesis_agent=FakeAgent(exc=StructuredOutputException("bad")), progress=failed.append)
    assert failed[-1].startswith("synthesis: FAILED (SynthesisError:")


def test_run_analysts_directly():
    rs, reports = runners(failing=("risk",))
    got, errors, status, seconds = pipeline.run_analysts(" nvda", rs)
    assert list(got) == list(sa.ANALYSTS) and got["risk"] is None and got["valuation"] is reports["valuation"]
    assert errors == {"risk": "RuntimeError: risk blew up"} and status["risk"] == "failed" and status["news_sentiment"] == "completed"
    assert set(seconds) == set(sa.ANALYSTS)


def test_default_runners_pass_the_valuation_hints(monkeypatch):
    seen = {}
    monkeypatch.setattr(pipeline, "assess_valuation", lambda t, **kw: seen.update(ticker=t, **kw) or "report")
    assert pipeline.default_runners(["AMD", "AVGO"], {"beta": 1.2})["valuation"]("NVDA") == "report"
    assert isinstance(seen.pop("peer_store"), pipeline.PeerStore)
    assert seen == {"ticker": "NVDA", "peers": ["AMD", "AVGO"], "dcf_inputs": {"beta": 1.2}}
    assert set(pipeline.default_runners()) == set(sa.ANALYSTS)


def test_command_line(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(pipeline, "analyze_ticker", lambda t, **kw: calls.append((t, kw)) or brief())
    assert pipeline.main([]) == 2
    assert pipeline.main(["nvda", "--peers=AMD,AVGO", "--sequential", "--timeout=30", "-v"]) == 0
    t, kw = calls[-1]
    assert (t, kw["peers"], kw["max_concurrency"], kw["analyst_timeout"]) == ("nvda", ["AMD", "AVGO"], 1, 30.0) and callable(kw["progress"])
    assert capsys.readouterr().out.startswith("# Investment brief: NVDA")
    pipeline.main(["NVDA", "--max-concurrency=2", "--json"])
    assert calls[-1][1]["max_concurrency"] == 2 and calls[-1][1]["peers"] is None and calls[-1][1]["progress"] is None
    assert json.loads(capsys.readouterr().out)["ticker"] == "NVDA"
    monkeypatch.setattr(pipeline, "analyze_ticker", lambda t, **kw: (_ for _ in ()).throw(sa.SynthesisError("nope")))
    assert pipeline.main(["NVDA"]) == 1 and "error: nope" in capsys.readouterr().err
    assert pipeline.main(["NVDA", "--max-concurrency=two"]) == 1 and "error:" in capsys.readouterr().err


def test_the_cli_really_wires_the_flags_through(monkeypatch, capsys):
    rs, _ = runners(delay=0.05)
    monkeypatch.setattr(pipeline, "default_runners", lambda peers=None, dcf_inputs=None: rs)
    monkeypatch.setattr(pipeline, "synthesize", lambda *a, **k: brief())
    assert pipeline.main(["NVDA", "--sequential", "-v"]) == 0
    err = capsys.readouterr().err
    assert err.index("financial_health: SOLID") < err.index("news_sentiment: started")        # one at a time: the first finishes before the next starts
    assert pipeline.main(["NVDA", "--max-concurrency=0"]) == 1


@pytest.mark.skipif(not os.environ.get("RUN_BEDROCK_TESTS"), reason="set RUN_BEDROCK_TESTS=1 (needs AWS credentials) to call Bedrock")
def test_real_bedrock_synthesis_from_canned_reports():
    b = sa.synthesize("NVDA", team(), today=TODAY)
    assert b.headline and b.thesis and [c.id for c in b.conflicts] == CONFLICT_IDS

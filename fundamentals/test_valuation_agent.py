"""Offline tests for the company profile tool, the new Strands wrappers and the ValuationAgent (no AWS, no network).
The real Bedrock test needs RUN_BEDROCK_TESTS=1."""
import json
import os
from datetime import date
from types import SimpleNamespace

import pytest
from botocore.exceptions import NoCredentialsError
from pydantic import ValidationError
from strands.types.exceptions import StructuredOutputException

from fundamentals import profile, statements
from fundamentals.agents import strands_tools as stl
from fundamentals.agents import valuation_agent as va
from fundamentals.agents._common import extract_tool_runs
from fundamentals.tools import call_tool
# importing these fixtures activates the yfinance mock (autouse) and the peer/Rich test data
from fundamentals.test_fundamentals import RichTicker, fixed_now, mock_yf, peer_env, rich  # noqa: F401


@pytest.fixture(autouse=True)
def _clear_profile_cache():
    profile._CACHE.clear()


# ----------------------------- company profile ----------------------------- #
INFO = {"longName": "Acme Corp", "sector": "Technology", "industry": "Semiconductors", "country": "United States",
        "exchange": "NMS", "currency": "USD", "marketCap": 1.2e12, "longBusinessSummary": "x" * 900}


def test_profile_fields_and_truncation(rich, monkeypatch):
    monkeypatch.setattr(statements.yf, "Ticker", lambda s: type("T", (RichTicker,), {"info": INFO})())
    p = profile.get_company_profile("acme")
    assert (p.ticker, p.name, p.sector, p.industry, p.country) == ("ACME", "Acme Corp", "Technology", "Semiconductors", "United States")
    assert p.market_cap == 1.2e12 and p.currency == "USD" and len(p.business_summary) == profile.SUMMARY_CHARS
    out = call_tool("get_company_profile", {"ticker": "ACME"})
    assert out["ok"] and out["data"]["name"] == "Acme Corp" and "never zero" in out["data"]["notes"]


def test_profile_falls_back_to_market_data_when_info_fails(rich, monkeypatch):
    class NoInfo(RichTicker):
        @property
        def info(self):
            raise RuntimeError("boom")
    monkeypatch.setattr(statements.yf, "Ticker", NoInfo)
    p = profile.get_company_profile("ACME")
    assert p.name is None and p.sector is None and p.market_cap == pytest.approx(1.25e12) and p.currency == "USD"


def test_profile_with_nothing_found_raises(rich, monkeypatch):
    class Nothing(RichTicker):
        info = {}
        fast_info = SimpleNamespace()
        def history(self, **kw):
            import pandas as pd
            return pd.DataFrame({"Close": []})
    monkeypatch.setattr(statements.yf, "Ticker", Nothing)
    with pytest.raises(statements.FinancialDataError):
        profile.get_company_profile("ZZZZ")
    assert call_tool("get_company_profile", {"ticker": "ZZZZ"})["error_type"] == "data_unavailable"


# ----------------------------- strands wrappers ---------------------------- #
def test_dcf_and_peer_wrappers_return_json(peer_env):
    d = json.loads(stl.run_dcf("AAPL", "fiscal_year", wacc=0.09))
    assert d["ok"] and d["data"]["wacc"]["source"] == "override" and set(d["data"]["scenarios"]) == {"bear", "base", "bull"}
    assert json.loads(stl.run_dcf("AAPL", "fiscal_year"))["data"]["wacc"]["source"] == "capm"      # unset optionals are omitted
    p = json.loads(stl.compute_peer_valuation("AAPL", ["P1", "P2", "P3"], "fiscal_year"))
    assert p["ok"] and p["data"]["peers_used"] == ["P1", "P2", "P3"]
    assert json.loads(stl.compute_peer_valuation("AAPL", []))["error_type"] == "invalid_arguments"
    assert json.loads(stl.run_dcf("AAPL", "fiscal_year", wacc=0.5))["error_type"] == "invalid_arguments"


def test_wrapper_specs():
    spec = lambda t: t.tool_spec["inputSchema"]["json"]  # noqa: E731
    assert spec(stl.run_dcf)["required"] == ["ticker"] and "wacc" in spec(stl.run_dcf)["properties"]
    assert set(spec(stl.compute_peer_valuation)["required"]) == {"ticker", "peers"}
    assert spec(stl.get_company_profile)["required"] == ["ticker"]
    assert "never supply" in stl.run_dcf.tool_spec["description"].lower()


# ----------------------------- tool-run parsing ---------------------------- #
def _msgs(*calls):
    out = []
    for i, (name, inp, result) in enumerate(calls):
        text = result if isinstance(result, str) else json.dumps(result)
        out.append({"role": "assistant", "content": [{"text": "thinking"}, {"toolUse": {"toolUseId": f"t{i}", "name": name, "input": inp}}]})
        out.append({"role": "user", "content": [{"toolResult": {"toolUseId": f"t{i}", "status": "success", "content": [{"text": text}]}}]})
    return out


DCF_OK = {"ok": True, "data": {"ticker": "NVDA", "currency": "USD", "price": 100.0, "scenarios": {
    "bear": {"value_per_share": 80.0, "upside_vs_price": -0.2}, "base": {"value_per_share": 120.0, "upside_vs_price": 0.2},
    "bull": {"value_per_share": 160.0, "upside_vs_price": 0.6}}}}
PEERS_OK = {"ok": True, "data": {"price": 100.0, "currency": "USD", "basis": "ttm", "peers_used": ["A", "B", "C"],
                                 "peers_failed": {"D": "no data"}, "implied_price_median_of_medians": 110.0, "stats": [
    {"multiple": "pe", "implied_price_low": 90.0, "implied_price_mid": 110.0, "implied_price_high": 130.0},
    {"multiple": "ev_to_ebitda", "implied_price_low": 100.0, "implied_price_mid": 112.0, "implied_price_high": 140.0},
    {"multiple": "price_to_sales", "reason": "fewer_than_3_peers_with_a_usable_price_to_sales"}]}}
PROFILE_OK = {"ok": True, "data": {"ticker": "NVDA", "name": "Acme"}}


def _runs(*extra, dcf=DCF_OK, peers=PEERS_OK):
    return _msgs(("get_company_profile", {"ticker": "NVDA"}, PROFILE_OK),
                 ("compute_peer_valuation", {"ticker": "NVDA", "peers": ["a", "B", "C", "D"]}, peers),
                 ("run_dcf", {"ticker": "NVDA"}, dcf), *extra)


def test_extract_tool_runs_pairs_calls_and_results():
    runs = extract_tool_runs(_msgs(("run_dcf", {"ticker": "X"}, DCF_OK), ("get_company_news", {"ticker": "X"}, "not json"))
                             + [{"role": "user", "content": [{"text": "hello"}]}, "garbage", {"content": None}])
    assert [r.name for r in runs] == ["run_dcf", "get_company_news"]
    assert runs[0].input == {"ticker": "X"} and runs[0].output["ok"] is True and runs[1].output is None
    assert extract_tool_runs([]) == [] and extract_tool_runs(None) == []


# ----------------------------- numbers + rating ---------------------------- #
@pytest.mark.parametrize("upside,expected", [
    (0.60, "SIGNIFICANTLY UNDERVALUED"), (0.25, "SIGNIFICANTLY UNDERVALUED"), (0.2499, "SLIGHTLY UNDERVALUED"),
    (0.10, "SLIGHTLY UNDERVALUED"), (0.0999, "FAIRLY VALUED"), (0.0, "FAIRLY VALUED"), (-0.0999, "FAIRLY VALUED"),
    (-0.10, "SLIGHTLY OVERVALUED"), (-0.2499, "SLIGHTLY OVERVALUED"), (-0.25, "SIGNIFICANTLY OVERVALUED")])
def test_mechanical_rating_bands(upside, expected):
    assert va.mechanical_rating(upside) == expected


def test_compute_numbers_hand_checked():
    n = va.compute_numbers(extract_tool_runs(_runs()))
    assert (n.dcf_bear, n.dcf_base, n.dcf_bull) == (80.0, 120.0, 160.0) and n.price == 100.0 and n.currency == "USD"
    assert (n.peers_low, n.peers_mid, n.peers_high) == (95.0, 111.0, 135.0)            # medians across the two usable multiples
    assert n.fair_value_central == 115.5                                                # median of 120 and 111
    assert (n.fair_value_low, n.fair_value_high) == (80.0, 160.0)
    assert n.implied_upside == pytest.approx(0.155) and n.mechanical_rating == "SLIGHTLY UNDERVALUED"


def test_numbers_use_the_last_successful_run_and_handle_gaps():
    better = {"ok": True, "data": {**DCF_OK["data"], "scenarios": {k: {**v, "value_per_share": v["value_per_share"] + 10}
                                                                    for k, v in DCF_OK["data"]["scenarios"].items()}}}
    n = va.compute_numbers(extract_tool_runs(_runs(("run_dcf", {"ticker": "NVDA"}, better), ("run_dcf", {"ticker": "NVDA"},
                                                                                           {"ok": False, "error_type": "valuation_not_applicable"}))))
    assert n.dcf_base == 130.0                                                          # the failed call after it is ignored
    only_peers = va.compute_numbers(extract_tool_runs(_runs(dcf={"ok": False, "error_type": "valuation_not_applicable"})))
    assert only_peers.dcf_base is None and only_peers.fair_value_central == 111.0
    none = va.compute_numbers(extract_tool_runs(_runs(dcf={"ok": False}, peers={"ok": False})))
    assert none.fair_value_central is None and none.mechanical_rating is None and none.implied_upside is None


def test_currency_mismatch_excludes_dcf_from_the_range():
    mismatched = {"ok": True, "data": {**DCF_OK["data"], "scenarios": {k: {"value_per_share": v["value_per_share"]}
                                                                        for k, v in DCF_OK["data"]["scenarios"].items()}}}
    n = va.compute_numbers(extract_tool_runs(_runs(dcf=mismatched)))
    assert n.dcf_comparable is False and n.dcf_base == 120.0 and n.fair_value_central == 111.0 and n.fair_value_low == 95.0


# ----------------------------- agent --------------------------------------- #
def test_build_agent_wires_model_tools_and_prompt():
    agent = va.build_valuation_agent()
    assert sorted(agent.tool_names) == sorted(va.VALUATION_TOOLS)
    assert agent.model.get_config()["model_id"] == "global.anthropic.claude-sonnet-4-6"
    assert agent.model.client.meta.region_name == "us-west-2"
    for must in ("Choosing peers", "never include the target", "from memory", "ONE notch", "SIGNIFICANTLY UNDERVALUED",
                 "SIGNIFICANTLY OVERVALUED", "terminal value", "user-supplied", "At most 2 extra rounds", "null",
                 "merely because WACC inputs", "wacc_sensitivity", "maintained table"):
        assert must.lower() in va.SYSTEM_PROMPT.lower()


def _method(level="medium"):
    return va.MethodView(reliability=level, commentary="Reasonable.", key_figures=[
        va.FigurePoint(name="base_value_per_share", value="120.00 USD", source="run_dcf")])


def _peer(t):
    return va.PeerChoice(ticker=t, name=f"{t} Inc", rationale="Direct competitor with similar economics.", comparability="high")


def _draft(**kw):
    base = dict(rating="SLIGHTLY UNDERVALUED", rating_rationale="Central value is above the price.", confidence="high",
                summary="NVDA looks slightly undervalued ...", business_context="Designs accelerators.",
                peer_selection=[_peer("A"), _peer("B"), _peer("C")], peer_selection_rationale="Closest listed competitors.",
                excluded_candidates=[va.ExcludedPeer(ticker="D", reason="Failed to load.")],
                dcf=_method(), peers=_method(), reconciliation="Methods roughly agree.", key_assumptions=["WACC is a default"],
                caveats=[], data_gaps=[])
    return va.ValuationAgentDraft(**{**base, **kw})


class FakeAgent:
    def __init__(self, draft=None, messages=None, tools=va.VALUATION_TOOLS, exc=None):
        self.messages, self._run_messages = [{"role": "user", "content": [{"text": "old"}]}], messages if messages is not None else _runs()
        self.draft, self.tools, self.exc, self.prompt, self.model_arg = draft, tools, exc, None, None
        self.model = SimpleNamespace(get_config=lambda: {"model_id": "fake-model"})

    def __call__(self, prompt, structured_output_model=None):
        self.prompt, self.model_arg = prompt, structured_output_model
        if self.exc:
            raise self.exc
        self.messages = list(self._run_messages)            # the conversation as it stands after the run
        return SimpleNamespace(structured_output=self.draft, metrics=SimpleNamespace(tool_metrics={t: object() for t in self.tools}))


def test_assessment_adds_code_owned_numbers_and_logs_peers():
    agent = FakeAgent(_draft())
    a = va.assess_valuation(" nvda ", agent, today=date(2026, 10, 31))
    assert a.ticker == "NVDA" and a.model_id == "fake-model" and a.tools_called == list(va.VALUATION_TOOLS)
    assert a.numbers.fair_value_central == 115.5 and a.numbers.mechanical_rating == "SLIGHTLY UNDERVALUED"
    assert a.rating_alignment == "agrees" and a.flags == [] and a.confidence == "high" and a.dcf_runs == 1
    assert len(a.peer_runs) == 1 and a.peer_runs[0].requested == ["A", "B", "C", "D"] and a.peer_runs[0].used == ["A", "B", "C"]
    assert a.peer_runs[0].failed == {"D": "no data"} and a.peer_runs[0].basis == "ttm"
    assert "NVDA" in agent.prompt and "2026-10-31" in agent.prompt and agent.model_arg is va.ValuationAgentDraft


def test_rating_alignment_and_flags():
    one = va.assess_valuation("NVDA", FakeAgent(_draft(rating="FAIRLY VALUED")))
    assert one.rating_alignment == "adjusted_one_notch" and one.flags == [] and one.confidence == "high"
    far = va.assess_valuation("NVDA", FakeAgent(_draft(rating="SIGNIFICANTLY OVERVALUED")))
    assert far.rating_alignment == "diverges" and far.confidence == "medium"
    assert any("3 notches" in f and "SLIGHTLY UNDERVALUED" in f for f in far.flags)
    low = va.assess_valuation("NVDA", FakeAgent(_draft(rating="SIGNIFICANTLY OVERVALUED", confidence="medium")))
    assert low.confidence == "low"


def test_unverified_declared_peers_are_flagged():
    a = va.assess_valuation("NVDA", FakeAgent(_draft(peer_selection=[_peer("A"), _peer("B"), _peer("zzz")])))
    assert any("ZZZ" in f for f in a.flags)


def test_missing_tools_and_missing_numbers():
    a = va.assess_valuation("NVDA", FakeAgent(_draft(), tools=("get_company_profile", "run_dcf")))
    assert a.confidence == "medium" and any("compute_peer_valuation was not called" in g for g in a.data_gaps)
    nothing = va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs(dcf={"ok": False}, peers={"ok": False})))
    assert nothing.rating_alignment == "not_checkable" and nothing.confidence == "low"
    assert any("no fair-value range" in f for f in nothing.flags)
    null_ok = va.assess_valuation("NVDA", FakeAgent(_draft(rating=None, confidence="low", dcf=va.MethodView(reliability="not_available", commentary="n/a"),
                                                          peers=va.MethodView(reliability="not_available", commentary="n/a"),
                                                          peer_selection=[]),
                                                    messages=_runs(dcf={"ok": False}, peers={"ok": False})))
    assert null_ok.rating is None and null_ok.rating_alignment == "not_checkable" and null_ok.flags == []


def test_dcf_currency_mismatch_is_flagged():
    mismatched = {"ok": True, "data": {**DCF_OK["data"], "scenarios": {k: {"value_per_share": v["value_per_share"]}
                                                                        for k, v in DCF_OK["data"]["scenarios"].items()}}}
    a = va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs(dcf=mismatched)))
    assert any("different currency" in f for f in a.flags)


def test_prompt_carries_caller_hints_and_validates_them():
    agent = FakeAgent(_draft())
    va.assess_valuation("NVDA", agent, peers=["amd", "AVGO", "amd"], dcf_inputs={"risk_free_rate": 0.043, "beta": 1.2})
    assert "AMD, AVGO" in agent.prompt and "risk_free_rate=0.043" in agent.prompt and "user-supplied" in agent.prompt
    with pytest.raises(ValueError, match="unknown dcf_inputs"):
        va.assess_valuation("NVDA", FakeAgent(_draft()), dcf_inputs={"price_target": 200})
    with pytest.raises(ValueError):
        va.assess_valuation("NVDA", FakeAgent(_draft()), peers=["$$$"])


def test_failure_modes():
    with pytest.raises(va.ValuationAgentError, match="valid valuation assessment"):
        va.assess_valuation("NVDA", FakeAgent(exc=StructuredOutputException("bad")))
    with pytest.raises(va.ValuationAgentError, match="Bedrock call failed"):
        va.assess_valuation("NVDA", FakeAgent(exc=NoCredentialsError()))
    with pytest.raises(va.ValuationAgentError, match="without structured output"):
        va.assess_valuation("NVDA", FakeAgent(draft=None))
    assert issubclass(va.ValuationAgentError, va.AgentError)


def test_schema_constraints():
    with pytest.raises(ValidationError):
        _draft(rating="CHEAP")
    with pytest.raises(ValidationError, match="null rating requires confidence"):
        _draft(rating=None, confidence="medium")
    na = va.MethodView(reliability="not_available", commentary="n/a")
    with pytest.raises(ValidationError, match="rating must be null"):
        _draft(dcf=na, peers=na, peer_selection=[])
    with pytest.raises(ValidationError, match="peer_selection must list"):
        _draft(peer_selection=[])
    with pytest.raises(ValidationError, match="needs at least one key figure"):
        va.MethodView(reliability="high", commentary="c")
    with pytest.raises(ValidationError):
        _draft(peer_selection=[_peer(f"P{i}") for i in range(11)])
    with pytest.raises(ValidationError):
        _draft(key_assumptions=["x"] * 9)
    with pytest.raises(ValidationError):
        va.PeerChoice(ticker="A", name="A", rationale="r", comparability="great")


def test_markdown_rendering():
    a = va.assess_valuation("NVDA", FakeAgent(_draft(caveats=["Few peers"])))
    md = va.to_markdown(a)
    for part in ("# Valuation: NVDA", "**Rating: SLIGHTLY UNDERVALUED**", "computed by code", "| DCF bear / base / bull | 80.00 USD / 120.00 USD / 160.00 USD |",
                 "| Central fair value | 115.50 USD |", "+15.5%", "agent rating alignment: agrees", "## DCF: reliability medium",
                 "| A | A Inc | high |", "- D: Failed to load.", "Round 1: requested A, B, C, D; used A, B, C; failed D",
                 "## Reconciliation", "## Caveats", "not a forecast or investment advice"):
        assert part in md
    assert "## Flags" not in md


@pytest.mark.skipif(not os.environ.get("RUN_BEDROCK_TESTS"), reason="set RUN_BEDROCK_TESTS=1 (needs AWS credentials) to call Bedrock")
def test_real_bedrock_end_to_end(peer_env):
    a = va.assess_valuation("AAPL", peers=["P1", "P2", "P3", "P4"])
    assert a.rating is not None and a.peer_runs and a.numbers.fair_value_central is not None


# ----------------------------- WACC robustness ----------------------------- #
def dcf_with_wacc(center_values, defaults=("beta",), stale=(), comparable=True):
    """A run_dcf result whose sensitivity table holds `center_values` (base terminal growth) at WACC 7%..11%."""
    grid = [[None, None, v, None, None] for v in center_values]
    scen = {k: ({**v} if comparable else {"value_per_share": v["value_per_share"]}) for k, v in DCF_OK["data"]["scenarios"].items()}
    scen["base"] = {**scen["base"], "assumptions": {"wacc": 0.09}}
    return {"ok": True, "data": {**DCF_OK["data"], "scenarios": scen,
                                 "wacc": {"defaults_used": list(defaults), "stale_inputs": list(stale),
                                          "inputs_origin": {"beta": "default (generic)", "risk_free_rate": "table: INR ..."}},
                                 "sensitivity": {"rows_wacc": [0.07, 0.08, 0.09, 0.10, 0.11], "cols_terminal_growth": [0.015, 0.02, 0.025, 0.03, 0.035],
                                                 "value_per_share": grid}}}


MOVES_ONE_NOTCH = [150, 135, 120, 108, 98]     # central = median(DCF, peers 111): 130.5 123 115.5 109.5 104.5 -> SU SLU SLU FV FV
MOVES_TWO_NOTCHES = [200, 150, 120, 90, 70]    #                                      155.5 130.5 115.5 100.5 90.5 -> SU SU SLU FV FV
STABLE = [125, 122, 120, 118, 116]             #                                      all SLU


def test_rating_is_re_computed_across_the_wacc_range():
    n = va.compute_numbers(extract_tool_runs(_runs(dcf=dcf_with_wacc(MOVES_ONE_NOTCH))))
    assert [p.wacc for p in n.rating_by_wacc] == [0.07, 0.08, 0.09, 0.10, 0.11]
    assert [p.central for p in n.rating_by_wacc] == [130.5, 123.0, 115.5, 109.5, 104.5]
    assert [p.rating for p in n.rating_by_wacc] == ["SIGNIFICANTLY UNDERVALUED", "SLIGHTLY UNDERVALUED", "SLIGHTLY UNDERVALUED",
                                                    "FAIRLY VALUED", "FAIRLY VALUED"]
    assert n.wacc_rating_spread == 1                                                  # only the +/-1 point entries count
    assert n.wacc_defaults_used == ["beta"] and n.wacc_stale_inputs == [] and n.wacc_inputs_origin["risk_free_rate"].startswith("table")
    assert va.compute_numbers(extract_tool_runs(_runs(dcf=dcf_with_wacc(MOVES_TWO_NOTCHES)))).wacc_rating_spread == 2
    assert va.compute_numbers(extract_tool_runs(_runs(dcf=dcf_with_wacc(STABLE)))).wacc_rating_spread == 0


def test_no_wacc_robustness_without_a_comparable_dcf():
    n = va.compute_numbers(extract_tool_runs(_runs(dcf=dcf_with_wacc(MOVES_ONE_NOTCH, comparable=False))))
    assert n.rating_by_wacc == [] and n.wacc_rating_spread is None
    assert va.compute_numbers(extract_tool_runs(_runs(dcf=DCF_OK))).wacc_rating_spread is None      # older output without a sensitivity table


@pytest.mark.parametrize("values,defaults,stale,expected_confidence,capped", [
    (MOVES_ONE_NOTCH, ("beta",), (), "medium", True),        # defaulted input + the rating moves one notch: cap at medium
    (MOVES_TWO_NOTCHES, ("beta",), (), "low", True),         # moves two notches: cap at low
    (STABLE, ("beta", "risk_free_rate"), (), "high", False), # defaulted inputs but the rating does not depend on them: no cap
    (MOVES_ONE_NOTCH, (), (), "high", False),                # table / regression inputs, nothing defaulted or stale: no cap
    (MOVES_ONE_NOTCH, (), ("risk_free_rate",), "medium", True),   # a stale table entry counts like a default
])
def test_confidence_is_capped_only_when_weak_wacc_inputs_change_the_rating(values, defaults, stale, expected_confidence, capped):
    a = va.assess_valuation("NVDA", FakeAgent(_draft(confidence="high"), messages=_runs(dcf=dcf_with_wacc(values, defaults, stale))))
    assert a.confidence == expected_confidence
    assert any("across a +/-1 point WACC range" in f for f in a.flags) is capped


def test_cap_never_raises_confidence_and_the_draft_is_not_penalised_for_defaults_alone():
    a = va.assess_valuation("NVDA", FakeAgent(_draft(confidence="low"), messages=_runs(dcf=dcf_with_wacc(MOVES_ONE_NOTCH))))
    assert a.confidence == "low"
    unchanged = va.assess_valuation("NVDA", FakeAgent(_draft(confidence="medium"), messages=_runs(dcf=dcf_with_wacc(STABLE))))
    assert unchanged.confidence == "medium" and unchanged.flags == []


def test_wacc_row_in_the_markdown_report():
    a = va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs(dcf=dcf_with_wacc(MOVES_ONE_NOTCH))))
    assert "| Rating across WACC +/-1 point | 1 notch(es); weak inputs: beta |" in va.to_markdown(a)
    plain = va.assess_valuation("NVDA", FakeAgent(_draft(), messages=_runs()))
    assert "| Rating across WACC +/-1 point | n/a |" in va.to_markdown(plain)

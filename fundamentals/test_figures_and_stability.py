import pytest

from fundamentals import market_assumptions as ma
from fundamentals.agents import figures
from fundamentals.agents import synthesis_agent as sa
from fundamentals.agents import valuation_agent as va
from fundamentals.agents._common import ToolRun
from fundamentals.peer_store import PeerStore

BUNDLE = {"analysts": {"valuation": {"rating_rationale": "FCF went from -₹259.6B to ₹692.0B, backlog €24.1 billion (+28%), FY2026.",
                                     "numbers": {"currency": "INR", "price": 1377.5, "implied_upside": -0.702}}}}


def test_currency_symbols_and_magnitude_words_are_grounded():
    assert sa.find_figures(["-₹259.6B, ₹692.0B, €24.1B and €24.1 billion; price 1,377.50; 70.2% below."], BUNDLE) == ([], [])
    assert sa.find_figures(["₹999.9B"], BUNDLE)[0] == ["₹999.9B"]


def test_references_round_trip_without_doubled_signs_or_units():
    view, cat = figures.annotate(BUNDLE)
    by_text = {v: f"{{{k}}}" for k, v in cat.items()}
    assert {"-₹259.6B", "₹692.0B", "€24.1 billion", "+28%", "1,377.50 INR", "-70.2%"} <= set(by_text)
    assert "FY2026" in view["analysts"]["valuation"]["rating_rationale"]                 # years are not figures
    text = f"{by_text['-₹259.6B']} then ₹{by_text['₹692.0B']}; {by_text['€24.1 billion']} billion; {by_text['+28%']}% and {{F999}}"
    assert figures.render(text, cat) == ("-₹259.6B then ₹692.0B; €24.1 billion; +28% and [figure unavailable]", ["F999"])


def _run(name, ticker, data, **inp):
    return ToolRun(name, {"ticker": ticker, **inp}, {"ok": True, "data": data})


def _peers(ticker, mid, peers):
    stats = [{"implied_price_low": mid, "implied_price_mid": mid, "implied_price_high": mid}]
    return _run("compute_peer_valuation", ticker, {"price": 100.0, "stats": stats, "peers_used": peers}, peers=peers)


def test_other_listings_are_ignored_and_the_saved_peer_set_wins():
    runs = [_peers("TSM", 110.0, ["A", "B", "C"]), _peers("TSM", 150.0, ["D", "E", "F"]), _peers("2330.TW", 999.0, ["A", "B", "C"])]
    assert va.compute_numbers(runs, "TSM").peers_mid == 150.0
    assert va.compute_numbers(runs, "TSM", ["C", "B", "A"]).peers_mid == 110.0
    assert va.compute_numbers(runs[2:], "TSM").fair_value_central is None


def test_peer_store_keeps_the_first_set(tmp_path):
    store = PeerStore(tmp_path / "p.json")
    assert store.get("NVDA") is None
    store.save("NVDA", ["AMD", "AVGO", "QCOM"])
    store.save("NVDA", ["INTC", "MU", "ARM"])
    assert store.get("NVDA") == ["AMD", "AVGO", "QCOM"]


def test_bundled_terminal_growth(monkeypatch):
    monkeypatch.delenv(ma.ENV_VAR, raising=False)
    assert ma.terminal_growth_for("INR").rate == pytest.approx(0.05)
    assert ma.terminal_growth_for("XXX") is None


def test_synthesis_fills_references_and_repairs_once():
    from datetime import date
    from types import SimpleNamespace

    from fundamentals.test_synthesis_agent import sdraft, team

    drafts = [sdraft(thesis="Upside of 47.3%."), sdraft(thesis="Fair value is {F1}.", headline="x" * 110 + " {F1}")]

    class Agent:
        messages: list = []
        model = SimpleNamespace(get_config=lambda: {"model_id": "fake"})
        prompts: list = []

        def __call__(self, prompt, structured_output_model=None):
            self.prompts.append(prompt)
            return SimpleNamespace(structured_output=drafts[len(self.prompts) - 1], metrics=SimpleNamespace(tool_metrics={}))

    agent = Agent()
    brief = sa.synthesize("NVDA", team(), agent, today=date(2026, 10, 31))
    assert len(agent.prompts) == 2 and "'47.3%' is not a figure" in agent.prompts[1]
    assert "{F" not in brief.thesis and "{F" not in brief.headline


def test_ebitda_is_rebuilt_only_when_missing():
    from datetime import date

    from fundamentals import ratios

    def filled(flows):
        inputs = ratios.Inputs("ttm", date(2026, 9, 30), date(2026, 9, 30), flows, {}, None)
        return ratios._fill_ebitda(inputs), inputs.flows.get("ebitda")

    assert filled({"ebit": 10.0, "depreciation_amortization": 2.0, "ebitda": float("nan")}) == (True, 12.0)
    assert filled({"ebit": 10.0, "depreciation_amortization": 2.0, "ebitda": 15.0}) == (False, 15.0)
    assert filled({"ebit": 10.0}) == (False, None)


def test_code_sets_the_valuation_rating_and_keeps_the_agents_view():
    from fundamentals import test_valuation_agent as tva

    report = va.assess_valuation("NVDA", tva.FakeAgent(tva._draft(rating="SIGNIFICANTLY OVERVALUED"), messages=tva._runs()))
    assert report.rating == report.numbers.mechanical_rating != "SIGNIFICANTLY OVERVALUED"
    assert report.agent_rating == "SIGNIFICANTLY OVERVALUED" and "own view was SIGNIFICANTLY OVERVALUED" in report.rating_rationale


def test_cached_analysts_and_brief_are_not_recomputed(tmp_path, monkeypatch):
    from fundamentals import test_synthesis_agent as ts
    from fundamentals.agents import pipeline
    from fundamentals.cache import ReportCache

    monkeypatch.setenv("FUNDAMENTALS_PEER_SETS", str(tmp_path / "peers.json"))
    calls, now = [], [1_000_000.0]
    team = ts.team()
    runners = {n: (lambda t, n=n: calls.append(n) or team[n]) for n in team}
    written = ts.brief()
    monkeypatch.setattr(pipeline, "synthesize", lambda *a, **k: calls.append("brief") or written)

    def run(**kw):
        calls.clear()
        cache = ReportCache(tmp_path / "c", clock=lambda: now[0], **kw)
        result = pipeline.run_pipeline("NVDA", runners=runners, cache=cache)
        return sorted(calls), result

    assert len(run()[0]) == 5
    again, result = run()
    assert again == [] and result.reports["valuation"].rating == team["valuation"].rating and result.brief.thesis == written.thesis
    now[0] += 4 * 3600                                       # news (3h) has expired, the rest have not
    assert run()[0] == ["news_sentiment"]
    assert len(run(refresh=True)[0]) == 5


def test_cache_tokens_are_reported_and_priced_for_the_right_runs():
    from fundamentals.evals import metrics, report
    from fundamentals.evals.config import Pricing

    usage = {"input_tokens": 1000, "output_tokens": 0, "total_tokens": 3000, "cache_read_tokens": 2000, "cache_write_tokens": 0, "model_calls": 1}
    ok = {"status": "ok", "reports": {"risk": {"usage": usage}}, "brief": {"headline": "h"}}
    failed = {"status": "failed", "reports": {"risk": {"usage": {**usage, "cache_read_tokens": 10**9}}}, "brief": None}
    u = metrics.usage_and_cost([failed, ok], Pricing(1.0, 1.0, "USD"))
    assert u["per_run_tokens"]["cache_read"]["mean"] == 2000 and u["steps"]["risk"]["cache_read_mean"] == 2000
    assert u["cost"]["total"] == pytest.approx((1000 + 0.1 * 2000) / 1e6, abs=1e-4)
    assert report

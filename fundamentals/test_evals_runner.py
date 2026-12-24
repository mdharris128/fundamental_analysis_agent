"""The evaluation runner: job execution, run artifacts, resume and retry (a fake pipeline stands in for Bedrock)."""
import json
import threading
import time

import pytest

from fundamentals import test_synthesis_agent as ts
from fundamentals.agents._common import Usage
from fundamentals.agents.pipeline import PipelineRun
from fundamentals.agents.synthesis_agent import ANALYSTS, SynthesisError
from fundamentals.evals import config as ec
from fundamentals.evals import runner
from fundamentals.test_fundamentals import mock_yf  # noqa: F401  (autouse)


def make_run(ratings=None, fail=(), usage=True, seconds=None, tokens=(1000, 200), synth_tokens=(3000, 800)):
    """A realistic PipelineRun built by the real synthesis code from fake analysts."""
    reports = ts.team(**(ratings or {}))
    errors = {n: "RuntimeError: boom" for n in fail}
    for n in fail:
        reports[n] = None
    if usage:
        reports = {n: (r.model_copy(update={"usage": Usage(input_tokens=tokens[0], output_tokens=tokens[1], total_tokens=sum(tokens), model_calls=2)}) if r else None)
                   for n, r in reports.items()}
    conflicts, _ = ts.sa.detect_conflicts(ts.sa.build_signals(reports))
    cases = {}
    if {"risk", "financial_health"} & set(fail):             # the default points cite those analysts' evidence: cite one that reported
        cases = {"bull_case": [ts.point("Coverage is constructive.", "news_sentiment", ("sentiment is bullish",))],
                 "bear_case": [ts.point("Coverage is thin.", "news_sentiment", ("few articles",))]}
    draft = ts.sdraft(tensions=[ts.sa.TensionNote(id=c.id, explanation="Because.") for c in conflicts], **cases)
    brief = ts.sa.synthesize("NVDA", reports, ts.FakeAgent(draft), errors=errors, today=ts.TODAY)
    if usage:
        brief = brief.model_copy(update={"usage": Usage(input_tokens=synth_tokens[0], output_tokens=synth_tokens[1], total_tokens=sum(synth_tokens), model_calls=1)})
    secs = {n: 10.0 for n in ANALYSTS} | (seconds or {})
    return PipelineRun(brief=brief, reports=reports, errors=errors, node_seconds={**secs, "synthesis": 5.0},
                       node_status={**{n: "failed" if n in fail else "completed" for n in ANALYSTS}, "synthesis": "completed"})


def fake_pipeline(fail=(), delay=0.0, details=False, **run_kw):
    calls = []

    def fn(ticker, peers=None, dcf_inputs=None, max_concurrency=None, analyst_timeout=None, today=None):
        calls.append({"ticker": ticker, "peers": peers, "dcf_inputs": dcf_inputs, "max_concurrency": max_concurrency,
                      "analyst_timeout": analyst_timeout, "today": today})
        if delay:
            threading.Event().wait(delay)                          # not time.sleep: the autouse fixture turns that into a no-op
        if ticker in fail:
            exc = SynthesisError("At least 2 analyst reports are needed; got 1")
            if details:
                exc.pipeline_details = {"node_status": {"financial_health": "completed", "news_sentiment": "failed", "risk": "failed",
                                                        "valuation": "failed", "synthesis": "failed"},
                                        "node_seconds": {"financial_health": 3.0, "synthesis": 0.1}, "errors": {"risk": "RuntimeError: x"}}
            raise exc
        return make_run(**run_kw)

    fn.calls = calls
    return fn


def cfg(tickers=("NVDA", "AAPL"), **kw):
    return ec.config_from_dict({"eval": kw, "tickers": [{"ticker": t, "group": "g"} for t in tickers]})


def test_records_and_files(tmp_path):
    fn = fake_pipeline()
    config = ec.config_from_dict({"eval": {"repeats": 2, "max_concurrency": 2, "analyst_timeout": 30},
                                  "tickers": [{"ticker": "NVDA", "group": "tech", "peers": ["AMD", "AVGO"], "dcf_inputs": {"beta": 1.2}}, {"ticker": "TCS.NS"}]})
    records = runner.run_eval(config, tmp_path, pipeline_fn=fn)
    assert [(r["ticker"], r["repeat"]) for r in records] == [("NVDA", 1), ("NVDA", 2), ("TCS.NS", 1), ("TCS.NS", 2)]     # job order
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["NVDA__r1.json", "NVDA__r2.json", "TCS.NS__r1.json", "TCS.NS__r2.json"]
    rec = json.loads((tmp_path / "runs" / "NVDA__r1.json").read_text())
    assert rec == records[0] and rec["version"] == runner.RECORD_VERSION and rec["status"] == "ok" and rec["error"] is None
    assert (rec["group"], rec["settings"]) == ("tech", {"max_concurrency": 2, "analyst_timeout": 30.0})
    assert set(rec["reports"]) == set(ANALYSTS) and rec["brief"]["ticker"] == "NVDA" and rec["reports"]["risk"]["usage"]["input_tokens"] == 1000
    assert rec["node_status"]["synthesis"] == "completed" and rec["node_seconds"]["synthesis"] == 5.0 and rec["elapsed_seconds"] >= 0 and rec["started_at"]
    assert json.loads((tmp_path / "config.json").read_text()) == config.to_dict()
    assert not list((tmp_path / "runs").glob("*.tmp"))                                                                  # writes are atomic
    first = fn.calls[0]
    assert first == {"ticker": "NVDA", "peers": ["AMD", "AVGO"], "dcf_inputs": {"beta": 1.2}, "max_concurrency": 2, "analyst_timeout": 30.0, "today": None}
    assert fn.calls[2]["peers"] is None and fn.calls[2]["dcf_inputs"] is None


def test_unusual_tickers_get_safe_file_names(tmp_path):
    assert runner.safe_name("^GSPC") == "_GSPC" and runner.safe_name("BRK-B") == "BRK-B" and runner.safe_name("a/b c") == "a_b_c"
    assert runner.record_path(tmp_path, "RELIANCE.NS", 3).name == "RELIANCE.NS__r3.json"


def test_failed_runs_are_recorded_not_raised(tmp_path):
    fn = fake_pipeline(fail=("AAPL",), details=True)
    records = runner.run_eval(cfg(), tmp_path, pipeline_fn=fn)
    ok, bad = records
    assert ok["status"] == "ok" and bad["status"] == "error" and bad["brief"] is None and bad["reports"] == {}
    assert bad["error"] == "SynthesisError: At least 2 analyst reports are needed; got 1"
    assert bad["node_status"]["financial_health"] == "completed" and bad["node_status"]["synthesis"] == "failed" and bad["errors"] == {"risk": "RuntimeError: x"}
    bare = runner.run_eval(cfg(("AAPL",)), tmp_path / "b", pipeline_fn=fake_pipeline(fail=("AAPL",)))[0]               # no details attached
    assert bare["status"] == "error" and bare["node_status"] == {} and bare["errors"] == {}


def test_resume_skips_finished_jobs(tmp_path):
    fn = fake_pipeline()
    runner.run_eval(cfg(), tmp_path, pipeline_fn=fn)
    assert len(fn.calls) == 2
    messages = []
    again = runner.run_eval(cfg(), tmp_path, pipeline_fn=fn, progress=messages.append)
    assert len(fn.calls) == 2 and [r["status"] for r in again] == ["ok", "ok"]                                          # nothing ran again
    assert messages == ["[1/2] NVDA run 1: skipped (already ok)", "[2/2] AAPL run 1: skipped (already ok)"]
    runner.run_eval(cfg(), tmp_path, pipeline_fn=fn, resume=False)
    assert len(fn.calls) == 4                                                                                           # --no-resume runs everything again


def test_retry_failed_reruns_only_the_errors(tmp_path):
    runner.run_eval(cfg(), tmp_path, pipeline_fn=fake_pipeline(fail=("AAPL",)))
    healed = fake_pipeline()
    runner.run_eval(cfg(), tmp_path, pipeline_fn=healed)                                                                # resume alone keeps the error
    assert healed.calls == [] and json.loads(runner.record_path(tmp_path, "AAPL", 1).read_text())["status"] == "error"
    records = runner.run_eval(cfg(), tmp_path, pipeline_fn=healed, retry_failed=True)
    assert [c["ticker"] for c in healed.calls] == ["AAPL"] and [r["status"] for r in records] == ["ok", "ok"]
    assert json.loads(runner.record_path(tmp_path, "AAPL", 1).read_text())["status"] == "ok"


def test_a_corrupt_record_is_treated_as_not_done(tmp_path):
    runner.record_path(tmp_path, "NVDA", 1).parent.mkdir(parents=True)
    runner.record_path(tmp_path, "NVDA", 1).write_text("{not json")
    fn = fake_pipeline()
    runner.run_eval(cfg(("NVDA",)), tmp_path, pipeline_fn=fn)
    assert len(fn.calls) == 1 and json.loads(runner.record_path(tmp_path, "NVDA", 1).read_text())["status"] == "ok"


def test_tickers_can_run_in_parallel(tmp_path):
    t0 = time.time()
    runner.run_eval(cfg(("A1", "B2", "C3"), ticker_workers=3), tmp_path / "p", pipeline_fn=fake_pipeline(delay=0.25))
    parallel = time.time() - t0
    t0 = time.time()
    runner.run_eval(cfg(("A1", "B2", "C3"), ticker_workers=1), tmp_path / "s", pipeline_fn=fake_pipeline(delay=0.25))
    assert parallel < 0.6 and time.time() - t0 > 0.7


def test_progress_messages_and_a_broken_callback(tmp_path):
    messages = []
    runner.run_eval(cfg(("NVDA", "AAPL")), tmp_path, pipeline_fn=fake_pipeline(fail=("AAPL",)), progress=messages.append)
    assert messages[0].startswith("[1/2] NVDA run 1: ok in ") and messages[1].startswith("[2/2] AAPL run 1: error in ")
    assert messages[1].endswith("- SynthesisError: At least 2 analyst reports are needed; got 1")
    records = runner.run_eval(cfg(("KO",)), tmp_path / "x", pipeline_fn=fake_pipeline(), progress=lambda m: 1 / 0)       # must not break the run
    assert records[0]["status"] == "ok"

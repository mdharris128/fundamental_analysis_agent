"""The report renderer and the eval-harness command line (a fake pipeline stands in for Bedrock)."""
import copy
import json

import pytest

from fundamentals.evals import cli, metrics as m, report, runner
from fundamentals.test_evals_metrics import PRICING, broken, records  # noqa: F401  (the module-scoped `records` fixture)
from fundamentals.test_evals_runner import fake_pipeline, make_run
from fundamentals.test_fundamentals import mock_yf  # noqa: F401  (autouse)

CONFIG_TOML = """
[eval]
name = "demo"

[eval.pricing]
input_per_million = 3.0
output_per_million = 15.0

[[tickers]]
ticker = "NVDA"
group = "tech"

[[tickers]]
ticker = "KO"
group = "staples"
"""


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = tmp_path / "eval.toml"
    cfg.write_text(CONFIG_TOML)
    state = {"fn": fake_pipeline()}
    monkeypatch.setattr(runner, "run_pipeline", lambda ticker, **kw: state["fn"](ticker, **kw))
    return cfg, tmp_path / "out", state


# ----------------------------- report rendering -------------------------------- #
def test_formatting_helpers():
    assert report.pct(0.75) == "75.0%" and report.pct(None) == "n/a" and report.num(1234.5, 0) == "1,234" and report.num(None) == "n/a"
    assert report.dist({"a": 2, "b": 1}) == "a 2, b 1" and report.dist({}) == "-"
    assert report.table(["A", "B"], [["x|y", 1]]) == ["| A | B |", "|---|---|", "| x/y | 1 |", ""]


def test_markdown_report_contents(records):
    md = report.to_markdown(m.summarize(records, PRICING, "demo"))
    for part in ("# Evaluation report: demo", "4 runs: 3 produced a brief (75.0% success), 1 failed. 1 brief(s) were written with at least one analyst missing.",
                 "| risk | 4 | 2 | 50.0% | 0 |", "| news_sentiment | 4 | 3 | 75.0% | 1 |", "Analyst errors by type: RuntimeError 3, TimeoutError 1. Failed runs by type: SynthesisError 1.",
                 "Whole run (all steps, per ticker): mean 85.0, p50 95.0, p95 117.0, max 120.0.", "Per run: 8,200 tokens on average",
                 "Cost per run: mean 0.0430 USD", "total 0.1290 USD", "| financial_health | 3 | MIXED 1, SOLID 2 | high 3 |", "Brief confidence: medium 3.",
                 "| analyst_unavailable | 1 | 33.3% | 1 |", "agent rating vs the code's mechanical rating: agrees 3", "Analyst conflicts explained: 7 of 7 (100.0%)",
                 "aligned_positive 1, mixed 2", "## Stability across repeated runs", "| financial_health | 1 | 0.0% | 50.0% | 1.00 | 0.0% |",
                 "0 of 3 successful runs violated an invariant. None found.", "| growth | 2 | 100.0% |", "| TCS.NS | india | 0/1 |", "failed: SynthesisError",
                 "## What this does and does not measure", "They do not measure whether the ratings are *right*"):
        assert part in md, part
    assert "No pricing configured" in report.to_markdown(m.summarize(records, None, "demo"))


def test_report_sections_adapt_to_the_data(records):
    single = report.to_markdown(m.summarize(records[:1], None, "one"))
    assert "needs at least two successful runs of the same ticker" in single and "Stability across" in single
    nousage = report.to_markdown(m.summarize([make_run_record(usage=False)], None, "x"))
    assert "no token usage was recorded" in nousage
    bad = copy.deepcopy(records[0])
    bad["brief"]["valuation_snapshot"]["price"] = 1.0
    bad["brief"]["flags"].append("A brand new kind of flag")
    md = report.to_markdown(m.summarize([bad], None, "x"))
    assert "1 of 1 successful runs violated an invariant. Any violation is a bug" in md and "| valuation_snapshot_mismatch | 1 |" in md
    assert "Unclassified flags (the classifier in metrics.py needs a rule): A brand new kind of flag" in md


def make_run_record(**kw):
    from fundamentals.evals.config import EvalConfig, TickerSpec
    return runner.record_from_run(TickerSpec("NVDA"), 1, make_run(**kw), EvalConfig(tickers=(TickerSpec("NVDA"),)), "2026-11-01T00:00:00+00:00", 5.0)


def test_write_report(tmp_path, records):
    summary = m.summarize(records, PRICING, "demo")
    md, js = report.write_report(summary, tmp_path / "nested" / "dir")
    assert md.name == "report.md" and js.name == "summary.json" and md.read_text().startswith("# Evaluation report: demo")
    assert json.loads(js.read_text()) == summary


# ----------------------------- command line ------------------------------------ #
def test_run_writes_artifacts_and_a_report(setup, capsys):
    cfg, out, state = setup
    assert cli.main(["run", str(cfg), "--out", str(out)]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("2/2 runs produced a brief (100.0%). Report: ") and str(out / "report.md") in captured.out
    assert "[1/2] NVDA run 1: ok in" in captured.err and "[2/2] KO run 1: ok in" in captured.err
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "report.md", "runs", "summary.json"]
    assert sorted(p.name for p in (out / "runs").iterdir()) == ["KO__r1.json", "NVDA__r1.json"]
    md = (out / "report.md").read_text()
    assert "# Evaluation report: demo" in md and "Cost per run:" in md and "| NVDA | tech | 1/1 |" in md


def test_run_options(setup, capsys):
    cfg, out, state = setup
    assert cli.main(["run", str(cfg), "--out", str(out), "--repeats", "2", "--limit", "1", "--max-concurrency", "2", "--timeout", "30", "-q"]) == 0
    assert capsys.readouterr().err == ""                                                  # --quiet
    assert sorted(p.name for p in (out / "runs").iterdir()) == ["NVDA__r1.json", "NVDA__r2.json"]
    assert all(c["max_concurrency"] == 2 and c["analyst_timeout"] == 30.0 for c in state["fn"].calls)
    assert "Identical rating every run" in (out / "report.md").read_text()                # two repeats: the stability table is there


def test_resume_and_retry_failed(setup, capsys):
    cfg, out, state = setup
    state["fn"] = fake_pipeline(fail=("KO",))
    assert cli.main(["run", str(cfg), "--out", str(out), "-q"]) == 0                       # failures are data, not a crash
    assert capsys.readouterr().out.startswith("1/2 runs produced a brief (50.0%)")
    healed = fake_pipeline()
    state["fn"] = healed
    cli.main(["run", str(cfg), "--out", str(out), "-q"])
    assert healed.calls == []                                                              # resume: nothing re-run
    assert cli.main(["run", str(cfg), "--out", str(out), "-q", "--retry-failed"]) == 0
    assert [c["ticker"] for c in healed.calls] == ["KO"] and capsys.readouterr().out.strip().endswith(f"Summary: {out / 'summary.json'}")
    cli.main(["run", str(cfg), "--out", str(out), "-q", "--no-resume"])
    assert len(healed.calls) == 3


def test_report_command(setup, capsys):
    cfg, out, _ = setup
    cli.main(["run", str(cfg), "--out", str(out), "-q"])
    capsys.readouterr()
    assert cli.main(["report", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("# Evaluation report: demo") and "Cost per run: mean" in printed                 # pricing comes from the saved config
    assert cli.main(["report", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["reliability"]["ok"] == 2
    (out / "config.json").unlink()
    cli.main(["report", str(out)])
    assert "No pricing configured" in capsys.readouterr().out
    (out / "config.json").write_text("{broken")
    assert cli.main(["report", str(out)]) == 0 and "# Evaluation report: out" in capsys.readouterr().out   # falls back to the directory name


def test_errors_are_reported_cleanly(setup, tmp_path, capsys):
    cfg, out, _ = setup
    assert cli.main(["run", str(tmp_path / "missing.toml"), "--out", str(out)]) == 1 and "error: cannot read" in capsys.readouterr().err
    assert cli.main(["run", str(cfg), "--out", str(out), "--limit", "0"]) == 1 and "--limit must be at least 1" in capsys.readouterr().err
    assert cli.main(["run", str(cfg), "--out", str(out), "--repeats", "0"]) == 1 and "repeats must be between 1 and 20" in capsys.readouterr().err
    assert cli.main(["report", str(tmp_path / "empty")]) == 1 and "no run records found" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2


def test_report_shows_the_new_sections(records):
    dirty = copy.deepcopy(records[0])
    dirty["brief"]["thesis"] = "Margin of 47.3% and about 15% upside."
    dirty["reports"]["news_sentiment"]["coverage"]["calls"][0].update(filtered_out=4, query='"NVIDIA" (NVDA) stock financial news')
    peers_changed = copy.deepcopy(records[1])
    peers_changed["reports"]["valuation"]["peer_selection"][2]["ticker"] = "D"
    md = report.to_markdown(m.summarize([dirty, peers_changed, records[2], records[3]], PRICING, "demo"))
    for part in ("Environment: python ", "strands_agents ", "Examples of each kind of flag:", "**analyst_unavailable**: \"AAPL: The risk analyst was unavailable",
                 "- valuation: agent rating minus the code's mechanical rating, in notches (negative = the agent is MORE favourable than the rule): +0 3 over 3 runs, mean 0.00.",
                 "## Grounding of figures in the brief", "Re-checked now with the current checker over 3 runs: 33.3% still have ungrounded figures",
                 "Most common ungrounded figures:", "| 47.3% | 1 | NVDA | Margin of 47.3% and about 15%", "Most common reformatted figures:", "| 15% | 1 | NVDA |",
                 "## Valuation calibration", "| Central fair value | 3 | 15.5% | 15.5% | 0.0% | 100.0% |", "| DCF base case | 3 | 20.0% |",
                 "| NVDA | 2 | 15.5% | 20.0% | 11.0% | n/a |", "## News coverage by ticker", "| NVDA | 2 | 5.0 | 4.0 | 5.0 | BULLISH 2 |",
                 "Peer-set overlap between repeated runs of the same ticker (Jaccard): mean 0.50"):
        assert part in md, part


def test_report_explains_why_usage_is_missing(records):
    stripped = copy.deepcopy(records[:3])
    for r in stripped:
        for rep in r["reports"].values():
            rep and rep.pop("usage", None)
        r["brief"].pop("usage", None)
    assert "no `usage` field at all" in report.to_markdown(m.summarize(stripped, PRICING, "x"))

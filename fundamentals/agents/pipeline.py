"""Run the four analysts in parallel, then write the investment brief.

    uv run investment-brief NVDA                            # markdown brief
    uv run investment-brief NVDA --peers=AMD,AVGO,QCOM      # caller-suggested peers for the valuation analyst
    uv run investment-brief NVDA --json --max-concurrency=2 --timeout=300 -v
    uv run investment-brief NVDA --refresh | --no-cache | --max-age=1     # see fundamentals/cache.py

Plain Python orchestration: the workflow is fixed (four independent analyses, then one synthesis), so a thread pool does the
job, and every analyst keeps its own prompt, hints and code-side verification.

  * An analyst that fails is reported (status "failed", with its error) and the brief is written from the rest; at least two
    analysts must succeed. The brief says what it could not cover and lowers its confidence.
  * `max_concurrency` caps how many analysts run at once (1 = sequential, useful against Bedrock or Yahoo rate limits).
  * `analyst_timeout` (seconds) stops *waiting* for a slow analyst, measured from when it actually starts running, not from
    when it queued. A thread cannot be killed, so the abandoned call finishes in the background and its result is ignored.
  * `progress` receives one message per step (started / finished / failed) from several threads at once; calls are serialised.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Optional

from strands import Agent

from .. import cache as report_cache
from ..cache import ReportCache
from ..peer_store import PeerStore
from ..statements import normalize_ticker
from ._common import MODEL_ID
from .financial_data_agent import FinancialAnalysis, analyze_financials
from .news_sentiment_agent import NewsSentimentAssessment, assess_sentiment
from .risk_agent import RiskAssessment, assess_risk
from .synthesis_agent import ANALYSTS, InvestmentBrief, SynthesisError, synthesize, to_markdown
from .valuation_agent import ValuationAssessment, assess_valuation

logger = logging.getLogger(__name__)

Runner = Callable[[str], Any]
SYNTHESIS = "synthesis"


def default_runners(peers: Optional[list[str]] = None, dcf_inputs: Optional[dict[str, float]] = None) -> dict[str, Runner]:
    return {
        "financial_health": analyze_financials,
        "news_sentiment": assess_sentiment,
        "risk": assess_risk,
        "valuation": lambda t: assess_valuation(t, peers=peers, dcf_inputs=dcf_inputs, peer_store=PeerStore()),
    }


REPORT_TYPES = {"financial_health": FinancialAnalysis, "news_sentiment": NewsSentimentAssessment,
                "risk": RiskAssessment, "valuation": ValuationAssessment}


def cached_runners(runners: dict[str, Runner], cache: ReportCache, peers: Optional[list[str]],
                   dcf_inputs: Optional[dict[str, float]], code: str) -> dict[str, Runner]:
    def wrap(name: str, fn: Runner) -> Runner:
        def run(ticker: str) -> Any:
            def key() -> str:                 # read again after the run: a first valuation saves the peer set
                extra = (peers, dcf_inputs, None if peers else PeerStore().get(ticker)) if name == "valuation" else ()
                return report_cache.digest(code, MODEL_ID, *extra)

            report = cache.get(ticker, name, key(), REPORT_TYPES[name])
            if report is None:
                report = fn(ticker)
                if report_cache.worth_keeping(report):
                    cache.put(ticker, name, key(), report)
            return report
        return run

    return {name: wrap(name, fn) for name, fn in runners.items()}


@dataclass
class PipelineRun:
    brief: InvestmentBrief
    reports: dict[str, Any]          # analyst -> report (None if it failed)
    errors: dict[str, str]           # analyst -> "ExceptionType: message"
    node_status: dict[str, str]      # analyst or "synthesis" -> "completed" | "failed"
    node_seconds: dict[str, float]   # wall-clock seconds each step actually ran


def _summary_line(name: str, report: Any) -> str:
    rating = getattr(report, "rating", None) or "done"
    return f"{name}: {rating}" + (f" (confidence {report.confidence})" if getattr(report, "confidence", None) else "")


def _safe_progress(progress: Optional[Callable[[str], None]]) -> Callable[[str], None]:
    """Wrap a progress callback: calls from several threads are serialised, and a broken callback never breaks the run."""
    lock = threading.Lock()

    def say(message: str) -> None:
        if progress:
            with lock:
                try:
                    progress(message)
                except Exception:
                    logger.exception("progress callback failed")

    return say


def _call_with_timeout(fn: Runner, ticker: str, timeout: Optional[float]) -> Any:
    """Call fn(ticker); with a timeout, run it in a daemon thread and stop waiting after `timeout` seconds."""
    if timeout is None:
        return fn(ticker)
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn(ticker)
        except Exception as exc:                        # re-raised in the caller's thread below
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise TimeoutError(f"gave up waiting after {timeout:g}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def run_analysts(
    ticker: str,
    runners: dict[str, Runner],
    *,
    max_concurrency: Optional[int] = None,
    analyst_timeout: Optional[float] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str], dict[str, float]]:
    """Run every analyst. Returns (reports, errors, status, seconds); a failure becomes an error message, never an exception."""
    ticker = normalize_ticker(ticker)
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    if analyst_timeout is not None and analyst_timeout <= 0:
        raise ValueError("analyst_timeout must be positive")
    names = [n for n in ANALYSTS if n in runners]
    if not names:
        raise ValueError("at least one analyst runner is required")

    slots = threading.BoundedSemaphore(max_concurrency or len(names))
    say = _safe_progress(progress)

    def run(name: str) -> tuple[str, Any, Optional[str], float]:
        with slots:                                     # time spent queued does not count towards the timeout
            started = time.time()
            say(f"{name}: started")
            try:
                report = _call_with_timeout(runners[name], ticker, analyst_timeout)
            except Exception as exc:                    # one analyst failing must not sink the others
                logger.warning("%s analyst failed for %s: %s", name, ticker, exc)
                error = f"{type(exc).__name__}: {exc}"
                say(f"{name}: FAILED ({error})")
                return name, None, error, time.time() - started
            took = time.time() - started
            say(f"{_summary_line(name, report)} [{took:.1f}s]")
            return name, report, None, took

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(run, names))
    reports = {n: r for n, r, _, _ in results}
    errors = {n: e for n, _, e, _ in results if e}
    status = {n: "failed" if e else "completed" for n, _, e, _ in results}
    seconds = {n: round(t, 2) for n, _, _, t in results}
    return reports, errors, status, seconds


def run_pipeline(
    ticker: str,
    *,
    peers: Optional[list[str]] = None,
    dcf_inputs: Optional[dict[str, float]] = None,
    runners: Optional[dict[str, Runner]] = None,
    synthesis_agent: Optional[Agent] = None,
    max_concurrency: Optional[int] = None,
    analyst_timeout: Optional[float] = None,
    progress: Optional[Callable[[str], None]] = None,
    today: Optional[date] = None,
    cache: Optional[ReportCache] = None,
) -> PipelineRun:
    """Run the analysts, then the synthesis step, and return the brief with per-step status and timing.

    Raises SynthesisError if fewer than two analysts completed or the synthesis step fails.
    """
    ticker = normalize_ticker(ticker)
    say = _safe_progress(progress)
    runners = runners if runners is not None else default_runners(peers, dcf_inputs)
    code = report_cache.fingerprint() if cache else ""
    if cache:
        runners = cached_runners(runners, cache, peers, dcf_inputs, code)
    reports, errors, status, seconds = run_analysts(
        ticker, runners,
        max_concurrency=max_concurrency, analyst_timeout=analyst_timeout, progress=say)

    started = time.time()
    say(f"{SYNTHESIS}: started")
    try:
        brief, brief_key = None, ""
        if cache and not errors:                 # same analyst reports -> same brief
            brief_key = report_cache.digest(code, MODEL_ID, {n: r.model_dump(mode="json", exclude={"usage"}) for n, r in reports.items()})
            brief = cache.get(ticker, "brief", brief_key, InvestmentBrief)
        if brief is None:
            brief = synthesize(ticker, reports, synthesis_agent, errors=errors, today=today)
            if brief_key:
                cache.put(ticker, "brief", brief_key, brief)
    except Exception as exc:
        say(f"{SYNTHESIS}: FAILED ({type(exc).__name__}: {exc})")
        # keep what we know, so callers (the evaluation harness) can still analyse a failed run
        exc.pipeline_details = {"node_status": {**status, SYNTHESIS: "failed"}, "node_seconds": {**seconds, SYNTHESIS: round(time.time() - started, 2)},  # type: ignore[attr-defined]
                                "errors": dict(errors)}
        raise
    seconds[SYNTHESIS] = round(time.time() - started, 2)
    status[SYNTHESIS] = "completed"
    say(f"{SYNTHESIS}: done [{seconds[SYNTHESIS]:.1f}s]")
    return PipelineRun(brief=brief, reports=reports, errors=errors, node_status=status, node_seconds=seconds)


def analyze_ticker(ticker: str, **kwargs: Any) -> InvestmentBrief:
    """Analyse a ticker end to end and return the investment brief. Accepts the same options as `run_pipeline`."""
    return run_pipeline(ticker, **kwargs).brief


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    pos = [a for a in args if not a.startswith("-")]
    if not pos:
        print("usage: investment-brief TICKER [--peers=A,B,C] [--json] [--sequential | --max-concurrency=N] [--timeout=SECONDS] [--refresh | --no-cache | --max-age=HOURS] [-v]",
              file=sys.stderr)
        return 2

    def option(prefix: str) -> Optional[str]:
        return next((a.split("=", 1)[1] for a in args if a.startswith(prefix)), None)

    try:
        peers = option("--peers=")
        concurrency = 1 if "--sequential" in args else (int(option("--max-concurrency=")) if option("--max-concurrency=") else None)
        timeout = float(option("--timeout=")) if option("--timeout=") else None
        max_age = float(option("--max-age=")) if option("--max-age=") else None
        cache = None if "--no-cache" in args else ReportCache(max_age_hours=max_age, refresh="--refresh" in args)
        brief = analyze_ticker(pos[0], cache=cache, peers=peers.split(",") if peers else None, max_concurrency=concurrency, analyst_timeout=timeout,
                               progress=(lambda m: print(m, file=sys.stderr)) if "-v" in args else None)
    except (SynthesisError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if cache and cache.reused:
        print("reused from cache: " + ", ".join(f"{k} ({v:.1f}h old)" for k, v in cache.reused.items()), file=sys.stderr)
    print(brief.model_dump_json(indent=2) if "--json" in args else to_markdown(brief))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

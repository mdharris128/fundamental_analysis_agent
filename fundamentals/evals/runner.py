"""Run the pipeline over the configured tickers and keep every run as a JSON artifact (resumable)."""
from __future__ import annotations

import json
import os
import platform
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel

from ..agents.pipeline import PipelineRun, run_pipeline
from .config import EvalConfig, TickerSpec

RECORD_VERSION = 1
PipelineFn = Callable[..., PipelineRun]


def safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", ticker)


def record_path(out_dir: Path | str, ticker: str, repeat: int) -> Path:
    return Path(out_dir) / "runs" / f"{safe_name(ticker)}__r{repeat}.json"


def _dump(obj: Any) -> Any:
    return obj.model_dump(mode="json") if isinstance(obj, BaseModel) else None


def environment() -> dict[str, Optional[str]]:
    """Versions that can change the results (recorded with every run, so a surprising report can be traced to an upgrade)."""
    def version(name: str) -> Optional[str]:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None
    return {"python": platform.python_version(), "strands_agents": version("strands-agents"), "yfinance": version("yfinance"),
            "pydantic": version("pydantic")}


def _base(spec: TickerSpec, repeat: int, config: EvalConfig, started_at: str, elapsed: float) -> dict[str, Any]:
    return {"version": RECORD_VERSION, "ticker": spec.ticker, "group": spec.group, "repeat": repeat, "started_at": started_at,
            "elapsed_seconds": round(elapsed, 2), "environment": environment(),
            "settings": {"max_concurrency": config.max_concurrency, "analyst_timeout": config.analyst_timeout}}


def record_from_run(spec: TickerSpec, repeat: int, run: PipelineRun, config: EvalConfig, started_at: str, elapsed: float) -> dict[str, Any]:
    return {**_base(spec, repeat, config, started_at, elapsed), "status": "ok", "error": None,
            "node_status": dict(run.node_status), "node_seconds": dict(run.node_seconds), "errors": dict(run.errors),
            "reports": {n: _dump(r) for n, r in run.reports.items()}, "brief": _dump(run.brief)}


def record_from_error(spec: TickerSpec, repeat: int, exc: Exception, config: EvalConfig, started_at: str, elapsed: float) -> dict[str, Any]:
    details = getattr(exc, "pipeline_details", None) or {}           # set by run_pipeline when the run fails after the analysts ran
    return {**_base(spec, repeat, config, started_at, elapsed), "status": "error", "error": f"{type(exc).__name__}: {exc}",
            "node_status": details.get("node_status", {}), "node_seconds": details.get("node_seconds", {}), "errors": details.get("errors", {}),
            "reports": {}, "brief": None}


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)                                             # a crash never leaves a half-written record


def _read(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None                                                    # unreadable or corrupt: treat as not done


def run_one(spec: TickerSpec, repeat: int, config: EvalConfig, pipeline_fn: PipelineFn, today: Optional[date] = None) -> dict[str, Any]:
    started_at, t0 = datetime.now(timezone.utc).isoformat(), time.time()
    try:
        run = pipeline_fn(spec.ticker, peers=list(spec.peers) if spec.peers else None, dcf_inputs=spec.dcf_inputs,
                          max_concurrency=config.max_concurrency, analyst_timeout=config.analyst_timeout, today=today)
    except Exception as exc:                                           # a failed run is a data point, not a crash
        return record_from_error(spec, repeat, exc, config, started_at, time.time() - t0)
    return record_from_run(spec, repeat, run, config, started_at, time.time() - t0)


def run_eval(
    config: EvalConfig,
    out_dir: Path | str,
    *,
    pipeline_fn: Optional[PipelineFn] = None,
    resume: bool = True,
    retry_failed: bool = False,
    progress: Optional[Callable[[str], None]] = None,
    today: Optional[date] = None,
) -> list[dict[str, Any]]:
    """Run every (ticker, repeat) job and return all records in job order.

    With `resume`, a job whose record already exists is not run again; `retry_failed` re-runs the ones that errored.
    Records are written as they finish, so an interrupted evaluation can be continued by running the same command again.
    """
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    _write_atomic(out / "config.json", config.to_dict())
    pipeline_fn = pipeline_fn or run_pipeline
    jobs = [(spec, r) for spec in config.tickers for r in range(1, config.repeats + 1)]
    lock, done = threading.Lock(), [0]

    def say(message: str) -> None:
        if progress:
            with lock:
                try:
                    progress(message)
                except Exception:
                    pass

    def work(job: tuple[TickerSpec, int]) -> dict[str, Any]:
        spec, repeat = job
        path = record_path(out, spec.ticker, repeat)
        existing = _read(path) if resume else None
        if existing is not None and (existing.get("status") == "ok" or not retry_failed):
            with lock:
                done[0] += 1
                n = done[0]
            say(f"[{n}/{len(jobs)}] {spec.ticker} run {repeat}: skipped (already {existing.get('status')})")
            return existing
        record = run_one(spec, repeat, config, pipeline_fn, today)
        _write_atomic(path, record)
        with lock:
            done[0] += 1
            n = done[0]
        detail = "" if record["status"] == "ok" else f" - {record['error']}"
        say(f"[{n}/{len(jobs)}] {spec.ticker} run {repeat}: {record['status']} in {record['elapsed_seconds']:.0f}s{detail}")
        return record

    with ThreadPoolExecutor(max_workers=config.ticker_workers) as pool:
        return list(pool.map(work, jobs))

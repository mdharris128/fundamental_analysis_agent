"""Command line: run an evaluation, or rebuild its report from the saved run artifacts.

    uv run eval-harness run fundamentals/evals/example_tickers.toml --out evals/results/baseline
    uv run eval-harness run CONFIG.toml --out DIR --repeats 3 --ticker-workers 2 --limit 3       # smaller, repeated smoke test
    uv run eval-harness run CONFIG.toml --out DIR --retry-failed                                   # continue / retry an interrupted run
    uv run eval-harness report DIR [--json]                                                        # rebuild the report; no model calls
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .config import EvalConfigError, config_from_dict, load_config, override
from .metrics import load_records, summarize
from .report import pct, to_markdown, write_report
from .runner import run_eval


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eval-harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the configured tickers through the pipeline and write the report")
    run.add_argument("config", help="TOML file (see fundamentals/evals/example_tickers.toml)")
    run.add_argument("--out", required=True, help="directory for run artifacts and the report")
    run.add_argument("--repeats", type=int, help="runs per ticker (2+ enables stability metrics)")
    run.add_argument("--ticker-workers", type=int, help="tickers processed at the same time")
    run.add_argument("--max-concurrency", type=int, help="analysts running at once, per ticker")
    run.add_argument("--timeout", type=float, help="seconds to wait for one analyst")
    run.add_argument("--limit", type=int, help="only the first N tickers (smoke test)")
    run.add_argument("--no-resume", action="store_true", help="run everything again even if a record exists")
    run.add_argument("--retry-failed", action="store_true", help="re-run jobs whose record is an error")
    run.add_argument("-q", "--quiet", action="store_true", help="no progress lines")
    rep = sub.add_parser("report", help="rebuild the report from the saved run artifacts (no model calls)")
    rep.add_argument("dir")
    rep.add_argument("--json", action="store_true", help="print the summary as JSON instead of Markdown")
    return p


def _pricing_and_name(out: Path):
    path = out / "config.json"
    if path.exists():
        try:
            cfg = config_from_dict(json.loads(path.read_text(encoding="utf-8")))
            return cfg.pricing, cfg.name
        except (OSError, ValueError, EvalConfigError):
            pass
    return None, out.name


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "run":
            config = override(load_config(args.config), repeats=args.repeats, ticker_workers=args.ticker_workers,
                              max_concurrency=args.max_concurrency, analyst_timeout=args.timeout)
            if args.limit is not None:
                if args.limit < 1:
                    raise EvalConfigError("--limit must be at least 1")
                config = replace(config, tickers=config.tickers[:args.limit])
            records = run_eval(config, args.out, resume=not args.no_resume, retry_failed=args.retry_failed,
                               progress=None if args.quiet else (lambda m: print(m, file=sys.stderr)))
            summary = summarize(load_records(args.out) or records, config.pricing, config.name)
            md, js = write_report(summary, args.out)
            rel = summary["reliability"]
            print(f"{rel['ok']}/{rel['runs']} runs produced a brief ({pct(rel['success_rate'])}). Report: {md}  Summary: {js}")
            return 0
        out = Path(args.dir)
        records = load_records(out)
        if not records:
            print(f"error: no run records found in {out / 'runs'}", file=sys.stderr)
            return 1
        pricing, name = _pricing_and_name(out)
        summary = summarize(records, pricing, name)
        write_report(summary, out)
        print(json.dumps(summary, indent=1) if args.json else to_markdown(summary))
        return 0
    except EvalConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

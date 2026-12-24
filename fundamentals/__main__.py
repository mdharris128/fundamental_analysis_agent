"""CLI demo.

  uv run fundamentals AAPL [annual|quarterly]            # print the three statements
  uv run fundamentals AAPL [annual|quarterly] --quality  # print the data-quality report (JSON)
  uv run fundamentals AAPL --market                      # latest price / market cap (JSON)
  uv run fundamentals AAPL --ratios [--fiscal]           # ratio report (TTM by default; --fiscal = last fiscal year)
  uv run fundamentals AAPL --news                        # financial news about the ticker from the last 30 days (JSON)
  uv run fundamentals AAPL --dcf                         # bear/base/bull DCF with sensitivity table (JSON)
  uv run fundamentals AAPL --peers=MSFT,GOOG,META        # peer-multiple valuation (JSON)
  uv run fundamentals AAPL --valuation [--peers=A,B,C]   # DCF + peers summarized as per-share ranges (JSON)
"""
from __future__ import annotations

import sys

import pandas as pd

from .market import get_market_data
from .quality import get_data_quality_report
from .dcf import ValuationError, run_dcf
from .peers import compute_peer_valuation
from .ratios import compute_ratios
from .valuation import run_valuation
from .news import get_company_news
from .statements import FinancialDataError, get_balance_sheet, get_cash_flow, get_income_statement


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    flags = {a for a in args if a.startswith("--")}
    pos = [a for a in args if not a.startswith("--")]
    peers = next((f.split("=", 1)[1].split(",") for f in flags if f.startswith("--peers=")), [])
    ticker = pos[0] if pos else "AAPL"
    period = pos[1] if len(pos) > 1 else "annual"

    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    try:
        if "--valuation" in flags:
            print(run_valuation(ticker, peers or None).model_dump_json(indent=2, exclude_none=True))
            return 0
        if "--dcf" in flags:
            print(run_dcf(ticker).model_dump_json(indent=2, exclude_none=True))
            return 0
        if peers:
            print(compute_peer_valuation(ticker, peers).model_dump_json(indent=2, exclude_none=True))
            return 0
        if "--news" in flags:
            print(get_company_news(ticker).model_dump_json(indent=2, exclude_none=True))
            return 0
        if "--market" in flags:
            print(get_market_data(ticker).model_dump_json(indent=2, exclude_none=True))
            return 0
        if "--ratios" in flags:
            basis = "fiscal_year" if "--fiscal" in flags else "ttm"
            print(compute_ratios(ticker, basis).model_dump_json(indent=2, exclude_none=True))
            return 0
        if "--quality" in flags:
            print(get_data_quality_report(ticker, period).model_dump_json(indent=2))
            return 0
        for fn in (get_income_statement, get_balance_sheet, get_cash_flow):
            out = fn(ticker, period, 4)
            print(f"\n=== {fn.__name__}({ticker.upper()}, {period}) ===")
            print(out.T)
            print(out.attrs)
    except (FinancialDataError, ValuationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

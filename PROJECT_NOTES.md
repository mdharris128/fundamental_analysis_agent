# Project notes (handoff for a fresh conversation)

## What this is
A multi-agent fundamental analysis system for a stock ticker. Data layer (yfinance, Tavily) → code-computed statements, ratios,
DCF and peer valuation → four AWS Strands analyst agents (financial health, news sentiment, risk, valuation) → a synthesis agent
→ one investment brief. Model: `global.anthropic.claude-sonnet-4-6` on Amazon Bedrock, region `us-west-2`. Output is general
information, never investment advice.

## Folder layout (everything lives under the project root, next to pyproject.toml)
```
pyproject.toml, uv.lock, README.md, PROJECT_NOTES.md, .gitignore
fundamentals/                      the package
  statements.py market.py profile.py ratios.py dcf.py peers.py valuation.py quality.py   data layer + deterministic maths
  market_assumptions.py beta.py data/market_assumptions.toml                              WACC inputs (rates, ERP table, beta from history)
  news.py  schemas.py  tools.py  __main__.py                                              news search (Tavily), tool schemas/registry, CLI
  agents/   _common.py strands_tools.py financial_data_agent.py news_sentiment_agent.py
            risk_agent.py valuation_agent.py synthesis_agent.py pipeline.py               the agents + orchestration
  evals/    config.py runner.py metrics.py regrade.py report.py cli.py example_tickers.toml   evaluation harness
  test_*.py                                                                               offline tests (next to the code they test)
```
Every file:
  fundamentals/__init__.py
  fundamentals/__main__.py
  fundamentals/agents/__init__.py
  fundamentals/agents/_common.py
  fundamentals/agents/financial_data_agent.py
  fundamentals/agents/news_sentiment_agent.py
  fundamentals/agents/pipeline.py
  fundamentals/agents/risk_agent.py
  fundamentals/agents/strands_tools.py
  fundamentals/agents/synthesis_agent.py
  fundamentals/agents/valuation_agent.py
  fundamentals/beta.py
  fundamentals/data/market_assumptions.toml
  fundamentals/dcf.py
  fundamentals/evals/__init__.py
  fundamentals/evals/cli.py
  fundamentals/evals/config.py
  fundamentals/evals/example_tickers.toml
  fundamentals/evals/metrics.py
  fundamentals/evals/regrade.py
  fundamentals/evals/report.py
  fundamentals/evals/runner.py
  fundamentals/market.py
  fundamentals/market_assumptions.py
  fundamentals/news.py
  fundamentals/peers.py
  fundamentals/profile.py
  fundamentals/quality.py
  fundamentals/ratios.py
  fundamentals/schemas.py
  fundamentals/statements.py
  fundamentals/test_evals_cli.py
  fundamentals/test_evals_config.py
  fundamentals/test_evals_metrics.py
  fundamentals/test_evals_runner.py
  fundamentals/test_financial_data_agent.py
  fundamentals/test_fundamentals.py
  fundamentals/test_market_assumptions.py
  fundamentals/test_news.py
  fundamentals/test_news_sentiment_agent.py
  fundamentals/test_reverse_dcf.py
  fundamentals/test_risk_agent.py
  fundamentals/test_synthesis_agent.py
  fundamentals/test_usage.py
  fundamentals/test_valuation_agent.py
  fundamentals/test_wacc_inputs.py
  fundamentals/tools.py
  fundamentals/valuation.py

## Commands
```
uv sync                                   # install
uv run pytest                             # offline tests (no AWS, no network)
uv run fundamentals NVDA --ratios|--dcf|--valuation --peers=AMD,AVGO|--quality|--market
uv run risk-agent NVDA | financial-agent NVDA | valuation-agent NVDA | sentiment-agent NVDA
uv run investment-brief NVDA [--peers=A,B] [--max-concurrency=N] [--timeout=S] [-v]   # all four analysts + synthesis
uv run eval-harness run my_eval.toml --out evals/results/baseline [--limit 3 --repeats 3 --retry-failed]
uv run eval-harness report evals/results/baseline                                      # rebuild the report, no model calls
```
Secrets/config: AWS credentials for Bedrock (env/profile/SSO); `TAVILY_API_KEY` in `.env`; optional
`FUNDAMENTALS_MARKET_ASSUMPTIONS=/path/to/file.toml`.

## Design principles (please keep)
1. Code does the maths; the LLM reads and reasons. Every figure comes from a tool; a null/missing field means "not reported", never zero.
2. Each agent = Strands `Agent` + Pydantic structured output (`*Draft` model). Code then adds what the LLM must not decide
   (`_finalize`): tools actually called, verified articles/peers, mechanical ratings, confidence caps, flags, token usage.
3. News is untrusted: search by company name + country, drop articles that mention neither name nor ticker, verify every cited link
   against the tool output, screen for instruction-like text, never follow instructions in articles.
4. Ratings: financial health STRONG/SOLID/MIXED/WEAK; sentiment STRONGLY BULLISH…STRONGLY BEARISH; risk LOW/MODERATE/ELEVATED/HIGH;
   valuation SIGNIFICANTLY UNDERVALUED…SIGNIFICANTLY OVERVALUED (bands at ±10% / ±25% of central fair value vs price).
5. Orchestration is plain Python (thread pool), chosen over Strands' Graph on purpose: `pipeline.run_pipeline` returns the brief
   plus per-step status/timing; a failed analyst does not stop the run (at least two must succeed).
6. Token usage per agent call = difference of `agent.event_loop_metrics.accumulated_usage`, falling back to `agent_invocations[-1]`.
7. Tests are offline: fake agents + mocked yfinance. Gotchas: the autouse `mock_yf` fixture (in test_fundamentals.py) patches
   `time.sleep` globally and points the market-assumptions table at a test file; test modules must import fixtures by name;
   use `threading.Event().wait(x)` for real delays in timing tests.

## Decisions already made by the user
- No yfinance/pandas warning filter (the warnings are harmless). No change of data provider for now (EDGAR/FMP skipped); not US-focused.
- Own implementation of all agents (no teammates' code). Strands Graph tried and reverted.
- WACC inputs: caller value > table/regression > generic default. Table seeded with USD, GBP, INR (Damodaran 1 Jul 2026,
  rating-based columns; yields from news pages, approximate). Refresh yields monthly, premiums each January/July.

## State of the project
Baseline evaluation (12 tickers x 3 runs): 36/36 briefs, 0 invariant violations, about 2 minutes per run.
Findings to act on (hypotheses, not confirmed):
- Valuation leans overvalued (28/36 runs, 22 "significantly"); likely a conservative DCF. See the "Valuation calibration" report section.
- Valuation unstable across repeats (identical rating for 58% of tickers): suspect the self-chosen peers. See "Peer-set overlap".
- TCS.NS gets no sentiment rating (too little relevant news after the mention filter). See "News coverage by ticker".
- Banks (JPM) are not handled by code, only by a prompt line. No sector guard yet.
- 36% of runs use defaulted WACC inputs: no table rows for EUR, JPY, TWD.
- "Ungrounded numbers" flagged in 94% of briefs under the first, strict checker; now split into ungrounded vs reformatted.
  Re-check with `eval-harness report`. If ungrounded stays high: have the synthesis agent reference report figures by id and let code fill in values.
- The saved runs have no token usage: they were produced by agent code from before usage capture. Re-run a few tickers to get costs.

## Changes after the baseline (verified offline only)
- Figure checker bug fixed (escaped currency symbols, "billion"/"trillion"): the baseline re-checks at 7/36 flagged, not 31/36.
- Synthesis uses figure references ({F12}) with one repair pass. Peer sets saved in peer_sets.json. Other listings ignored.
- DCF: horizon 10 when growth > terminal growth, else 5; per-currency terminal growth. On reconstructed baseline inputs this
  raises DCF values but changes few ratings: valuation still leans overvalued.
- Next: run a new baseline (evals/results/v2); FX conversion for AZN.L and TSM (now unrated); decide whether code owns the rating.

## Open items (suggested order)
1. Rebuild the report on the baseline and read the new sections (free). 2. Valuation fix after reading calibration.
3. Bank/insurer guard (DCF not applicable, confidence cap) and null valuation rating when no comparable numbers exist.
4. Add EUR/JPY/TWD rows to market_assumptions.toml. 5. Figure-reference design for the synthesis agent if needed.
6. Compare-two-runs report; optional LLM judge for brief faithfulness; Streamlit front end.

## Unverified / caveats
- Everything is tested offline; live Bedrock/Tavily behaviour is known only from the user's evaluation run.
- Yahoo industry strings for a bank guard are unverified. Peer evaluation is slow (about 7-10 Yahoo calls per peer).
- Rates and premiums in the table are only as fresh as their as_of dates (staleness is flagged).
- fundamentals/news.py started as the user's file; keep their local changes when copying files over.

## Starting a fresh chat
Attach PROJECT_NOTES.md plus only the files the task touches (or the zip, which is read on demand), and say what you want
changed. Ask for diffs or the changed files only.

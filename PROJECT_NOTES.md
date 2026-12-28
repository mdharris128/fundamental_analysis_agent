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
  cache.py  peer_store.py  conftest.py                                                    report cache, saved peer sets, test isolation
  agents/   _common.py figures.py strands_tools.py financial_data_agent.py news_sentiment_agent.py
            risk_agent.py valuation_agent.py synthesis_agent.py pipeline.py               the agents + orchestration
  evals/    config.py runner.py metrics.py regrade.py report.py cli.py example_tickers.toml   evaluation harness
  test_*.py                                                                               offline tests (next to the code they test)
```
Every file:
  fundamentals/__init__.py
  fundamentals/__main__.py
  fundamentals/agents/__init__.py
  fundamentals/agents/_common.py
  fundamentals/agents/figures.py
  fundamentals/agents/financial_data_agent.py
  fundamentals/agents/news_sentiment_agent.py
  fundamentals/agents/pipeline.py
  fundamentals/agents/risk_agent.py
  fundamentals/agents/strands_tools.py
  fundamentals/agents/synthesis_agent.py
  fundamentals/agents/valuation_agent.py
  fundamentals/beta.py
  fundamentals/cache.py
  fundamentals/conftest.py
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
  fundamentals/peer_store.py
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
  fundamentals/test_figures_and_stability.py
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
                                          # cache flags: --refresh | --no-cache | --max-age=HOURS
uv run eval-harness run my_eval.toml --out evals/results/baseline [--limit 3 --repeats 3 --retry-failed]
uv run eval-harness report evals/results/baseline                                      # rebuild the report, no model calls
```
Secrets/config: AWS credentials for Bedrock (env/profile/SSO); `TAVILY_API_KEY` in `.env`; optional
`FUNDAMENTALS_MARKET_ASSUMPTIONS=/path/to/file.toml`, `FUNDAMENTALS_PEER_SETS`, `FUNDAMENTALS_CACHE_DIR`,
`FUNDAMENTALS_PROMPT_CACHE=0` (off). Needs `yfinance>=1.9.0`.

## Design principles (please keep)
1. Code does the maths; the LLM reads and reasons. Every figure comes from a tool; a null/missing field means "not reported", never zero.
2. Each agent = Strands `Agent` + Pydantic structured output (`*Draft` model). Code then adds what the LLM must not decide
   (`_finalize`): tools actually called, verified articles/peers, mechanical ratings, confidence caps, flags, token usage.
3. News is untrusted: search by company name + country, drop articles that mention neither name nor ticker, verify every cited link
   against the tool output, screen for instruction-like text, never follow instructions in articles.
4. Ratings: financial health STRONG/SOLID/MIXED/WEAK; sentiment STRONGLY BULLISH…STRONGLY BEARISH; risk LOW/MODERATE/ELEVATED/HIGH;
   valuation SIGNIFICANTLY UNDERVALUED…SIGNIFICANTLY OVERVALUED (bands at ±10% / ±25% of central fair value vs price).
   The valuation rating is set by code from those bands; the agent's view is kept as `agent_rating` / `agent_commentary`.
   No comparable value = no rating. DCF and peer upsides 50+ points apart = low confidence and a flag.
5. Orchestration is plain Python (thread pool), chosen over Strands' Graph on purpose: `pipeline.run_pipeline` returns the brief
   plus per-step status/timing; a failed analyst does not stop the run (at least two must succeed).
6. Token usage per agent call = difference of `agent.event_loop_metrics.accumulated_usage`, falling back to `agent_invocations[-1]`.
7. Tests are offline: fake agents + mocked yfinance. Gotchas: the autouse `mock_yf` fixture (in test_fundamentals.py) patches
   `time.sleep` globally and points the market-assumptions table at a test file; test modules must import fixtures by name;
   use `threading.Event().wait(x)` for real delays in timing tests. `conftest.py` redirects the report cache and peer sets.
8. Brief figures are references ({F12}) that code fills in, with one repair pass.
9. Caching: peer sets are pinned per ticker after the first valuation (peer_sets.json, hand-editable). `investment-brief`
   reuses news 3h, valuation 6h, financial health and risk 24h, brief while its inputs are unchanged; the eval harness never
   uses it. Prompt caching covers system prompt + tools only, not messages.

## Decisions already made by the user
- No yfinance/pandas warning filter (the warnings are harmless). No change of data provider for now (EDGAR/FMP skipped); not US-focused.
- Own implementation of all agents (no teammates' code). Strands Graph tried and reverted.
- WACC inputs: caller value > table/regression > generic default. Table seeded with USD, GBP, INR (Damodaran 1 Jul 2026,
  rating-based columns; yields from news pages, approximate). Refresh yields monthly, premiums each January/July.
- Code owns the valuation rating. Results are cached with a TTL. Keep LLM token cost low.
- DCF: 10 years when starting growth > terminal growth, else 5. Terminal growth per currency in the toml is a judgement call.
  Assumptions are not tuned to match market prices.

## State of the project
Latest full evaluation (v3, 12 tickers x 3 repeats, before code-owned ratings and caching): 31/36 briefs; the 5 failures
were Bedrock throttling / daily token quota (all of TSM, two SAP.DE). 0 invariant violations, 0% ungrounded figures,
central fair value identical across repeats, about $0.55 per run (output tokens are about 57% of cost), about 2 min per run.
Ratings across repeats identical: valuation 70%, risk 90%, financial health and sentiment 100%.

Since v3, seen live on 2 tickers (AAPL, NVDA): code-set valuation rating, narrower advice-language check, prompt caching
(about 12% saved on that run), cache read/write columns in the report. 353 offline tests pass (5 Bedrock tests skipped).

Background worth knowing:
- Around 7 Dec 2026 Yahoo stopped sending revenue, EPS, share counts and EBITDA under the old names. yfinance 1.9.0 reads
  the first three; EBITDA is rebuilt as EBIT + D&A. If valuations are empty, check the raw statements first.
- yfinance 1.9.0 warns that `fast_info` is deprecated. It works; `info` is not a drop-in replacement. Upgrade deliberately.
- Valuation still leans overvalued. A conservative DCF explains only part: peer multiples are often well below price too.

## Open items (suggested order)
1. Bank/insurer/REIT guard. NOT done (prompt lines only; JPM was still rated from peers alone). Detect from Yahoo industry
   (strings unverified), refuse the DCF, keep only meaningful multiples (P/E, maybe P/B), cap confidence at low.
2. Outlier peer multiples: NVDA's SIGNIFICANTLY UNDERVALUED (and probably TCS.NS) rests on peer values far above the DCF.
3. FX conversion so TSM and AZN.L can be valued; add EUR/JPY/TWD rows to market_assumptions.toml.
4. One full evaluation run after 1-3 (not after each), mindful of the daily token quota.
5. Portfolio polish: Streamlit front end; README section on what the evaluation found and what was fixed.
Later: shorter analyst outputs to cut cost (measure which fields are largest first); compare-two-runs report; LLM judge.

## Unverified / caveats
- The `investment-brief` result cache is tested offline only.
- TCS.NS gets no sentiment rating (too little relevant news after the mention filter).
- A cached valuation does not notice a large price move inside its TTL.
- Peer evaluation is slow (about 7-10 Yahoo calls per peer). A pinned peer set keeps a poor first choice until edited.
- Stability figures reflect pinned peer sets, not the agent's own peer choice.
- Rates and premiums in the table are only as fresh as their as_of dates (staleness is flagged).
- fundamentals/news.py started as the user's file; keep their local changes when copying files over.

## Starting a fresh chat
Attach PROJECT_NOTES.md plus only the files the task touches (or the zip, which is read on demand), and say what you want
changed. Ask for diffs or the changed files only.

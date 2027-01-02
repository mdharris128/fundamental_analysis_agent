# Multi-agent fundamental analysis

Give it a stock ticker and it returns an investment brief: financial health, news sentiment, risk and valuation from four
analyst agents, combined by a fifth that has to explain where they disagree. Built with AWS Strands and Claude Sonnet 4.6
on Amazon Bedrock. The output is general information, not investment advice.

**The problem it tackles:** an LLM can write a convincing stock report full of wrong numbers. Here code does the
arithmetic, the model reads and reasons, and code then checks what the model produced.

```mermaid
flowchart LR
    T[Ticker] --> D["Data: yfinance, Tavily"]
    D --> C["Code: statements, ratios,<br/>DCF, peer multiples"]
    C --> F[Financial health]
    D --> N[News sentiment]
    C --> R[Risk]
    C --> V[Valuation]
    F & N & R & V --> S[Synthesis]
    S --> B[Investment brief]
```

## Design decisions

| Decision | Why |
|---|---|
| Code computes the figures; the brief cites them as references that code fills in | The model does not have to retype or recalculate numbers |
| Code sets the valuation rating from fixed bands (±10% and ±25% of fair value against price) | The same numbers give the same rating, and the agent's own view is shown beside it |
| A missing value means "not reported", never zero | A data gap must not look like a fact |
| News is treated as untrusted input | Cited links are checked against tool output, and instruction-like text is left out of the score |
| Banks, insurers and REITs skip the DCF and are marked low confidence | A standard cash-flow model does not suit them |
| Data tools cache yfinance and Tavily results in memory (one hour; market prices five minutes) | Several agents need the same data, so a repeat request is faster and does not call the service again |
| Peer sets are saved per ticker and can be edited by hand | Ratings are sensitive to peers, so the choice should be visible and stable |
| Plain Python thread pool instead of Strands Graph, which I tried and reverted | The workflow is fixed: four independent analyses, then one synthesis |
| One failed analyst does not stop the run (at least two must succeed) | A partial brief with lower confidence is more useful than none |

## Evaluation

In the latest run (12 US and international companies, one run each), all 12 briefs completed, with no broken code
invariants and no ungrounded figures, at about $0.46 and 128 seconds per brief.

These checks measure reliability and grounding, not whether a rating is right. The prose around a correct figure can
still be wrong, and rating stability has not been measured since code took over the valuation rating.
Peer choice matters a lot: TCS.NS moved from significantly undervalued to fairly valued when mostly mid-cap peers were
replaced with large-cap ones. Details are in [What the evaluation found](#what-the-evaluation-found-and-what-changed).

## Data layer and command line

Financial statements, a data-quality report, market data, a ratio engine and a valuation module (scenario DCF and peer
multiples), with Pydantic schemas for LLM tool calling.

```bash
uv sync                                   # create .venv and install deps (incl. dev group)
uv run pytest                             # offline tests (yfinance is mocked)
uv run fundamentals AAPL --quality        # data-quality report (JSON)
uv run fundamentals AAPL --market         # latest price / market cap (JSON)
uv run fundamentals AAPL --ratios         # ratio report, TTM basis (add --fiscal for last fiscal year)
uv run fundamentals AAPL --news           # financial news about the ticker from the last 30 days (JSON)
uv run fundamentals AAPL --dcf            # bear/base/bull DCF + sensitivity table (JSON)
uv run fundamentals AAPL --peers=MSFT,GOOG,META   # peer-multiple valuation (JSON)
uv run fundamentals AAPL --valuation --peers=MSFT,GOOG,META   # DCF + peers as per-share ranges
uv run fundamentals AAPL                  # live demo (optionally: uv run fundamentals MSFT quarterly)
```


## RiskAgent (AWS Strands + Amazon Bedrock)

Identifies financial and event risks for a ticker and rates overall risk LOW / MODERATE / ELEVATED / HIGH.
Tools: `get_balance_sheet`, `compute_ratios`, `get_company_news`. Model: `global.anthropic.claude-sonnet-4-6` in `us-west-2`.

```bash
# one-time: AWS credentials (env vars, profile or SSO) that may invoke the model, and a Tavily key for news
export AWS_PROFILE=my-profile            # or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
echo "TAVILY_API_KEY=tvly-..." >> .env

uv run risk-agent NVDA                   # markdown report
uv run risk-agent NVDA --json            # structured JSON for the synthesis agent
RUN_BEDROCK_TESTS=1 uv run pytest -k bedrock   # optional real end-to-end test
```

```python
from fundamentals.agents.risk_agent import assess_risk
a = assess_risk("NVDA")        # -> RiskAssessment (rating, confidence, summary, key_risks, data_gaps, ...)
```


## FinancialDataAgent (AWS Strands + Amazon Bedrock)

Analyses reported financials and rates financial health STRONG / SOLID / MIXED / WEAK across four pillars
(profitability, growth, balance sheet, cash flow). Tools: `get_income_statement`, `get_balance_sheet`,
`get_cash_flow`, `compute_ratios`. Same model and AWS setup as the RiskAgent.

```bash
uv run financial-agent NVDA              # markdown report
uv run financial-agent NVDA --json       # structured JSON for the synthesis agent
```

```python
from fundamentals.agents.financial_data_agent import analyze_financials
a = analyze_financials("NVDA")           # -> FinancialAnalysis (rating, summary, four pillars, strengths, concerns, data_gaps)
```


## ValuationAgent (AWS Strands + Amazon Bedrock)

Values a company with a scenario DCF and peer multiples. The agent proposes its own peers (with a rationale and a
comparability level for each), replaces peers that fail to load, and rates the stock SIGNIFICANTLY UNDERVALUED to
SIGNIFICANTLY OVERVALUED. Code computes the fair-value range and a mechanical rating from the tools' actual outputs,
logs every peer request, and flags a rating that disagrees with the numbers.

```bash
uv run valuation-agent NVDA                         # agent proposes peers
uv run valuation-agent NVDA --peers=AMD,AVGO,QCOM   # caller-suggested peers (the agent still justifies them)
uv run valuation-agent NVDA --json
```

```python
from fundamentals.agents.valuation_agent import assess_valuation
a = assess_valuation("NVDA", dcf_inputs={"risk_free_rate": 0.043, "beta": 1.2})   # optional, passed to run_dcf unchanged
a.numbers.fair_value_central, a.rating, a.rating_alignment, a.peer_runs
```


## NewsAndSentimentAgent (AWS Strands + Amazon Bedrock)

Reads recent news and company press releases (via `get_company_news`) and rates sentiment STRONGLY BULLISH to
STRONGLY BEARISH. News is treated as untrusted: code verifies every cited article against the tool output, excludes
articles with instruction-like text from the score, computes coverage and a weighted sentiment score, and flags a rating
that disagrees with it.

```bash
uv run sentiment-agent NVDA              # markdown report
uv run sentiment-agent NVDA --json
```

```python
from fundamentals.agents.news_sentiment_agent import assess_sentiment
a = assess_sentiment("NVDA")             # a.rating, a.tally.weighted_score, a.coverage, a.flags, a.articles
```


## Discount-rate (WACC) inputs

`run_dcf` resolves each CAPM input in this order: **caller value > maintained table / regression > generic default**.

| Input | Source when not supplied |
|---|---|
| Risk-free rate | `data/market_assumptions.toml`, by the currency of the financial statements (10-year government yield less the government's default spread) |
| Equity risk premium | same file, by the company's country (from its profile), else the reporting currency's home country |
| Beta | regression of 5 years of weekly returns on the local index (index chosen by exchange suffix), Blume-adjusted |

Anything still missing falls back to a generic default (4% / 5% / 1.0) and is listed in `wacc.defaults_used`;
`wacc.inputs_origin` says where every input came from. Table entries older than 60 days (rates) or 400 days (ERP) are
reported in `wacc.stale_inputs`.

**Keeping the table current** (`fundamentals/data/market_assumptions.toml`, or your own copy via
`FUNDAMENTALS_MARKET_ASSUMPTIONS=/path/to/file.toml`): refresh each 10-year yield and its `as_of` date about monthly; refresh the
default spreads and equity risk premiums each January from Damodaran's "Country Default Spreads and Risk Premiums" table.
To add a market, add `[risk_free.XXX]`, `[erp."Country"]`, a `[currency_country]` line and (for beta) a `[market_index]` line.
The file is validated on load, so a typo (for example a percent instead of a decimal) fails with a clear message.

The ValuationAgent re-rates the stock across a +/-1 point WACC range; confidence is capped only if a defaulted or stale
WACC input is present **and** the rating actually moves.


## Reverse DCF

`run_dcf` also reports `reverse_dcf`: the WACC, and separately the year-1 revenue growth, at which the base-case DCF equals the
current price, with every other base-case assumption held fixed (solved by bisection). Compare each with the model's own value:
an implied WACC above ours (or implied growth below ours) means the price is below our DCF value, and the reverse for the opposite.
A status of `below_range` / `above_range` means no value inside the search bounds (WACC up to 40%, growth -50% to +100%) reproduces
the price. It is skipped when the price and the statements are in different currencies. The ValuationAgent uses it to describe market
expectations in its reconciliation, not to set the rating.


## SynthesisAgent and the full pipeline (AWS Strands + Amazon Bedrock)

Combines the four analysts' structured reports into one investment brief: headline, bottom line, thesis, bull and bear cases,
an explanation of every disagreement between analysts, what would change the view, and caveats. The agent has no tools; it
receives the reports plus signals and conflicts computed by code. Code carries each analyst's rating, flags and data gaps through
verbatim, detects conflicts between the four ratings, caps confidence at the weakest analyst's (and for missing analysts), and flags
numbers in the brief that appear in no analyst report, conflicts the brief skipped, and advice-like language.

The workflow is fixed (four independent analyses, then one synthesis), so it is plain Python orchestration: a thread pool runs the
analysts in parallel and every analyst keeps its own prompt, hints and code-side verification. An analyst that fails is reported
and the brief is written from the rest (at least two must succeed).

```bash
uv run investment-brief NVDA                          # markdown brief
uv run investment-brief NVDA --peers=AMD,AVGO,QCOM    # suggested peers for the valuation analyst
uv run investment-brief NVDA --json --max-concurrency=2 --timeout=300 -v    # at most 2 analysts at once, stop waiting after 300 s, progress on stderr
uv run investment-brief NVDA --sequential             # same as --max-concurrency=1
```

```python
from fundamentals.agents.pipeline import analyze_ticker, run_pipeline
brief = analyze_ticker("NVDA")          # InvestmentBrief
run = run_pipeline("NVDA")              # also returns the analysts' reports, their errors, and per-step status and seconds
run.node_status, run.node_seconds, run.errors, run.reports
```

`--timeout` / `analyst_timeout` stops waiting for a slow analyst, measured from when it starts running (not from when it queued), and
frees its slot for the others. A worker thread cannot be killed, so the abandoned call finishes in the background and its result is
ignored.


## Comparable results across runs

* **Peer sets** are saved per ticker in `peer_sets.json` (or `$FUNDAMENTALS_PEER_SETS`) after the first valuation and reused
  unchanged. Review and edit the file; delete an entry to have the agent choose again. `--peers` bypasses it.
* **One listing only:** tool results for any ticker other than the target are ignored. If nothing is comparable with the share
  price (for example statements in another currency), the valuation rating is null.
* **DCF horizon and terminal growth:** 10 years when starting growth is above terminal growth, else 5. Terminal growth comes
  from `[terminal_growth.XXX]` in `market_assumptions.toml` (judgement values, capped at the risk-free rate).
* **Figures in the brief** are written by the synthesis agent as references and filled in by code, with one repair attempt.

## Ratings, caching and cost

* **Valuation rating** is set by code from the fair-value bands. The agent's own view is shown beside it. When the DCF and
  peer values are far apart, confidence is low and the brief says so.
* **Data cache** (in memory, inside one process): the tools that call yfinance and Tavily, such as `get_income_statement` and
  `get_company_news`, reuse a result for one hour (market prices for 5 minutes). Agents in the same run share it, so data
  fetched by one is not requested again by another. A per-key lock makes simultaneous requests for the same data wait for
  the first fetch. It is lost when the command exits.
* **Result cache** (`investment-brief` only; the evaluation harness does not use it): news is reused for 3 hours, valuation
  for 6, financial health and risk for 24; the brief is reused while its analyst reports are unchanged. A large price move
  inside those hours is not noticed. `--refresh` recomputes, `--no-cache` ignores the cache, `--max-age=HOURS` tightens it.
* **Prompt caching** covers each agent's system prompt and tool definitions. `FUNDAMENTALS_PROMPT_CACHE=0` turns it off.

## Evaluation harness

Runs a set of tickers through the full pipeline (optionally several times each), keeps every run as a JSON artifact, and reports
reliability, latency, token cost, rating and confidence distributions, quality flags, analyst agreement, stability across repeats,
and invariants that the pipeline's own code must never break. Metrics are pure functions of the saved artifacts, so a report can be
rebuilt (or the metrics changed) without re-running, and re-paying for, any model calls.

```bash
cp fundamentals/evals/example_tickers.toml my_eval.toml          # 12 tickers across US, India, UK, Japan, Germany, banks, ADRs, loss-makers
uv run eval-harness run my_eval.toml --out evals/results/baseline --limit 3        # smoke test on the first 3 tickers
uv run eval-harness run my_eval.toml --out evals/results/baseline --repeats 3      # full set, 3 runs each (enables stability metrics)
uv run eval-harness run my_eval.toml --out evals/results/baseline --retry-failed   # continue an interrupted run / retry errors
uv run eval-harness report evals/results/baseline                                  # rebuild report.md and summary.json from the artifacts
```

Output directory: `runs/<TICKER>__r<N>.json` (one full artifact per run: brief, every analyst report, node status and seconds,
errors), `config.json`, `report.md`, `summary.json`. A rerun skips jobs whose artifact exists. Set your model's prices under
`[eval.pricing]` in the config to get costs (nothing is assumed). Token counts include only model calls; Tavily and Yahoo are not priced.

What the report covers:

| Section | Measures |
|---|---|
| Reliability | success rate, per-analyst completion, timeouts, error types, briefs written with an analyst missing |
| Latency / tokens / cost | p50 / p95 / max per step and per run; tokens and cost per step and per run |
| Quality signals | flag rates by category (rating diverges from the code's rule, unverified articles or peers, ungrounded numbers, advice language, ...), alignment of agent ratings with the mechanical ratings, defaulted WACC inputs, conflicts explained |
| Agreement | how often the four analysts agree, which conflicts recur |
| Stability | with `repeats >= 2`: identical-rating rate, modal share and notch spread per analyst, fair-value variation, confidence stability |
| Invariants | guarantees of the code (ratings carried through, conflicts recomputed, confidence caps, fair-value ordering): a violation is a bug |
| By group / per ticker | the same, split by the groups in your config, plus the latest ratings per ticker |

It measures reliability, cost, internal consistency, grounding and stability. It does **not** measure whether the ratings are right;
that needs labelled judgements or out-of-sample outcomes (and has look-ahead pitfalls). Repeated runs also see live data move.

Each agent result now carries `usage` (tokens and model calls for that invocation, from Strands' metrics), which is where the cost
numbers come from. A failed run keeps its per-step status and errors (`exc.pipeline_details`), so failures can be analysed too.


### Reading and re-running the report

`eval-harness report DIR` rebuilds the report from the saved artifacts with **no model calls**, using the current code. That includes
re-checking every saved brief's figures against its saved analyst reports (`evals/regrade.py`), so an improved checker applies to
runs that were already paid for. Sections added after the first version:

| Section | Answers |
|---|---|
| Grounding of figures | which figures in the briefs are in no analyst report (ungrounded) or only match after rounding / a unit change (reformatted), with the surrounding words |
| Examples of each kind of flag | what each flag category actually looks like, so a rate can be judged |
| Valuation calibration | upside of the DCF, the peer multiples and the central value versus the price, and the market-implied versus model WACC: is the valuation tilted one way? |
| Peer-set overlap | how much the valuation analyst's own peer choice changes between repeated runs |
| News coverage by ticker | articles returned, dropped by the company-mention filter, and scored, plus the search query |
| Agent versus mechanical rating | the signed offset (negative = the agent is more favourable than the code's rule) |
| Token usage diagnosis | if usage is missing: whether the saved reports lack the `usage` field (old agent code) or have it as null (Strands metrics unreadable) |

Every run now records the versions it ran with (python, strands-agents, yfinance, pydantic). Runs saved before these additions show
`n/a` for what they did not record (usage, search query and filtered count, environment).


## What the evaluation found, and what changed

The harness runs 12 tickers across several markets and company types and measures reliability, cost, grounding of figures, consistency rules and stability of ratings. **It does not measure whether a rating is right.**

Three full runs are compared here. A fourth (v2) is left out because its news calls failed and no valuation got a rating.

| | First run | Second run (v3) | Latest run (v4) |
|---|---|---|---|
| Repeats per ticker | 3 | 3 | 1 |
| Briefs completed | 36 of 36 | 31 of 36 | 12 of 12 |
| Briefs with ungrounded figures, as run | 34 (94%) | 0 | 0 |
| Briefs with invariant violations | 0 | 0 | 0 |
| Tickers with the same valuation rating on every repeat | 58% of 12 | 70% of 10 | not measured |
| Runs rated overvalued (either degree) | 28 of 36 | 19 of 28 rated | 8 of 12 |
| Median DCF result vs. market price | -54% | -28% | -31% |
| Mean model cost per brief | not recorded | $0.55 | $0.46 |
| Mean time per brief | 120 s | 128 s | 128 s |

The five incomplete briefs in v3 came from model throttling and the daily token quota. The runs used different market data, code and coverage, so treat differences as indicative, not as controlled comparisons.

### Found by the first run

**Ungrounded figures were mostly a bug in the checker.** It searched JSON in which `₹`, `€` and `£` had been escaped, and did not match "billion" with "B". Re-checking the same saved briefs with today's checker leaves 7 of 36 flagged instead of 34. For the rest, the synthesis agent now writes figure references such as `{F12}`, code fills in the values, and there is one repair attempt.

**Unstable ratings had several causes.**

* Some runs valued a different listing (a US ADR instead of the London share). Results for any other ticker are now ignored.
* The agent chose different peers each time. Its first peer set is now saved and reused.
* Identical numbers could get different ratings. Code now sets the valuation rating from fixed bands, and the agent's view is kept as commentary.

**The DCF was very conservative.** It now uses a 10-year horizon for companies growing faster than the terminal rate, and terminal growth that depends on the currency. Assumptions were deliberately not tuned to match market prices.

### Found after that, and fixed before v4

| Problem | Change |
|---|---|
| Yahoo renamed revenue, EPS, share counts and EBITDA, which silently emptied every valuation | Upgraded `yfinance`; EBITDA is rebuilt from EBIT plus depreciation and amortisation |
| Reporting an analyst's price-target cut was flagged as advice | Only advice in the brief's own voice is flagged (no such flags in v4) |
| A bank (JPM) was rated with methods that don't fit it | No DCF for banks, insurers and REITs; banks and insurers are rated on P/E, with P/B shown for information; industrial cash-flow and liquidity ratios are blanked |
| Extreme peer multiples could dominate a rating | Peer values above a cap, or more than 3x from the median, are dropped and listed |
| ADRs and London listings could not be valued | Currency conversion, pence handling, and discount-rate inputs for EUR, JPY and TWD |
| The reverse DCF was empty at exactly 2% terminal growth | Fixed a floating-point rounding error |
| A correct ADR share ratio was described to agents as unreliable data | Reworded the warning |
| A brief attached one valuation's upside to another figure, and called pence pounds | Code supplies each figure's own gap; prompts keep the pence unit |

### What v4 shows

* All 12 tickers produced a brief and a valuation rating, including TSM and AZN.L.
* Confidence is usually low: 9 of 12 briefs. In six, the peer multiples imply prices more than 2x apart (5x for Toyota).
* The lean towards "overvalued" remains. The DCF was below the market price for all nine companies that had one, and the price typically implies a discount rate about 1.6 percentage points lower than the model's.
* The DCF is not the whole explanation: the median peer result was also 14% below the price.
* The code's valuation rating and the analyst's own view agreed in 9 briefs, differed by one notch in 2 and by more in 1.
* A brief costs about $0.46 in model tokens. Data API costs are not included.

### Known limitations

* **A correct figure can sit inside a wrong claim.** Reading individual briefs turned up statements that the grounding check passed: a margin said to exceed a level in every year when it had not, $51.2B described as more than $57.0B, and a company with overseas fabs described as manufacturing only in Taiwan.
* **Ratings depend heavily on the peer set.** In a spot check, changing TSM's peers moved it from significantly overvalued to fairly valued.
* **Some ratings average very different answers.** TCS.NS was rated "significantly undervalued" in v4 from a DCF 7% below the price and peers 61% above it; the analyst's own view is fairly valued. Its peer set was mostly mid-cap companies on higher multiples, and has since been replaced with large-cap Indian IT services companies; it is rated "fairly valued" after re-evaluation with this peer set.
* **Stability of the current version is unmeasured.** v4 ran each ticker once, and the v3 figures predate code-set ratings.
* **Bank analysis is shallow.** Regulatory capital ratios are not available, and rising debt can still be listed as a risk. The insurer and REIT handling was not exercised by these tickers.
* **News coverage is thin for some markets.** TCS.NS had 3 scored articles and RELIANCE.NS 5.
* Currency conversion applies today's rate to all forecast years.

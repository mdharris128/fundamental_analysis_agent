"""Render the metrics summary as Markdown (and JSON), and write both next to the run artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from ..agents.synthesis_agent import ANALYSTS


def pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def num(x: Optional[float], digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:,.{digits}f}"


def dist(d: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items()) or "-"


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    cell = lambda v: str(v).replace("|", "/").replace("\n", " ")  # noqa: E731
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows] + [""]


def to_markdown(s: dict[str, Any]) -> str:
    rel, lat, use, rat, q, agr, con, inv = (s[k] for k in ("reliability", "latency", "usage", "ratings", "quality", "agreement", "consistency", "invariants"))
    L: list[str] = [f"# Evaluation report: {s['name']}", "",
                    f"{rel['runs']} runs: {rel['ok']} produced a brief ({pct(rel['success_rate'])} success), {rel['failed']} failed. "
                    f"{rel['briefs_with_missing_analysts']} brief(s) were written with at least one analyst missing.", ""]

    envs = s.get("environment") or []
    if envs:
        text = "; ".join(", ".join(f"{k} {v}" for k, v in e.items() if v) for e in envs[:2]) + (f" (+{len(envs) - 2} more)" if len(envs) > 2 else "")
        L += [f"Environment: {text}.", ""]

    L += ["## Reliability", ""]
    L += table(["Step", "Attempted", "Completed", "Completion rate", "Timeouts"],
               [[n, v["attempted"], v["completed"], pct(v["completion_rate"]), v["timeouts"]] for n, v in rel["steps"].items()])
    if rel["analyst_error_types"] or rel["run_error_types"]:
        L += [f"Analyst errors by type: {dist(rel['analyst_error_types'])}. Failed runs by type: {dist(rel['run_error_types'])}.", ""]

    L += ["## Latency (seconds)", ""]
    pr = lat["per_run_seconds"]
    L += [f"Whole run (all steps, per ticker): mean {num(pr['mean'])}, p50 {num(pr['p50'])}, p95 {num(pr['p95'])}, max {num(pr['max'])}.", ""]
    L += table(["Step", "n", "Mean", "p50", "p95", "Max"], [[n, v["n"], num(v["mean"]), num(v["p50"]), num(v["p95"]), num(v["max"])] for n, v in lat["steps"].items()])

    L += ["## Tokens and cost", ""]
    if not use["available"]:
        L += [use["note"], ""]
    else:
        t = use["per_run_tokens"]
        L += [f"Per run: {num(t['total']['mean'], 0)} tokens on average ({num(t['input']['mean'], 0)} in, {num(t['output']['mean'], 0)} out), "
              f"p95 {num(t['total']['p95'], 0)}. {use['runs_missing_usage']} run(s) had a step without recorded usage.", "",
              f"Prompt cache per run: {num(t['cache_read']['mean'], 0)} tokens read, {num(t['cache_write']['mean'], 0)} written. "
              "Input excludes both; Total includes them.", ""]
        L += table(["Step", "Input (mean)", "Cache read", "Cache write", "Output (mean)", "Total (mean)", "Model calls (mean)", "Share of tokens"],
                   [[n, num(v["input_mean"], 0), num(v["cache_read_mean"], 0), num(v["cache_write_mean"], 0), num(v["output_mean"], 0), num(v["total_mean"], 0), num(v["model_calls_mean"]), pct(v["share_of_total_tokens"])]
                    for n, v in use["steps"].items()])
        c = use["cost"]
        L += [f"Cost per run: mean {num(c['per_run']['mean'], 4)} {c['currency']}, p95 {num(c['per_run']['p95'], 4)}; total {num(c['total'], 4)} {c['currency']}. _{c['note']}._", ""] if c else \
             ["_No pricing configured: add an `[eval.pricing]` table to get costs._", ""]

    L += ["## Ratings and confidence", ""]
    L += table(["Analyst", "Reports", "Ratings", "Confidence"], [[n, v["reports"], dist(v["rating"]), dist(v["confidence"])] for n, v in rat["analysts"].items()])
    L += [f"Brief confidence: {dist(rat['brief_confidence'])}.", ""]

    L += ["## Quality signals", "",
          f"Flags per brief: {num(q['flags_per_run'], 2)} (a flag is a problem the pipeline's code found and reported; fewer is better, but zero is not proof of correctness).", ""]
    if q["flag_categories"]:
        L += table(["Flag category", "Runs with it", "Run rate", "Flags"], [[c, v["runs"], pct(v["run_rate"]), v["flags"]] for c, v in q["flag_categories"].items()])
    if q["other_flag_examples"]:
        L += ["Unclassified flags (the classifier in metrics.py needs a rule): " + "; ".join(q["other_flag_examples"]), ""]
    if q.get("flag_examples"):
        L += ["Examples of each kind of flag:", ""] + [f"- **{c}**: " + " | ".join(f'"{e if len(e) <= 230 else e[:227] + "..."}"' for e in ex) for c, ex in q["flag_examples"].items()] + [""]
    n, v, sy = q["news"], q["valuation"], q["synthesis"]
    L += [f"- Valuation: agent rating vs the code's mechanical rating: {dist(q['valuation_rating_alignment'])}. Runs with defaulted WACC inputs: {pct(v['runs_with_defaulted_wacc_inputs'])}; "
          f"stale: {pct(v['runs_with_stale_wacc_inputs'])}. Notches the rating moves across WACC ±1 point: {dist(v['wacc_rating_spread'])}.",
          f"- News sentiment: agent rating vs mechanical rating: {dist(q['sentiment_rating_alignment'])}. Articles returned per run {num(n['articles_returned_mean'])}, "
          f"scored {num(n['articles_scored_mean'])}. Runs where cited articles were not real: {pct(n['runs_with_unverified_articles'])}; runs with suspected injection text: {pct(n['runs_with_suspicious_articles'])}.",
          f"- Synthesis: runs with figures not found in the analyst reports: {pct(sy['runs_with_ungrounded_numbers'])} ({num(sy['ungrounded_numbers_mean'], 2)} per brief). "
          f"Analyst conflicts explained: {sy['conflicts_explained']} of {sy['conflicts_detected']} ({pct(sy['conflict_explanation_rate'])}).",
          f"- Data gaps reported per analyst (mean): " + ", ".join(f"{k} {num(x, 2)}" for k, x in q["data_gaps_per_analyst"].items()), ""]

    for name, v_ in (s.get("rating_offsets") or {}).items():
        if v_["compared"]:
            L += [f"- {name}: agent rating minus the code's mechanical rating, in notches (negative = the agent is MORE favourable than the rule): "
                  f"{dist(v_['offsets'])} over {v_['compared']} runs, mean {num(v_['mean'], 2)}."]
    L += [""]

    g = s.get("grounding")
    if g:
        a, now = g["as_run"], g["rechecked_now"]
        L += ["## Grounding of figures in the brief", "",
              "A figure is *ungrounded* if it appears nowhere in the analyst reports, even allowing for rounding to the written precision or a unit "
              "change; it is *reformatted* if it matches a report figure only after such rounding (62% for 62.34%), which is not a new fact.", "",
              f"- As flagged when the runs happened: {pct(a['runs_with_ungrounded'])} of briefs had an ungrounded figure ({num(a['ungrounded_mean'], 2)} per brief).",
              f"- Re-checked now with the current checker over {now['runs']} runs: {pct(now['runs_with_ungrounded'])} still have ungrounded figures "
              f"({num(now['ungrounded_mean'], 2)} per brief); {pct(now['runs_with_reformatted'])} have reformatted figures ({num(now['reformatted_mean'], 2)} per brief)."
              + (f" {now['could_not_recheck']} run(s) could not be rebuilt." if now["could_not_recheck"] else ""), ""]
        if g["top_ungrounded"]:
            L += ["Most common ungrounded figures:", ""]
            L += table(["Figure", "Runs", "Tickers", "In context"], [[f["figure"], f["runs"], ", ".join(f["tickers"]), f["context"]] for f in g["top_ungrounded"]])
        if g["top_reformatted"]:
            L += ["Most common reformatted figures:", ""]
            L += table(["Figure", "Runs", "Tickers", "In context"], [[f["figure"], f["runs"], ", ".join(f["tickers"]), f["context"]] for f in g["top_reformatted"][:8]])

    c = s.get("valuation_calibration")
    if c and c["runs"]:
        L += ["## Valuation calibration", "",
              f"Upside of each method versus the price over {c['runs']} runs (negative = the method values the stock below its price). A one-sided "
              "distribution points to systematic tilt in the method, not to a market that is wrong about everything.", ""]
        L += table(["Method", "Runs", "Mean", "Median", "At or below -10%", "At or above +10%"],
                   [[label, c[k]["n"], pct(c[k]["mean"]), pct(c[k]["p50"]), pct(c[k]["share_below_minus_10pct"]), pct(c[k]["share_above_plus_10pct"])]
                    for label, k in (("Central fair value", "central"), ("DCF base case", "dcf"), ("Peer multiples", "peers"))])
        w = c["implied_minus_model_wacc"]
        L += [f"Market-implied minus model WACC: mean {pct(w['mean'])}, median {pct(w['p50'])} over {w['n']} runs (positive = the price implies a higher "
              f"required return than our WACC, i.e. the price is below our DCF value). DCF upside minus peer-implied upside, mean: {pct(c['dcf_minus_peers_upside_mean'])}.", ""]
        L += table(["Ticker", "Runs", "Central", "DCF", "Peers", "Implied - model WACC"],
                   [[t["ticker"], t["runs"], pct(t["central"]), pct(t["dcf"]), pct(t["peers"]), pct(t["wacc_gap"])] for t in c["by_ticker"]])

    if s.get("news_coverage"):
        L += ["## News coverage by ticker", "", "How much the search found, how much survived the company-mention filter, and how much was scored "
              "(`n/a` filtered/query = runs saved before these were recorded).", ""]
        L += table(["Ticker", "Runs", "Returned", "Filtered out", "Scored", "Ratings", "Search query"],
                   [[r["ticker"], r["runs"], num(r["returned_mean"]), num(r["filtered_out_mean"]), num(r["scored_mean"]), dist(r["rating"]),
                     (r["query"][:80] + "...") if r["query"] and len(r["query"]) > 80 else (r["query"] or "n/a")] for r in s["news_coverage"]])

    L += ["## Analyst agreement", "", f"Agreement across the four analysts: {dist(agr['labels'])}. Conflicts per brief: {num(agr['conflicts_per_brief'], 2)}"
          + (f" (most common: {', '.join(f'{k} x{v}' for k, v in list(agr['conflict_ids'].items())[:3])})" if agr["conflict_ids"] else "") + ".", ""]

    L += ["## Stability across repeated runs", ""]
    if not con["available"]:
        L += [con["note"], ""]
    else:
        L += [f"{con['tickers']} ticker(s) with two or more successful runs.", ""]
        L += table(["Analyst", "Tickers compared", "Identical rating every run", "Mean share of the modal rating", "Mean notch spread", "Spread of 2+ notches"],
                   [[n, v["tickers_compared"], pct(v["unanimous_rate"]), pct(v["mean_modal_share"]), num(v["mean_notch_spread"], 2), pct(v["share_spread_2_or_more"])]
                    for n, v in con["analysts"].items()])
        cv = con["fair_value_central_cv"]
        L += [f"Central fair value, coefficient of variation across runs: mean {pct(cv['mean'])}, max {pct(cv['max'])} (over {cv['tickers']} ticker(s)). "
              f"Brief confidence identical across runs: {pct(con['brief_confidence_unanimous_rate'])}. _{con['caveat']}_", ""]

    po = s.get("peer_overlap")
    if po and po["available"]:
        L += [f"Peer-set overlap between repeated runs of the same ticker (Jaccard): mean {num(po['mean_jaccard'], 2)}, lowest {num(po['min_jaccard'], 2)} over "
              f"{po['tickers']} ticker(s). Low overlap means the valuation analyst chose different peers each time, which moves the peer-implied value.", ""]

    L += ["## Invariants (guarantees of the pipeline's own code)", "",
          f"{inv['runs_with_violations']} of {inv['runs_checked']} successful runs violated an invariant."
          + (" Any violation is a bug to fix, not model noise." if inv["runs_with_violations"] else " None found."), ""]
    if inv["violations"]:
        L += table(["Invariant", "Violations"], [[k, v] for k, v in inv["violations"].items()])
        L += ["Examples: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in list(inv["examples"].items())[:5]), ""]

    L += ["## By group", ""]
    L += table(["Group", "Runs", "Success", "Flags per brief", "Brief confidence", "Mean seconds"],
               [[g, v["runs"], pct(v["success_rate"]), num(v["flags_per_run"], 2), dist(v["brief_confidence"]), num(v["mean_seconds"])] for g, v in s["groups"].items()])

    L += ["## Per ticker (latest successful run)", ""]
    L += table(["Ticker", "Group", "Runs ok", *[a.replace("_", " ") for a in ANALYSTS], "Confidence", "Agreement", "Flags"],
               [[t["ticker"], t["group"], f"{t['ok']}/{t['runs']}", *[(t["ratings"][a] or "-") for a in ANALYSTS],
                 t["confidence"] or (f"failed: {t['error']}" if t["error"] else "-"), (t["agreement"] or "-").replace("_", " "), t["flags"] if t["flags"] is not None else "-"]
                for t in s["tickers"]])

    L += ["## What this does and does not measure", "",
          "These metrics measure reliability, cost, internal consistency, grounding (do the numbers and citations trace to tool output?) and "
          "stability. They do not measure whether the ratings are *right*, and nothing here should be read as a track record: that needs "
          "labelled judgements or out-of-sample outcomes, and has look-ahead pitfalls."]
    return "\n".join(L)


def write_report(summary: dict[str, Any], out_dir: Path | str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md, js = out / "report.md", out / "summary.json"
    md.write_text(to_markdown(summary), encoding="utf-8")
    js.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return md, js

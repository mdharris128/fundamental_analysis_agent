"""Metrics over the evaluation's run artifacts: reliability, latency, token cost, rating and confidence distributions,
quality flags, analyst agreement, stability across repeated runs, and invariants that the pipeline's own code must never break.

Everything here is a pure function of the run records (dicts as written by runner.py), so a report can be regenerated, and the
metrics changed, without re-running (and re-paying for) any model calls.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np

from ..agents.synthesis_agent import ANALYSTS, CONF_ORDER, SCORES, build_signals, detect_conflicts
from . import regrade
from .config import Pricing

# Rating scales, most favourable first (for stability: the distance between two ratings is the number of notches between them).
ORDER: dict[str, list[str]] = {a: [r for r, _ in sorted(table.items(), key=lambda kv: -kv[1])] for a, table in SCORES.items()}

# The pipeline's flags are free text written by code; this maps them to categories. The tests build every flag with the real
# code and check it is classified, so a reworded flag cannot silently fall into "other".
FLAG_PATTERNS: list[tuple[str, re.Pattern]] = [(name, re.compile(pattern, re.I)) for name, pattern in [
    ("analyst_unavailable", r"analyst was unavailable"),
    ("tool_not_called", r"was not called, so this assessment"),
    ("news_call_failed", r"news call for tab .* failed"),
    ("rating_diverges", r"notches from the mechanical rating"),
    ("methods_disagree", r"two methods disagree widely"),
    ("unverified_articles", r"not returned by the tool"),
    ("injection_excluded", r"instruction-like text aimed at an AI"),
    ("thin_news_evidence", r"evidence is thin"),
    ("stale_news", r"nothing in the last \d+ days"),
    ("rating_without_evidence", r"rating was given without"),
    ("rating_without_numbers", r"rating was given but no fair-value range"),
    ("theme_dropped", r"theme '.*' was dropped"),
    ("wacc_confidence_cap", r"across a \+/-1 point WACC range"),
    ("dcf_currency_mismatch", r"different currency from the share price"),
    ("unverified_peers", r"never successfully evaluated"),
    ("confidence_lowered", r"confidence was lowered"),
    ("ungrounded_numbers", r"appear in the brief but nowhere"),
    ("unknown_figure_reference", r"referred to figures that do not exist"),
    ("wrong_ticker_ignored", r"results for another ticker"),
    ("peer_set_not_followed", r"saved peer set was not evaluated"),
    ("advice_language", r"advice-like language"),
    ("unexplained_conflicts", r"does not explain these analyst conflicts"),
    ("unknown_tension_id", r"tension with unknown id"),
    ("point_cites_unavailable_analyst", r"which was unavailable"),
]]


def classify_flag(text: str) -> str:
    return next((name for name, pattern in FLAG_PATTERNS if pattern.search(text)), "other")


# ----------------------------- small helpers ---------------------------------- #
def percentile(values: list[float], q: float, digits: int = 2) -> Optional[float]:
    return round(float(np.percentile(values, q)), digits) if values else None


def mean(values: list[float]) -> Optional[float]:
    return round(float(statistics.fmean(values)), 4) if values else None


def rate(n: int, d: int) -> Optional[float]:
    return round(n / d, 4) if d else None


def distribution(values: list[Any]) -> dict[str, int]:
    return dict(sorted(Counter("none" if v is None else str(v) for v in values).items()))


def stats(values: list[float], digits: int = 2) -> dict[str, Optional[float]]:
    return {"n": len(values), "mean": round(float(statistics.fmean(values)), max(digits, 4)) if values else None, "p50": percentile(values, 50, digits),
            "p95": percentile(values, 95, digits), "max": round(max(values), digits) if values else None}


def load_records(out_dir: Path | str) -> list[dict[str, Any]]:
    records = []
    for path in sorted((Path(out_dir) / "runs").glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue                                                  # a corrupt file is skipped, not fatal
    return sorted(records, key=lambda r: (r.get("ticker", ""), r.get("repeat", 0)))


def _ok(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("status") == "ok" and r.get("brief")]


def _reports(rec: dict) -> dict[str, dict]:
    return {n: r for n, r in (rec.get("reports") or {}).items() if r}


# ----------------------------- sections --------------------------------------- #
def reliability(records: list[dict]) -> dict[str, Any]:
    ok = _ok(records)
    analysts: dict[str, Any] = {}
    for name in (*ANALYSTS, "synthesis"):
        statuses = [r["node_status"][name] for r in records if name in (r.get("node_status") or {})]
        done, failed = statuses.count("completed"), statuses.count("failed")
        analysts[name] = {"attempted": len(statuses), "completed": done, "failed": failed, "completion_rate": rate(done, len(statuses)),
                          "timeouts": sum(str((r.get("errors") or {}).get(name, "")).startswith("TimeoutError") for r in records)}
    analyst_errors = Counter(str(e).split(":", 1)[0] for r in records for e in (r.get("errors") or {}).values())
    run_errors = Counter(str(r["error"]).split(":", 1)[0] for r in records if r.get("status") == "error")
    return {"runs": len(records), "ok": len(ok), "failed": len(records) - len(ok), "success_rate": rate(len(ok), len(records)),
            "briefs_with_missing_analysts": sum(any(s == "failed" for n, s in r["node_status"].items() if n in ANALYSTS) for r in ok),
            "steps": analysts, "analyst_error_types": dict(analyst_errors), "run_error_types": dict(run_errors)}


def latency(records: list[dict]) -> dict[str, Any]:
    steps = {name: stats([r["node_seconds"][name] for r in records if name in (r.get("node_seconds") or {})]) for name in (*ANALYSTS, "synthesis")}
    return {"per_run_seconds": stats([r["elapsed_seconds"] for r in records if "elapsed_seconds" in r]), "steps": steps}


def _run_usage(rec: dict) -> tuple[dict[str, dict], int]:
    """(usage by step, number of completed steps that have no usage recorded)."""
    out: dict[str, dict] = {}
    missing = 0
    for name, rep in _reports(rec).items():
        if rep.get("usage"):
            out[name] = rep["usage"]
        else:
            missing += 1
    brief = rec.get("brief") or {}
    if brief.get("usage"):
        out["synthesis"] = brief["usage"]
    elif brief:
        missing += 1
    return out, missing


def usage_and_cost(records: list[dict], pricing: Optional[Pricing]) -> dict[str, Any]:
    ok = _ok(records)
    per_step: dict[str, dict[str, list[int]]] = {n: {"in": [], "out": [], "total": [], "calls": [], "read": [], "write": []} for n in (*ANALYSTS, "synthesis")}
    totals_in: list[int] = []
    totals_out: list[int] = []
    totals_all: list[int] = []
    totals_cache: list[tuple[int, int]] = []          # (read, write), aligned with the lists above
    runs_missing = 0
    for rec in ok:
        used, missing = _run_usage(rec)
        runs_missing += 1 if missing else 0
        for name, u in used.items():
            per_step[name]["in"].append(u.get("input_tokens", 0))
            per_step[name]["out"].append(u.get("output_tokens", 0))
            per_step[name]["total"].append(u.get("total_tokens", 0))
            per_step[name]["calls"].append(u.get("model_calls", 0))
            per_step[name]["read"].append(u.get("cache_read_tokens", 0))
            per_step[name]["write"].append(u.get("cache_write_tokens", 0))
        if used:
            totals_in.append(sum(u.get("input_tokens", 0) for u in used.values()))
            totals_out.append(sum(u.get("output_tokens", 0) for u in used.values()))
            totals_all.append(sum(u.get("total_tokens", 0) for u in used.values()))
            totals_cache.append((sum(u.get("cache_read_tokens", 0) for u in used.values()), sum(u.get("cache_write_tokens", 0) for u in used.values())))
    if not totals_all:
        reports = [rep for rec in ok for rep in _reports(rec).values()] + [rec["brief"] for rec in ok]
        has_field = any("usage" in rep for rep in reports)
        strands = sorted({(r.get("environment") or {}).get("strands_agents") or "unknown" for r in records})
        if not reports:
            why = "no successful runs to read usage from"
        elif not has_field:
            why = ("the saved reports have no `usage` field at all: they were produced by agent code from before token usage was captured. "
                   "Update fundamentals/agents/ (the five agents and _common.py) and re-run")
        else:
            why = (f"the `usage` field is present but null: the agents could not read Strands' metrics (strands-agents {', '.join(strands)}). "
                   "Look for the log line 'Token usage could not be read'")
        return {"available": False, "runs_missing_usage": runs_missing, "diagnosis": "no_runs" if not reports else "field_absent" if not has_field else "field_null",
                "note": f"no token usage was recorded in these runs: {why}."}
    result: dict[str, Any] = {
        "available": True, "runs_missing_usage": runs_missing,
        "per_run_tokens": {"input": stats(totals_in), "output": stats(totals_out), "total": stats(totals_all),
                           "cache_read": stats([r for r, _ in totals_cache]), "cache_write": stats([w for _, w in totals_cache])},
        "steps": {n: {"input_mean": mean(v["in"]), "output_mean": mean(v["out"]), "total_mean": mean(v["total"]), "model_calls_mean": mean(v["calls"]),
                      "cache_read_mean": mean(v["read"]), "cache_write_mean": mean(v["write"]),
                      "share_of_total_tokens": rate(sum(v["total"]), sum(totals_all))} for n, v in per_step.items() if v["total"]},
        "cost": None,
    }
    if pricing:
        # Bedrock reports cached tokens separately from input: a write costs 1.25x the input price, a read 0.1x.
        costs = [((i + 1.25 * w + 0.1 * r) * pricing.input_per_million + o * pricing.output_per_million) / 1e6
                 for i, o, (r, w) in zip(totals_in, totals_out, totals_cache)]
        result["cost"] = {"currency": pricing.currency, "per_run": stats(costs, digits=5), "total": round(sum(costs), 4),
                          "note": "model tokens only; data APIs (Tavily, Yahoo) are not included; cache writes are priced at 1.25x input and cache reads at 0.1x"}
    return result


def ratings(records: list[dict]) -> dict[str, Any]:
    ok = _ok(records)
    out: dict[str, Any] = {"analysts": {}}
    for name in ANALYSTS:
        reps = [_reports(r).get(name) for r in ok]
        reps = [x for x in reps if x]
        out["analysts"][name] = {"reports": len(reps), "rating": distribution([x.get("rating") for x in reps]),
                                 "confidence": distribution([x.get("confidence") for x in reps])}
    out["brief_confidence"] = distribution([r["brief"].get("confidence") for r in ok])
    return out


def flags_of(rec: dict) -> list[tuple[str, str]]:
    """Every flag in a run as (source, text): the brief's own flags plus the news and valuation analysts' flags."""
    brief, reps = rec.get("brief") or {}, _reports(rec)
    out = [("brief", f) for f in brief.get("flags", [])]
    for name in ("news_sentiment", "valuation"):
        out += [(name, f) for f in (reps.get(name) or {}).get("flags", [])]
    for name, rep in reps.items():                                                   # skipped tools are recorded as data gaps
        out += [(name, g) for g in rep.get("data_gaps", []) if "was not called, so this assessment" in g]
    return out


def quality(records: list[dict]) -> dict[str, Any]:
    ok = _ok(records)
    per_category_runs: Counter = Counter()
    per_category_flags: Counter = Counter()
    flags_per_run: list[int] = []
    other_examples: list[str] = []
    examples: dict[str, list[str]] = {}
    for rec in ok:
        fl = flags_of(rec)
        flags_per_run.append(len(fl))
        cats = set()
        for _, text in fl:
            cat = classify_flag(text)
            per_category_flags[cat] += 1
            cats.add(cat)
            if cat == "other" and text not in other_examples and len(other_examples) < 5:
                other_examples.append(text)
            shown = examples.setdefault(cat, [])
            if len(shown) < 3 and not any(text == e.split(": ", 1)[1] for e in shown):
                shown.append(f"{rec['ticker']}: {text}")
        per_category_runs.update(cats)
    reps = lambda name: [x for x in (_reports(r).get(name) for r in ok) if x]  # noqa: E731
    news, val = reps("news_sentiment"), reps("valuation")
    detected = sum(len(r["brief"].get("conflicts", [])) for r in ok)
    explained = sum(len(r["brief"].get("tensions", [])) for r in ok)
    return {
        "runs_analysed": len(ok), "flags_per_run": mean(flags_per_run),
        "flag_categories": {c: {"runs": n, "run_rate": rate(n, len(ok)), "flags": per_category_flags[c]} for c, n in sorted(per_category_runs.items())},
        "other_flag_examples": other_examples, "flag_examples": dict(sorted(examples.items())),
        "valuation_rating_alignment": distribution([v.get("rating_alignment") for v in val]),
        "sentiment_rating_alignment": distribution([n.get("rating_alignment") for n in news]),
        "news": {"articles_returned_mean": mean([n["coverage"]["articles_returned"] for n in news if n.get("coverage")]),
                 "articles_scored_mean": mean([n["tally"]["counted_articles"] for n in news if n.get("tally")]),
                 "runs_with_unverified_articles": rate(sum(bool(n.get("unverified_links")) for n in news), len(news)),
                 "runs_with_suspicious_articles": rate(sum(bool(n.get("suspicious_links")) for n in news), len(news))},
        "valuation": {"runs_with_defaulted_wacc_inputs": rate(sum(bool((v.get("numbers") or {}).get("wacc_defaults_used")) for v in val), len(val)),
                      "runs_with_stale_wacc_inputs": rate(sum(bool((v.get("numbers") or {}).get("wacc_stale_inputs")) for v in val), len(val)),
                      "wacc_rating_spread": distribution([(v.get("numbers") or {}).get("wacc_rating_spread") for v in val])},
        "synthesis": {"runs_with_ungrounded_numbers": rate(sum(bool(r["brief"].get("ungrounded_numbers")) for r in ok), len(ok)),
                      "ungrounded_numbers_mean": mean([len(r["brief"].get("ungrounded_numbers", [])) for r in ok]),
                      "conflicts_detected": detected, "conflicts_explained": explained, "conflict_explanation_rate": rate(explained, detected)},
        "data_gaps_per_analyst": {n: mean([len(x.get("data_gaps", [])) for x in reps(n)]) for n in ANALYSTS},
    }


def agreement(records: list[dict]) -> dict[str, Any]:
    ok = _ok(records)
    ids = Counter(c["id"] for r in ok for c in r["brief"].get("conflicts", []))
    return {"labels": distribution([r["brief"].get("agreement") for r in ok]),
            "conflicts_per_brief": mean([len(r["brief"].get("conflicts", [])) for r in ok]), "conflict_ids": dict(ids.most_common())}


def consistency(records: list[dict]) -> dict[str, Any]:
    """Stability of ratings across repeated runs of the same ticker (needs two or more successful runs)."""
    by_ticker: dict[str, list[dict]] = {}
    for rec in _ok(records):
        by_ticker.setdefault(rec["ticker"], []).append(rec)
    groups = {t: rs for t, rs in by_ticker.items() if len(rs) >= 2}
    if not groups:
        return {"available": False, "note": "needs at least two successful runs of the same ticker (set repeats >= 2)"}
    out: dict[str, Any] = {"available": True, "tickers": len(groups), "analysts": {}}
    for name in ANALYSTS:
        modal, spread, unanimous = [], [], []
        for rs in groups.values():
            ratings_ = [(_reports(r).get(name) or {}).get("rating") for r in rs if _reports(r).get(name)]
            if len(ratings_) < 2:
                continue
            counts = Counter(ratings_)
            modal.append(max(counts.values()) / len(ratings_))
            unanimous.append(len(counts) == 1)
            idx = [ORDER[name].index(x) for x in ratings_ if x in ORDER[name]]
            if idx:
                spread.append(max(idx) - min(idx))
        out["analysts"][name] = {"tickers_compared": len(modal), "unanimous_rate": rate(sum(unanimous), len(unanimous)), "mean_modal_share": mean(modal),
                                 "mean_notch_spread": mean(spread), "share_spread_2_or_more": rate(sum(s >= 2 for s in spread), len(spread))}
    cvs, conf_same = [], []
    for rs in groups.values():
        values = [((r["brief"].get("valuation_snapshot") or {}).get("fair_value_central")) for r in rs]
        values = [v for v in values if v]
        if len(values) >= 2 and statistics.fmean(values) > 0:
            cvs.append(statistics.pstdev(values) / statistics.fmean(values))
        conf_same.append(len({r["brief"].get("confidence") for r in rs}) == 1)
    out["fair_value_central_cv"] = {"tickers": len(cvs), "mean": mean(cvs), "max": round(max(cvs), 4) if cvs else None}
    out["brief_confidence_unanimous_rate"] = rate(sum(conf_same), len(conf_same))
    out["caveat"] = "Repeated runs also see live data move (prices, news); differences are not all model randomness."
    return out


def check_invariants(rec: dict) -> list[str]:
    """Things the pipeline's own code guarantees. A violation on a real run means a bug, not a model mistake."""
    brief, reps = rec["brief"], _reports(rec)
    statuses = {s["analyst"]: s for s in brief.get("analysts", [])}
    bad: list[str] = []
    for name in ANALYSTS:
        rep, st = reps.get(name), statuses.get(name)
        if rep is None:
            if st and st.get("available"):
                bad.append(f"analyst_availability_mismatch:{name}")
        elif not st or not st.get("available") or st.get("rating") != rep.get("rating") or st.get("confidence") != rep.get("confidence"):
            bad.append(f"ratings_not_carried_through:{name}")
    signals = build_signals({n: SimpleNamespace(rating=r.get("rating"), confidence=r.get("confidence")) for n, r in reps.items()})
    conflicts, agreement_ = detect_conflicts(signals)
    if [c.id for c in conflicts] != [c["id"] for c in brief.get("conflicts", [])] or agreement_ != brief.get("agreement"):
        bad.append("conflicts_or_agreement_mismatch")
    if any(t["id"] not in {c["id"] for c in brief.get("conflicts", [])} for t in brief.get("tensions", [])):
        bad.append("tension_without_conflict")
    snap = brief.get("valuation_snapshot") or {}
    lo, mid, hi = snap.get("fair_value_low"), snap.get("fair_value_central"), snap.get("fair_value_high")
    if None not in (lo, mid, hi) and not lo - 1e-9 <= mid <= hi + 1e-9:
        bad.append("fair_value_not_ordered")
    val = reps.get("valuation")
    if val and snap and any(snap.get(k) != (val.get("numbers") or {}).get(k) for k in ("price", "fair_value_central", "mechanical_rating")):
        bad.append("valuation_snapshot_mismatch")
    confidences = [CONF_ORDER[r["confidence"]] for r in reps.values()]
    missing = len(ANALYSTS) - len(reps)
    cap = min(confidences, default=0)
    cap = 0 if missing >= 2 else min(cap, 1) if missing == 1 else cap
    if CONF_ORDER[brief["confidence"]] > cap:
        bad.append("confidence_above_cap")
    for name in ("news_sentiment", "valuation"):
        rep = reps.get(name)
        if rep and rep.get("rating") is None and rep.get("confidence") != "low":
            bad.append(f"null_rating_not_low_confidence:{name}")
    return bad


def invariants(records: list[dict]) -> dict[str, Any]:
    ok = _ok(records)
    per_run = {f"{r['ticker']} r{r['repeat']}": check_invariants(r) for r in ok}
    counts = Counter(v.split(":")[0] for vs in per_run.values() for v in vs)
    return {"runs_checked": len(ok), "runs_with_violations": sum(bool(v) for v in per_run.values()), "violations": dict(counts),
            "examples": {k: v for k, v in per_run.items() if v}}


def by_group(records: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for group in sorted({r.get("group", "ungrouped") for r in records}):
        rs = [r for r in records if r.get("group", "ungrouped") == group]
        ok = _ok(rs)
        out[group] = {"runs": len(rs), "ok": len(ok), "success_rate": rate(len(ok), len(rs)), "flags_per_run": mean([len(flags_of(r)) for r in ok]),
                      "brief_confidence": distribution([r["brief"].get("confidence") for r in ok]), "mean_seconds": mean([r["elapsed_seconds"] for r in rs])}
    return out


def per_ticker(records: list[dict]) -> list[dict[str, Any]]:
    rows = []
    for ticker in sorted({r["ticker"] for r in records}):
        rs = [r for r in records if r["ticker"] == ticker]
        ok = _ok(rs)
        last = ok[-1] if ok else None
        rows.append({"ticker": ticker, "group": rs[0].get("group", "ungrouped"), "runs": len(rs), "ok": len(ok),
                     "ratings": {n: ((_reports(last).get(n) or {}).get("rating") if last else None) for n in ANALYSTS},
                     "confidence": last["brief"].get("confidence") if last else None, "agreement": last["brief"].get("agreement") if last else None,
                     "flags": len(flags_of(last)) if last else None, "error": (rs[-1].get("error") if not last else None)})
    return rows


def grounding(records: list[dict]) -> dict[str, Any]:
    """Figures in the brief that the analyst reports do not contain: as flagged when the run happened, and re-checked now."""
    ok = _ok(records)
    stored = [len(r["brief"].get("ungrounded_numbers", [])) for r in ok]
    unground: Counter = Counter()
    reform: Counter = Counter()
    where: dict[tuple[str, str], set] = {}
    context: dict[tuple[str, str], str] = {}
    per_run: list[tuple[list[str], list[str]]] = []
    for rec in ok:
        graded = regrade.regrade_figures(rec)
        if graded is None:
            continue
        per_run.append(graded)
        for kind, bucket, counter in (("u", graded[0], unground), ("r", graded[1], reform)):
            for fig in bucket:
                counter[fig] += 1
                where.setdefault((kind, fig), set()).add(rec["ticker"])
                if (kind, fig) not in context:
                    context[(kind, fig)] = regrade.figure_context(rec, fig)

    def top(kind: str, counter: Counter) -> list[dict]:
        return [{"figure": f, "runs": n, "tickers": sorted(where[(kind, f)])[:5], "context": context.get((kind, f), "")} for f, n in counter.most_common(15)]

    return {"runs": len(ok),
            "as_run": {"runs_with_ungrounded": rate(sum(c > 0 for c in stored), len(ok)), "ungrounded_mean": mean(stored)},
            "rechecked_now": {"runs": len(per_run), "could_not_recheck": len(ok) - len(per_run),
                              "runs_with_ungrounded": rate(sum(bool(u) for u, _ in per_run), len(per_run)), "ungrounded_mean": mean([len(u) for u, _ in per_run]),
                              "runs_with_reformatted": rate(sum(bool(f) for _, f in per_run), len(per_run)), "reformatted_mean": mean([len(f) for _, f in per_run])},
            "top_ungrounded": top("u", unground), "top_reformatted": top("r", reform)}


def rating_offsets(records: list[dict]) -> dict[str, Any]:
    """Agent rating vs the code's mechanical rating, signed. Negative = the agent is MORE favourable than the rule (more bullish / more undervalued)."""
    out: dict[str, Any] = {}
    for name, locate in (("valuation", lambda rep: (rep.get("numbers") or {}).get("mechanical_rating")),
                         ("news_sentiment", lambda rep: (rep.get("tally") or {}).get("mechanical_rating"))):
        offsets = []
        for rec in _ok(records):
            rep = _reports(rec).get(name)
            view = (rep or {}).get("agent_rating", (rep or {}).get("rating"))   # the agent's view; older runs have only rating
            if not view:
                continue
            mech = locate(rep)
            if mech in ORDER[name] and view in ORDER[name]:
                offsets.append(ORDER[name].index(view) - ORDER[name].index(mech))
        out[name] = {"compared": len(offsets), "offsets": dict(sorted(Counter(f"{o:+d}" for o in offsets).items())), "mean": mean(offsets)}
    return out


def _share(values: list[float], test) -> Optional[float]:
    return rate(sum(test(v) for v in values), len(values))


def valuation_calibration(records: list[dict]) -> dict[str, Any]:
    """Is the valuation systematically tilted? Upside of each method versus the price, and the market-implied versus model WACC."""
    rows: list[dict] = []
    for rec in _ok(records):
        n = (_reports(rec).get("valuation") or {}).get("numbers") or {}
        price = n.get("price")
        if not price:
            continue
        up = lambda v: None if v is None else round(v / price - 1, 4)  # noqa: E731
        gap = n.get("market_implied_wacc") - n.get("model_wacc") if n.get("market_implied_wacc") is not None and n.get("model_wacc") is not None else None
        rows.append({"ticker": rec["ticker"], "central": n.get("implied_upside"), "dcf": up(n.get("dcf_base")) if n.get("dcf_comparable", True) else None,
                     "peers": up(n.get("peers_mid")), "wacc_gap": gap})

    def summary(key: str) -> dict[str, Any]:
        values = [r[key] for r in rows if r[key] is not None]
        return {"n": len(values), "mean": mean(values), "p50": percentile(values, 50, 4), "share_below_minus_10pct": _share(values, lambda v: v <= -0.10),
                "share_above_plus_10pct": _share(values, lambda v: v >= 0.10)}

    gaps = [r["wacc_gap"] for r in rows if r["wacc_gap"] is not None]
    both = [r["dcf"] - r["peers"] for r in rows if r["dcf"] is not None and r["peers"] is not None]
    by_ticker = []
    for t in sorted({r["ticker"] for r in rows}):
        mine = [r for r in rows if r["ticker"] == t]
        avg = lambda key: mean([r[key] for r in mine if r[key] is not None])  # noqa: E731
        by_ticker.append({"ticker": t, "runs": len(mine), "central": avg("central"), "dcf": avg("dcf"), "peers": avg("peers"), "wacc_gap": avg("wacc_gap")})
    return {"runs": len(rows), "central": summary("central"), "dcf": summary("dcf"), "peers": summary("peers"),
            "implied_minus_model_wacc": {"n": len(gaps), "mean": mean(gaps), "p50": percentile(gaps, 50, 4)},
            "dcf_minus_peers_upside_mean": mean(both), "by_ticker": by_ticker}


def peer_overlap(records: list[dict]) -> dict[str, Any]:
    """How much the valuation analyst's self-chosen peer set changes between repeated runs of the same ticker (Jaccard overlap)."""
    sets: dict[str, list[frozenset]] = {}
    for rec in _ok(records):
        val = _reports(rec).get("valuation")
        if val:
            sets.setdefault(rec["ticker"], []).append(frozenset(p["ticker"].upper() for p in val.get("peer_selection", [])))
    by_ticker: dict[str, float] = {}
    for t, runs in sets.items():
        scores = [len(a & b) / len(a | b) for i, a in enumerate(runs) for b in runs[i + 1:] if a | b]
        if scores:
            by_ticker[t] = round(sum(scores) / len(scores), 4)
    if not by_ticker:
        return {"available": False, "note": "needs at least two successful runs of the same ticker"}
    return {"available": True, "tickers": len(by_ticker), "mean_jaccard": mean(list(by_ticker.values())), "min_jaccard": min(by_ticker.values()),
            "by_ticker": dict(sorted(by_ticker.items()))}


def news_coverage(records: list[dict]) -> list[dict[str, Any]]:
    """Per ticker: how much news the search found, how much survived the company-mention filter, and how much was scored."""
    rows = []
    for t in sorted({r["ticker"] for r in _ok(records)}):
        reps = [(_reports(r).get("news_sentiment") or {}) for r in _ok(records) if r["ticker"] == t]
        reps = [x for x in reps if x]
        calls = [c for x in reps for c in (x.get("coverage") or {}).get("calls", []) if c.get("tab") == "news"]
        filtered = [c["filtered_out"] for c in calls if c.get("filtered_out") is not None]
        queries = [c["query"] for c in calls if c.get("query")]
        rows.append({"ticker": t, "runs": len(reps), "returned_mean": mean([x["coverage"]["articles_returned"] for x in reps if x.get("coverage")]),
                     "filtered_out_mean": mean(filtered), "scored_mean": mean([x["tally"]["counted_articles"] for x in reps if x.get("tally")]),
                     "rating": distribution([x.get("rating") for x in reps]), "query": queries[0] if queries else None})
    return rows


def environments(records: list[dict]) -> list[dict[str, Any]]:
    seen = []
    for r in records:
        env = r.get("environment")
        if env and env not in seen:
            seen.append(env)
    return seen


def summarize(records: list[dict], pricing: Optional[Pricing] = None, name: str = "eval") -> dict[str, Any]:
    return {"name": name, "runs": len(records), "reliability": reliability(records), "latency": latency(records),
            "usage": usage_and_cost(records, pricing), "ratings": ratings(records), "quality": quality(records), "agreement": agreement(records),
            "grounding": grounding(records), "rating_offsets": rating_offsets(records), "valuation_calibration": valuation_calibration(records),
            "peer_overlap": peer_overlap(records), "news_coverage": news_coverage(records), "environment": environments(records),
            "consistency": consistency(records), "invariants": invariants(records), "groups": by_group(records), "tickers": per_ticker(records)}

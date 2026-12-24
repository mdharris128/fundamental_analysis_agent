"""Evaluation harness for the investment-brief pipeline: run a set of tickers (optionally several times each), keep every run
as a JSON artifact, and compute reliability, latency, token cost, quality-flag, analyst-agreement and stability metrics.

Kept import-light on purpose (no submodule imports here), so `python -m fundamentals.evals.cli` runs cleanly.
"""

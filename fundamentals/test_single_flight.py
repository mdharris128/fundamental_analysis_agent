"""Concurrent requests for the same data must reach the service once."""
import threading
from concurrent.futures import ThreadPoolExecutor

from fundamentals.single_flight import single_flight


def make_fetcher():
    calls, cache = [], {}

    @single_flight
    def fetch(ticker, *, use_cache=True):
        key = ticker.upper()
        if use_cache and key in cache:
            return cache[key]
        calls.append(key)
        threading.Event().wait(0.1)      # a real delay: time.sleep may be patched by other fixtures
        if use_cache:
            cache[key] = key
        return key

    return fetch, calls


def run(fetch, tickers, **kwargs):
    with ThreadPoolExecutor(max_workers=len(tickers)) as pool:
        return list(pool.map(lambda t: fetch(t, **kwargs), tickers))


def test_same_key_fetches_once():
    fetch, calls = make_fetcher()
    assert run(fetch, ["NVDA", "nvda", "NVDA", "NVDA"]) == ["NVDA"] * 4
    assert calls == ["NVDA"]


def test_different_keys_do_not_block_each_other():
    barrier = threading.Barrier(2, timeout=5)

    @single_flight
    def fetch(ticker):
        barrier.wait()                   # only passes if both calls are inside at once
        return ticker

    assert run(fetch, ["AMD", "AVGO"]) == ["AMD", "AVGO"]


def test_use_cache_false_is_not_deduplicated():
    fetch, calls = make_fetcher()
    run(fetch, ["NVDA", "NVDA"], use_cache=False)
    assert calls == ["NVDA", "NVDA"]

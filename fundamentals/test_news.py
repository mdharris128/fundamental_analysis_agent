"""Offline tests for the Tavily-backed news data layer (no network)."""
from types import SimpleNamespace

import pytest

from fundamentals import news
from fundamentals.statements import FinancialDataError
from fundamentals.test_fundamentals import mock_yf  # noqa: F401  (autouse: also patches time.sleep so retries are instant)


class FakeTavily:
    calls = []
    payloads = []          # one entry per call; an Exception instance is raised, a dict is returned

    def __init__(self, api_key):
        pass

    def search(self, **kw):
        FakeTavily.calls.append(kw)
        payload = FakeTavily.payloads[min(len(FakeTavily.calls), len(FakeTavily.payloads)) - 1]
        if isinstance(payload, Exception):
            raise payload
        return payload


@pytest.fixture(autouse=True)
def tavily(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(news, "TavilyClient", FakeTavily)
    news._CACHE.clear()
    FakeTavily.calls, FakeTavily.payloads = [], []


def test_request_uses_time_range_not_days():
    FakeTavily.payloads = [{"results": []}]
    news.get_company_news("aapl", 5)
    kw = FakeTavily.calls[0]
    assert kw["topic"] == "finance" and kw["time_range"] == "month" and kw["max_results"] == 10   # over-fetches when filtering
    assert "days" not in kw and "AAPL" in kw["query"]


def test_missing_dates_stay_null_and_publisher_comes_from_url():
    FakeTavily.payloads = [{"results": [
        {"title": "Dated", "url": "https://www.reuters.com/markets/a", "content": "c", "published_date": "2026-10-20"},
        {"title": "Undated", "url": "https://finance.example.org/b", "content": ""},
        {"title": "Named", "url": "https://x.test/c", "source": "Bloomberg"},
        {"url": ""},
    ]}]
    a = news.get_company_news("AAPL", require_mention=False).articles
    assert (a[0].published_at, a[0].publisher) == ("2026-10-20", "reuters.com")
    assert a[1].published_at is None and a[1].publisher == "finance.example.org" and a[1].summary is None
    assert a[2].publisher == "Bloomberg"
    assert (a[3].title, a[3].publisher, a[3].link) == ("Untitled", "Unknown source", "")


def test_failed_search_raises_and_is_not_cached():
    FakeTavily.payloads = [RuntimeError("boom")] * 3 + [{"results": [{"title": "AAPL is back", "url": "https://a.test/x"}]}]
    with pytest.raises(FinancialDataError, match="failed for 'AAPL' after 3 attempts"):
        news.get_company_news("AAPL")
    assert len(FakeTavily.calls) == 3 and not news._CACHE
    assert news.get_company_news("AAPL").count == 1            # the next call tries again


def test_transient_failure_is_retried():
    FakeTavily.payloads = [RuntimeError("blip"), {"results": [{"title": "AAPL T", "url": "https://a.test/x"}]}]
    assert news.get_company_news("AAPL").count == 1 and len(FakeTavily.calls) == 2


def test_genuinely_empty_result_is_valid_and_cached():
    FakeTavily.payloads = [{"results": []}]
    assert news.get_company_news("AAPL").count == 0
    assert news.get_company_news("AAPL").count == 0 and len(FakeTavily.calls) == 1


def test_missing_key_and_argument_validation(monkeypatch):
    with pytest.raises(ValueError):
        news.get_company_news("AAPL", tab="forums")
    for bad in (0, news.MAX_COUNT + 1):
        with pytest.raises(ValueError):
            news.get_company_news("AAPL", bad)
    monkeypatch.delenv("TAVILY_API_KEY")
    with pytest.raises(FinancialDataError, match="TAVILY_API_KEY"):
        news.get_company_news("AAPL")


def test_press_release_tab_changes_the_query():
    FakeTavily.payloads = [{"results": []}]
    news.get_company_news("AAPL", tab="press releases")
    assert "press releases" in FakeTavily.calls[0]["query"]


# ----------------------------- company-name query --------------------------- #
def _profile(monkeypatch, name, country=None):
    """Replace the profile lookup; returns the list of tickers it was asked about."""
    asked = []

    def fake(ticker):
        asked.append(ticker)
        if isinstance(name, Exception):
            raise name
        return SimpleNamespace(name=name, country=country)

    monkeypatch.setattr(news, "get_company_profile", fake)
    return asked


@pytest.mark.parametrize("raw,short", [
    ("NVIDIA Corporation", "NVIDIA"), ("Alphabet Inc.", "Alphabet"), ("Meta Platforms, Inc.", "Meta Platforms"),
    ("The Coca-Cola Company", "The Coca-Cola"), ("AT&T Inc.", "AT&T"), ("SAP SE", "SAP"), ("Shell plc", "Shell"),
    ("Toyota Motor Corporation", "Toyota Motor"), ("Nu Holdings Ltd.", "Nu Holdings"), ("Vanguard Group", "Vanguard Group"),
    ("SE", "SE"), ("Apple", "Apple")])
def test_legal_suffixes_are_trimmed_from_the_name(monkeypatch, raw, short):
    _profile(monkeypatch, raw)
    assert news._lookup_terms("X").name == short


def test_query_leads_with_the_company_name(monkeypatch):
    _profile(monkeypatch, "NVIDIA Corporation")
    FakeTavily.payloads = [{"results": []}]
    news.get_company_news("NVDA", 3)
    assert FakeTavily.calls[0]["query"].startswith('"NVIDIA" (NVDA) stock financial news')
    news.get_company_news("NVDA", 3, "press releases")
    assert FakeTavily.calls[1]["query"].startswith('"NVIDIA" (NVDA) official press releases')


def test_exchange_suffixed_tickers_stay_out_of_the_query(monkeypatch):
    _profile(monkeypatch, "Toyota Motor Corporation")
    FakeTavily.payloads = [{"results": []}]
    news.get_company_news("7203.T", 3)
    q = FakeTavily.calls[0]["query"]
    assert q.startswith('"Toyota Motor" stock') and "7203" not in q
    assert news._subject(news._Terms("SAP.DE", "SAP")) == '"SAP"' and news._subject(news._Terms("BRK-B", "Berkshire")) == '"Berkshire" (BRK-B)'


@pytest.mark.parametrize("name", [None, "", RuntimeError("yahoo down")])
def test_query_falls_back_to_the_ticker_when_the_name_is_unavailable(monkeypatch, name):
    _profile(monkeypatch, name)
    FakeTavily.payloads = [{"results": []}]
    news.get_company_news("NVDA", 3)
    assert FakeTavily.calls[0]["query"].startswith("NVDA stock financial news")


def test_profile_lookup_only_happens_when_a_search_will_actually_run(monkeypatch):
    asked = _profile(monkeypatch, "NVIDIA Corporation")
    FakeTavily.payloads = [{"results": []}]
    news.get_company_news("NVDA", 3)
    news.get_company_news("NVDA", 3)                               # cache hit: no second lookup, no second search
    assert asked == ["NVDA"] and len(FakeTavily.calls) == 1
    monkeypatch.delenv("TAVILY_API_KEY")
    news._CACHE.clear()
    with pytest.raises(FinancialDataError, match="TAVILY_API_KEY"):
        news.get_company_news("NVDA", 3)
    assert asked == ["NVDA"]                                       # a missing key fails before any lookup


# ----------------------------- country in the query ------------------------- #
def test_country_is_added_for_non_us_companies_only(monkeypatch):
    FakeTavily.payloads = [{"results": []}]
    _profile(monkeypatch, "Reliance Industries Limited", "India")
    news.get_company_news("RELIANCE.NS", 5)
    assert FakeTavily.calls[0]["query"].startswith('"Reliance Industries" India stock financial news')
    assert "RELIANCE" not in FakeTavily.calls[0]["query"]
    news._CACHE.clear()
    _profile(monkeypatch, "SAP SE", "Germany")
    news.get_company_news("SAP", 5)                                           # plain ticker: symbol kept as a secondary term
    assert FakeTavily.calls[1]["query"].startswith('"SAP" Germany (SAP) stock')
    news._CACHE.clear()
    _profile(monkeypatch, "NVIDIA Corporation", "United States")
    news.get_company_news("NVDA", 5, "press releases")
    assert FakeTavily.calls[2]["query"].startswith('"NVIDIA" (NVDA) official press releases')   # US is the assumed default
    resp = news.get_company_news("NVDA", 5, "press releases")
    assert resp.query == FakeTavily.calls[2]["query"]


# ----------------------------- mention filter ------------------------------- #
def results(*pairs):
    return {"results": [{"title": t, "url": f"https://news.example/{i}", "content": c} for i, (t, c) in enumerate(pairs)]}


def test_off_topic_articles_are_dropped(monkeypatch):
    _profile(monkeypatch, "Tata Consultancy Services Limited", "India")
    FakeTavily.payloads = [results(
        ("TCS Q2 profit beats estimates", "Revenue rose."),                       # ticker
        ("Order wins lift outlook", "Tata Consultancy Services signed a $1B deal."),  # name, in the snippet
        ("Indian IT sector outlook for FY27", "Infosys and Wipro lag peers."),      # industry roundup
        ("Infosys raises guidance", "The software exporter said ..."),             # another company
        ("Mid-cap tcs of the market", "lowercase 'tcs' is not the ticker"),        # ticker match is case-sensitive
    )]
    r = news.get_company_news("TCS.NS", 5)
    assert [a.title for a in r.articles] == ["TCS Q2 profit beats estimates", "Order wins lift outlook"]
    assert (r.count, r.filtered_out, r.mention_filter) == (2, 3, "applied")


def test_ambiguous_names_need_the_full_company_name(monkeypatch):
    _profile(monkeypatch, "Reliance Industries Limited", "India")
    FakeTavily.payloads = [results(
        ("Reliance Industries posts record profit", ""),                           # right company
        ("RELIANCE STEEL raises outlook", ""),                                    # all-caps headline of a different company
        ("Reliance Steel & Aluminum earnings", "The US metals service center ..."),
        ("Reliance Jio launches new plan", "A subsidiary, but not named in full."),  # known trade-off: subsidiaries are dropped
    )]
    r = news.get_company_news("RELIANCE.NS", 5)
    assert [a.title for a in r.articles] == ["Reliance Industries posts record profit"] and r.filtered_out == 3


def test_ticker_symbol_matching_rules(monkeypatch):
    _profile(monkeypatch, None)                                                   # no name: only the ticker can be matched
    FakeTavily.payloads = [results(("AAPL up 2% on strong demand", ""), ("AAPLX fund inflows", ""), ("Apple's week", "aapl"))]
    assert [a.title for a in news.get_company_news("AAPL", 5).articles] == ["AAPL up 2% on strong demand"]
    news._CACHE.clear()
    FakeTavily.payloads = [results(("BRK.B hits a record", ""), ("BRK-B dividend question", ""), ("BRK-BX fund", ""))]
    assert [a.title for a in news.get_company_news("BRK-B", 5).articles] == ["BRK.B hits a record", "BRK-B dividend question"]
    n = news._Terms("ALLY", "Ally Financial")
    assert news._ticker_regex(n) is None                                          # the ticker is just a word from the name
    assert news._ticker_regex(news._Terms("F", "Ford Motor")) is None             # single letters are too ambiguous
    assert news._ticker_regex(news._Terms("TCS.NS", "Tata Consultancy Services")).search("TCS results")


def test_name_matching_ignores_case_punctuation_and_leading_the(monkeypatch):
    _profile(monkeypatch, "The Coca-Cola Company", "United States")
    FakeTavily.payloads = [results(("COCA COLA lifts guidance", ""), ("Coca-Cola's new flavour", ""), ("Pepsi launches", "vs Cola rivals"))]
    assert [a.title for a in news.get_company_news("KO", 5).articles] == ["COCA COLA lifts guidance", "Coca-Cola's new flavour"]


def test_filter_skipped_when_nothing_reliable_to_match(monkeypatch):
    _profile(monkeypatch, None)
    FakeTavily.payloads = [results(("Auto sales climb", ""), ("Tariff worries", ""))]
    r = news.get_company_news("F", 4)
    assert (r.mention_filter, r.count, r.filtered_out) == ("skipped", 2, 0) and FakeTavily.calls[0]["max_results"] == 4


def test_filter_can_be_turned_off_and_is_part_of_the_cache_key(monkeypatch):
    _profile(monkeypatch, "NVIDIA Corporation", "United States")
    FakeTavily.payloads = [results(("Chip stocks rally", ""), ("NVIDIA unveils chip", ""))]
    on = news.get_company_news("NVDA", 5)
    off = news.get_company_news("NVDA", 5, require_mention=False)
    assert (on.count, on.mention_filter) == (1, "applied") and (off.count, off.mention_filter) == (2, "off")
    assert len(FakeTavily.calls) == 2 and [c["max_results"] for c in FakeTavily.calls] == [10, 5]


def test_over_fetch_then_trim_to_count(monkeypatch):
    _profile(monkeypatch, "NVIDIA Corporation", "United States")
    FakeTavily.payloads = [results(*[(f"NVIDIA story {i}", "") if i % 3 else (f"Unrelated {i}", "") for i in range(6)])]
    r = news.get_company_news("NVDA", 3)
    assert FakeTavily.calls[0]["max_results"] == 6 and r.count == 3
    assert [a.title for a in r.articles] == ["NVIDIA story 1", "NVIDIA story 2", "NVIDIA story 4"] and r.filtered_out == 2
    news.get_company_news("NVDA", news.MAX_COUNT)
    assert FakeTavily.calls[1]["max_results"] == news.MAX_COUNT                  # never asks for more than the cap


def test_everything_filtered_is_an_empty_result_not_an_error(monkeypatch):
    _profile(monkeypatch, "Tata Consultancy Services Limited", "India")
    FakeTavily.payloads = [results(("Indian IT roundup", "Infosys, Wipro"), ("Sector watch", ""))]
    r = news.get_company_news("TCS.NS", 5)
    assert (r.count, r.filtered_out, r.articles) == (0, 2, [])

"""Data layer: fetch recent financial news and discussions via Tavily AI."""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from tavily import TavilyClient

from .profile import get_company_profile
from .statements import FinancialDataError, normalize_ticker
from .single_flight import single_flight

# Load environment variables from a .env file if present in the workspace root
load_dotenv()

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 3600
MAX_COUNT = 20
TABS = ("news", "press releases")
DEFAULT_COUNTRY = "United States"  # assumed for plain tickers, so it is left out of the query
_CACHE: dict[tuple, tuple[float, NewsResponse]] = {}


class NewsArticle(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = Field(..., description="Headline of the article or discussion.")
    publisher: str = Field(..., description="Publishing source (the site's domain unless the source names a publisher).")
    link: str = Field(..., description="URL link to the source article.")
    published_at: Optional[str] = Field(
        None, description="Publication date as given by the source. Null = the source did not report one (not the fetch time)."
    )
    summary: Optional[str] = Field(None, description="Short snippet or summary of the content.")


class NewsResponse(BaseModel):
    ticker: str
    count: int
    as_of: str = Field(..., description="UTC timestamp of the data fetch.")
    articles: list[NewsArticle]
    query: str = Field("", description="The search query that was sent.")
    filtered_out: int = Field(0, description="Returned articles dropped because they mention neither the company name nor the ticker.")
    mention_filter: str = Field("off", description="'applied', 'skipped' (no usable name or ticker to match against) or 'off'.")
    notes: str = "Absent/null fields mean 'not reported', never zero."


def _publisher(item: dict) -> str:
    """Tavily results have no publisher field, so fall back to the site's domain."""
    named = item.get("source")
    if named:
        return str(named)
    domain = urlparse(item.get("url") or "").netloc.lower().removeprefix("www.")
    return domain or "Unknown source"


# ----------------------------- search terms + relevance filter -------------- #
_LEGAL_SUFFIX = re.compile(r",?\s+(?:inc|corp|corporation|co|company|ltd|limited|plc|ag|sa|se|nv|n\.v)\.?$", re.I)


@dataclass(frozen=True)
class _Terms:
    ticker: str
    name: Optional[str] = None        # short name used in the query, e.g. 'NVIDIA'
    full_name: Optional[str] = None   # as listed, e.g. 'NVIDIA Corporation'
    country: Optional[str] = None


def _lookup_terms(ticker: str) -> _Terms:
    """Company name and country from the profile; just the ticker if the (best-effort) lookup fails."""
    try:
        profile = get_company_profile(ticker)
    except Exception:  # never block the news search on the profile
        return _Terms(ticker)
    full = (getattr(profile, "name", None) or "").strip() or None
    short = (_LEGAL_SUFFIX.sub("", full).strip() or full) if full else None
    return _Terms(ticker, short, full, (getattr(profile, "country", None) or "").strip() or None)


def _subject(t: _Terms) -> str:
    """What the query searches for. Tickers are ambiguous ("MA", "ON") and exchange-suffixed ones ("7203.T") mean
    nothing to a news index, so lead with the company name and add the country (the same name exists in several
    countries). The plain ticker stays as a secondary term unless it has an exchange suffix."""
    if not t.name:
        return t.ticker
    parts = [f'"{t.name}"']
    if t.country and t.country != DEFAULT_COUNTRY:
        parts.append(t.country)
    if "." not in t.ticker:
        parts.append(f"({t.ticker})")
    return " ".join(parts)


def _norm(text: str) -> str:
    cleaned = re.sub(r"[^\w&]+", " ", text.lower()).strip()
    return " " + cleaned + " "


def _name_norms(t: _Terms) -> list[str]:
    out: list[str] = []
    for n in (t.name, t.full_name):
        if n:
            norm = _norm(re.sub(r"^the\s+", "", n, flags=re.I))
            if norm.strip() and norm not in out:
                out.append(norm)
    return out


def _ticker_regex(t: _Terms) -> Optional[re.Pattern]:
    """Case-sensitive whole-word match for the ticker symbol (without exchange suffix). None when the symbol is too
    ambiguous to trust: a single letter, or just a word from the company's own name (Reliance, Ally)."""
    base = t.ticker.split(".")[0]
    if len(base) < 2 or base.lower() in _norm(t.name or "").split():
        return None
    pattern = re.escape(base).replace(r"\-", "[-.]")
    return re.compile(r"(?<![A-Za-z0-9])" + pattern + r"(?![A-Za-z0-9])")


def _mention_filter(t: _Terms) -> Optional[Callable[[str], bool]]:
    """Predicate: does this text mention the company (by name, case-insensitively) or its ticker (case-sensitively)?
    None if there is nothing reliable to match against."""
    names, tick = _name_norms(t), _ticker_regex(t)
    if not names and tick is None:
        return None

    def mentions(text: str) -> bool:
        norm = _norm(text)
        return any(n in norm for n in names) or bool(tick and tick.search(text))

    return mentions


@single_flight
def get_company_news(
    ticker: str, count: int = 10, tab: str = "news",
    *, retries: int = 3, backoff: float = 2.0, use_cache: bool = True, require_mention: bool = True
) -> NewsResponse:
    """Fetch recent news articles and discussions for a ticker using Tavily AI.

    The search is by company name and country (not just the ticker), and by default articles that mention neither the
    company name nor the ticker are dropped (`require_mention=False` keeps everything the search returns).

    Raises FinancialDataError if the search itself fails (missing API key, or every retry errored), so a failed
    search is never mistaken for "no news". A successful search with zero hits returns count == 0.
    """
    ticker = normalize_ticker(ticker)
    if tab not in TABS:
        raise ValueError(f"tab must be one of {TABS}")
    if not 1 <= count <= MAX_COUNT:
        raise ValueError(f"count must be between 1 and {MAX_COUNT}")

    # Key includes count (mapping to max_results)
    key = (ticker, count, tab, require_mention)
    if use_cache and key in _CACHE and time.time() - _CACHE[key][0] < CACHE_TTL_SECONDS:
        return _CACHE[key][1].model_copy()

    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise FinancialDataError("TAVILY_API_KEY environment variable is not set. Please set it to use news search.")

    terms = _lookup_terms(ticker)
    subject = _subject(terms)
    query = f"{subject} stock financial news earnings market analysis"
    if tab == "press releases":
        query = f"{subject} official press releases investor relations"
    mentions = _mention_filter(terms) if require_mention else None
    mode = "off" if not require_mention else "applied" if mentions else "skipped"
    # when filtering, ask for more than needed so that dropping off-topic hits still leaves `count` articles
    fetch = min(count * 2, MAX_COUNT) if mentions else count

    client = TavilyClient(api_key=api_key)
    last_err: Exception | None = None
    response_data: dict = {}
    succeeded = False

    for attempt in range(1, retries + 1):
        try:
            # topic="finance" for clean financial filtering. `days` only works with topic="news",
            # so recency is limited with time_range instead.
            response_data = client.search(
                query=query,
                topic="finance",
                max_results=fetch,
                include_answer=False,
                time_range="month",  # Focus on recent updates within the past month
            )
            if response_data and "results" in response_data:
                succeeded = True  # an empty results list is a valid answer: nothing recent was found
                break
            last_err = FinancialDataError("empty response from Tavily search")
        except Exception as exc:
            last_err = exc
            logger.warning("%s: Tavily news attempt %d/%d failed (%s)", ticker, attempt, retries, last_err)
        if attempt < retries:
            time.sleep(backoff**attempt)

    if not succeeded:
        raise FinancialDataError(f"News search failed for '{ticker}' after {retries} attempts: {last_err}")

    fetched_at = pd.Timestamp.now(tz="UTC").isoformat()

    articles = []
    filtered_out = 0
    for item in response_data.get("results") or []:
        title = item.get("title") or "Untitled"
        url = item.get("url") or ""
        content = item.get("content") or ""

        if mentions and not mentions(f"{title} {content}"):
            filtered_out += 1  # off-topic: industry roundups, other companies with a similar name, ...
            continue

        # Tavily only provides a publish date for some results; leave it null when missing
        # (stamping the fetch time here would make old articles look brand new).
        published_at = item.get("published_date")

        articles.append(
            NewsArticle(
                title=title,
                publisher=_publisher(item),
                link=url,
                published_at=str(published_at) if published_at else None,
                summary=content if content else None,
            )
        )
    articles = articles[:count]

    nr = NewsResponse(
        ticker=ticker,
        count=len(articles),
        as_of=fetched_at,
        articles=articles,
        query=query,
        filtered_out=filtered_out,
        mention_filter=mode,
    )

    if use_cache:
        _CACHE[key] = (time.time(), nr)

    return nr
"""The day's context for the analysis: news, data releases and market moves.

Everything here is best effort. A source that fails is skipped and noted, and
the analysis is written from whatever arrived. Each run's context is cached in
``data/raw/context/YYYY-MM-DD.json`` (the last run of the day wins), so past
days' inputs stay inspectable.

- news: Google News searches on macro topics, CNBC's economy feed, the Fed's
  press releases and speeches (RSS, no key)
- releases: FRED's release calendar for the comparison window (FRED key)
- markets: daily closes of a few ETFs from Alpaca's market data (Alpaca key)
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import pandas as pd

from macro_dsge.paths import RAW_DIR
from macro_dsge.secrets import api_key, scrub

CONTEXT_DIR = RAW_DIR / "context"
BROWSER_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
NEWS_HOURS = 36
NEWS_MAX = 45
_GNEWS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
NEWS_FEEDS = {
    "Google News: Fed": _GNEWS.format(q=urllib.parse.quote("(Federal Reserve OR FOMC OR Powell OR Warsh) when:2d")),
    "Google News: inflation": _GNEWS.format(q=urllib.parse.quote("(inflation OR PCE OR CPI OR prices) economy when:2d")),
    "Google News: growth and jobs": _GNEWS.format(q=urllib.parse.quote("(GDP OR jobs report OR unemployment OR jobless claims OR consumer spending) when:2d")),
    "Google News: rates and markets": _GNEWS.format(q=urllib.parse.quote("(Treasury yields OR bond market OR stock market OR credit spreads) when:2d")),
    "CNBC Economy": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "Fed press releases": "https://www.federalreserve.gov/feeds/press_all.xml",
    "Fed speeches": "https://www.federalreserve.gov/feeds/speeches.xml",
}
# Outlets listed first when there are more stories than fit; others fill the rest.
TRUSTED = re.compile(r"reuters|bloomberg|wall street journal|wsj|cnbc|associated press|\bap\b|financial times|"
                     r"marketwatch|barron|new york times|washington post|axios|federal reserve|fortune|"
                     r"yahoo finance|politico|the economist|npr|cbs|abc news|nbc|cnn|bea\.gov|bls\.gov", re.I)
# Releases that move the model; FRED's calendar also lists dozens of routine daily series.
KEY_RELEASES = re.compile(r"gross domestic product|personal income|employment situation|consumer price|"
                          r"producer price|gdpnow|fomc|beige book|retail|industrial production|"
                          r"unemployment insurance|jobless|durable goods|job openings|productivity and costs|"
                          r"employment cost|professional forecasters|surveys of consumers|new residential|"
                          r"existing home|international trade|construction spending|nowcast|"
                          r"senior loan officer|financial accounts|monthly treasury|z\.1", re.I)
MARKETS = [  # symbol, Chinese name, what it stands for
    ("SPY", "美股（标普 500 ETF）", "股市"),
    ("TLT", "长期美债 ETF", "价格涨 = 长期利率降"),
    ("HYG", "高收益债 ETF", "价格跌 = 信用利差扩大"),
    ("UUP", "美元指数 ETF", "美元强弱"),
    ("GLD", "黄金 ETF", "避险与通胀预期"),
    ("USO", "原油 ETF", "能源价格"),
]


def _get(url: str, *, headers: dict | None = None, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean(text: str | None, limit: int) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(text or "")))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def parse_rss(body: bytes, feed: str) -> list[dict]:
    """RSS items as {source, title, summary, url, published (UTC ISO)}."""
    out = []
    for item in ET.fromstring(body).iter("item"):
        title = _clean(item.findtext("title"), 200)
        if not title:
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        publisher = _clean(item.findtext("source"), 60) or feed
        summary = _clean(item.findtext("description"), 260)
        head = title.rsplit(" - ", 1)[0][:40]
        if summary.startswith(head):  # Google News repeats the title (minus " - Outlet") as the description
            summary = ""
        out.append({"source": publisher, "feed": feed, "title": title, "summary": summary,
                    "url": (item.findtext("link") or "").strip(),
                    "published": published.isoformat(timespec="seconds")})
    return out


def fetch_news(now: datetime, *, hours: int = NEWS_HOURS) -> tuple[list[dict], list[str]]:
    """Recent macro news, newest first, de-duplicated by title, each with an id n1, n2, …"""
    since = now - timedelta(hours=hours)
    items, errors, seen = [], [], set()
    for feed, url in NEWS_FEEDS.items():
        try:
            rows = parse_rss(_get(url), feed)
        except Exception as err:
            errors.append(f"{feed}: {type(err).__name__}")
            continue
        for r in rows:
            key = re.sub(r"\W+", "", r["title"].lower())[:80]
            if key in seen or datetime.fromisoformat(r["published"]) < since:
                continue
            seen.add(key)
            items.append(r)
    items.sort(key=lambda r: r["published"], reverse=True)
    trusted = [r for r in items if TRUSTED.search(r["source"]) or not r["feed"].startswith("Google News")]
    others = [r for r in items if r not in trusted]
    items = sorted((trusted + others)[:NEWS_MAX], key=lambda r: r["published"], reverse=True)
    for i, r in enumerate(items, 1):
        r["id"] = f"n{i}"
    return items, errors


def fetch_releases(start: pd.Timestamp, end: pd.Timestamp) -> tuple[list[dict], list[str]]:
    """Official releases FRED recorded between ``start`` and ``end`` (inclusive)."""
    key = api_key("fred")
    if key is None:
        return [], ["FRED release calendar: no API key"]
    q = urllib.parse.urlencode({
        "api_key": key, "file_type": "json", "realtime_start": f"{start:%Y-%m-%d}",
        "realtime_end": f"{end:%Y-%m-%d}", "include_release_dates_with_no_data": "false",
        "limit": 1000, "sort_order": "desc",
    })
    try:
        data = json.loads(_get(f"https://api.stlouisfed.org/fred/releases/dates?{q}"))
    except Exception as err:
        return [], [scrub(f"FRED release calendar: {err}", key)]
    rows = [{"date": r["date"], "release": r["release_name"]} for r in data.get("release_dates", [])
            if KEY_RELEASES.search(r["release_name"])]
    return rows, []


def fetch_markets(end: pd.Timestamp) -> tuple[list[dict], list[str]]:
    """Daily and five-day % changes of a few ETFs (Alpaca, IEX feed)."""
    kid, secret = api_key("alpaca_id"), api_key("alpaca_secret")
    if not (kid and secret):
        return [], ["Alpaca: no API key"]
    q = urllib.parse.urlencode({
        "symbols": ",".join(s for s, _, _ in MARKETS), "timeframe": "1Day", "feed": "iex",
        "start": f"{end - pd.Timedelta(days=14):%Y-%m-%d}", "end": f"{end + pd.Timedelta(days=1):%Y-%m-%d}",
        "limit": 1000,
    })
    try:
        data = json.loads(_get(f"https://data.alpaca.markets/v2/stocks/bars?{q}",
                               headers={"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": secret}))
    except Exception as err:
        return [], [scrub(f"Alpaca: {err}", kid, secret)]
    out = []
    for sym, name, meaning in MARKETS:
        bars = [b for b in data.get("bars", {}).get(sym, []) if b["t"][:10] <= f"{end:%Y-%m-%d}"]
        if len(bars) < 2:
            continue
        last, prev = bars[-1], bars[-2]
        week = bars[-6] if len(bars) >= 6 else bars[0]
        out.append({"symbol": sym, "name": name, "meaning": meaning, "date": last["t"][:10],
                    "close": round(last["c"], 2),
                    "day_pct": round(100 * (last["c"] / prev["c"] - 1), 2),
                    "week_pct": round(100 * (last["c"] / week["c"] - 1), 2),
                    "week_from": week["t"][:10]})
    return out, []


def gather(as_of: pd.Timestamp, since: pd.Timestamp | None, now: datetime | None = None) -> dict:
    """Everything the analysis needs, cached for the day."""
    now = now or datetime.now(timezone.utc)
    news, e1 = fetch_news(now)
    releases, e2 = fetch_releases(since if since is not None else as_of - pd.Timedelta(days=1), as_of)
    markets, e3 = fetch_markets(as_of)
    ctx = {"as_of": f"{as_of:%Y-%m-%d}", "gathered_at": now.isoformat(timespec="seconds"),
           "news": news, "releases": releases, "markets": markets, "errors": e1 + e2 + e3}
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    path = CONTEXT_DIR / f"{as_of:%Y-%m-%d}.json"
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(ctx, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return ctx

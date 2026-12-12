# Responsible: Beman Moqbel Maknoota. First written in his own repository,
# https://github.com/BemanZayed/kalshi-sports-edge (src/kalshi/history.py, build_history_tables.py).
"""Kalshi price history for football and tennis: raw JSON download -> CSV tables.

Two steps, both resumable and safe to re-run:

    python -m pvb kalshi download   # settled markets, milestones and hourly candles -> data/raw/kalshi/history/
    python -m pvb kalshi build      # raw JSON -> four CSVs in data/raw/kalshi/ (checked on the way)

Only Kalshi's public API is used, so no account or token is needed.

Things to know:
- Kalshi keeps older markets in a "historical" tier and recent ones in the "live" tier. Both are read.
- Kickoff times come from Kalshi milestones, not from an independent fixture list. The
  `kickoff_source` column says `milestone`, or `milestone_rescheduled` when the milestone date
  is more than a day away from the date in the event ticker.
- Hourly candles keep going after kickoff. Use `pre_kickoff` to cut them off.
- `spread` and `mid` are only filled when `has_quote` is true (a real bid and ask, 0 < bid <= ask < 1).
  A bid of 0 means nobody is bidding, not a price of 0, so those rows are left empty on purpose.
- Events with no milestone, or with a market that cannot be mapped to a role, are left out of the CSVs
  and counted in the report instead of being written with blanks.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

import requests

from . import config

log = logging.getLogger(__name__)

SPORT_OF = {series: "football" for series in config.KALSHI_FOOTBALL_SERIES}
SPORT_OF.update({series: "tennis" for series in config.KALSHI_TENNIS_SERIES})

# Download more than we build: the extra raw tennis history is a buffer in case the window grows.
DOWNLOAD_FROM = {"football": "2025-07-01T00:00:00Z", "tennis": "2025-01-01T00:00:00Z"}
BUILD_FROM = {"football": "2025-07-01T00:00:00Z", "tennis": "2026-01-01T00:00:00Z"}

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}

MARKET_COLS = [
    "event_ticker", "market_ticker", "series_ticker", "sport", "tier", "outcome_role",
    "outcome_name", "game_title", "kickoff_utc", "kickoff_source",
    "open_time_utc", "close_time_utc", "result"]
HOURLY_COLS = [
    "market_ticker", "end_period_utc", "yes_bid_close", "yes_ask_close", "price_close",
    "volume", "open_interest", "spread", "mid", "has_quote",
    "minutes_to_kickoff", "pre_kickoff"]
EXPECTED_ROLES = {"football": ["away", "draw", "home"], "tennis": ["player_1", "player_2"]}


# Small helpers ---------------------------------------------------------------

def raw_dir() -> Path:
    """Where the downloaded JSON lives. The four CSVs go one level up, in config.KALSHI_RAW itself."""
    return config.KALSHI_RAW / "history"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_ts(value: str) -> int:
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ticker_date(event_ticker: str) -> date:
    """'KXEPLGAME-25AUG15ARSCHE' -> 2025-08-15"""
    part = event_ticker.split("-")[1]
    return date(2000 + int(part[:2]), MONTHS[part[2:5]], int(part[5:7]))


def save_json(path: Path, data) -> None:
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def num(block: dict | None, name: str) -> float | None:
    if not block:
        return None
    value = block.get(f"{name}_dollars", block.get(name))
    return None if value in (None, "") else float(value)


# Step 1: download ------------------------------------------------------------

def api_get(session, path: str, params: dict | None = None):
    """GET one Kalshi endpoint. Returns None if Kalshi answers with an error status."""
    try:
        return session.get(config.KALSHI_API + path, params=params)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        log.warning("Kalshi %s returned %s", path, status)
        return None


def list_markets(session, series: str, tier: str) -> list[dict]:
    """Settled markets of one series. Every page is saved untouched under markets/."""
    path = "/historical/markets" if tier == "historical" else "/markets"
    params = {"series_ticker": series, "limit": 200}
    if tier == "live":
        params["status"] = "settled"
    out, seen = [], set()
    for page in range(1, 101):
        resp = session.get(config.KALSHI_API + path, params=params)  # an error here should stop the run
        payload = resp.json()
        save_json(raw_dir() / "markets" / f"{series}_{tier}_{page:03d}.json",
                  {"collected_at_utc": now(), "request_url": resp.url, "payload": payload})
        for market in payload.get("markets") or []:
            if market.get("event_ticker", "").startswith(series) and market.get("result") in ("yes", "no"):
                market["_tier"] = tier
                out.append(market)
        cursor = payload.get("cursor")
        if not cursor or cursor in seen:
            break
        seen.add(cursor)
        params["cursor"] = cursor
    log.info("%s | %s | %d settled markets", series, tier, len(out))
    return out


def fetch_milestone(session, event_ticker: str) -> bool:
    path = raw_dir() / "milestones" / f"{event_ticker}.json"
    if path.exists():
        return True
    resp = api_get(session, "/milestones", {"related_event_ticker": event_ticker, "limit": 3})
    if resp is None:
        return False
    save_json(path, {"collected_at_utc": now(), "request_url": resp.url, "http_status": 200, "payload": resp.json()})
    return True


def fetch_candles(session, market: dict, interval: int) -> bool:
    ticker, tier = market["ticker"], market["_tier"]
    path = raw_dir() / "candles" / f"{ticker}.json"
    if path.exists():
        return True
    if tier == "historical":
        url = f"/historical/markets/{ticker}/candlesticks"
    else:
        series = market["event_ticker"].split("-")[0]
        url = f"/series/{series}/markets/{ticker}/candlesticks"
    params = {"start_ts": to_ts(market["open_time"]), "end_ts": to_ts(market["close_time"]), "period_interval": interval}
    resp = api_get(session, url, params)
    if resp is None:
        return False
    save_json(path, {"collected_at_utc": now(), "tier": tier, "ticker": ticker, "request_url": resp.url,
                     "http_status": 200, "period_interval": interval, "payload": resp.json()})
    return True


def download(session, series: list[str] | None = None, limit_events: int | None = None,
             interval: int = 60) -> list[str]:
    """Download markets, milestones and candles. Files that already exist are skipped.

    Returns the tickers whose milestone or candles could not be fetched.
    """
    plan = [(s, SPORT_OF[s]) for s in config.KALSHI_SERIES if not series or s in series]
    events: dict[str, dict] = {}
    for name, sport in plan:
        for tier in ("historical", "live"):
            for market in list_markets(session, name, tier):
                if market["close_time"] < DOWNLOAD_FROM[sport]:
                    continue
                event = events.setdefault(market["event_ticker"], {"sport": sport, "tier": tier, "markets": []})
                event["markets"].append(market)

    chosen, per_tier = [], {}
    for ticker in sorted(events):
        tier = events[ticker]["tier"]
        if limit_events and per_tier.get(tier, 0) >= limit_events:
            continue
        per_tier[tier] = per_tier.get(tier, 0) + 1
        chosen.append(ticker)
    log.info("events selected: %d %s", len(chosen), per_tier)

    errors: list[str] = []
    for i, ticker in enumerate(chosen, 1):
        if not fetch_milestone(session, ticker):
            errors.append(ticker)
        for market in events[ticker]["markets"]:
            if not fetch_candles(session, market, interval):
                errors.append(market["ticker"])
        if i % 25 == 0 or i == len(chosen):
            log.info("%d/%d events | errors so far: %d", i, len(chosen), len(errors))

    save_json(raw_dir() / "run_summary.json", {
        "finished_at_utc": now(), "events": len(chosen), "per_tier": per_tier,
        "interval": interval, "errors": errors})
    return errors


# Step 2: build ---------------------------------------------------------------

def load_markets(build_from: dict[str, str]) -> dict[str, tuple]:
    """ticker -> (market, series, sport, tier) for every settled market inside the build window."""
    markets = {}
    for path in sorted((raw_dir() / "markets").glob("*.json")):
        series, tier, _page = path.stem.rsplit("_", 2)
        sport = SPORT_OF.get(series)
        if not sport:
            continue
        for market in read_json(path)["payload"].get("markets") or []:
            if market.get("result") not in ("yes", "no"):
                continue
            if not market.get("event_ticker", "").startswith(series):
                continue
            if market["close_time"] < build_from[sport]:
                continue
            markets[market["ticker"]] = (market, series, sport, tier)
    return markets


def find_milestone(event_ticker: str) -> dict | None:
    """The milestone of this event; if there are several, the one closest to the date in the ticker."""
    path = raw_dir() / "milestones" / f"{event_ticker}.json"
    if not path.exists():
        return None
    wanted = ticker_date(event_ticker)
    candidates = []
    for ms in read_json(path)["payload"].get("milestones") or []:
        details = ms.get("details") or {}
        tickers = (ms.get("primary_event_tickers") or []) + (ms.get("related_event_tickers") or [])
        if event_ticker not in tickers and details.get("main_game_event_ticker") != event_ticker:
            continue
        start = ms.get("start_date")
        if start:
            candidates.append((abs((parse_dt(start).date() - wanted).days), start, ms))
    if not candidates:
        return None
    candidates.sort(key=lambda c: (c[0], c[1]))
    return candidates[0][2]


def outcome_role(sport: str, market: dict, milestone: dict | None) -> str:
    """home/away/draw (football) or player_1/player_2 (tennis), or 'unmapped'."""
    details = (milestone or {}).get("details") or {}
    strike = market.get("custom_strike") or {}
    if sport == "football":
        wanted = strike.get("soccer_team")
        pairs = [("home", details.get("home_team_id")), ("away", details.get("away_team_id")),
                 ("draw", details.get("tie_id"))]
    else:
        wanted = strike.get("tennis_competitor")
        pairs = [("player_1", details.get("first_competitor_id")), ("player_2", details.get("second_competitor_id"))]
    for role, ident in pairs:
        if wanted and wanted == ident:
            return role
    return "unmapped"


def kickoff(event_ticker: str, milestone: dict | None) -> tuple[str, str]:
    """(kickoff time, source). The source is 'missing' when there is no usable milestone."""
    start = (milestone or {}).get("start_date")
    if not start:
        return "", "missing"
    gap = abs((parse_dt(start).date() - ticker_date(event_ticker)).days)
    return start, ("milestone_rescheduled" if gap > 1 else "milestone")


def new_stats() -> dict:
    return {"markets_written": 0, "no_candle_file": 0, "no_candles": 0, "rows": 0, "duplicate_rows": 0,
            "bid_above_ask": 0, "rows_without_quote": 0, "events_excluded": 0, "events_bad_roles": 0,
            "unmapped_roles": 0}


def hourly_rows(ticker: str, candles: list[dict], kick_dt: datetime, stats: dict):
    """One CSV row per hourly candle. A repeated timestamp is dropped and counted."""
    seen = set()
    for candle in sorted(candles, key=lambda c: c["end_period_ts"]):
        ts = candle["end_period_ts"]
        if ts in seen:
            stats["duplicate_rows"] += 1
            continue
        seen.add(ts)
        bid, ask = num(candle.get("yes_bid"), "close"), num(candle.get("yes_ask"), "close")
        price = num(candle.get("price"), "close")
        has_quote = bid is not None and ask is not None and 0 < bid <= ask < 1
        if bid is not None and ask is not None and bid > ask:
            stats["bid_above_ask"] += 1
        if not has_quote:
            stats["rows_without_quote"] += 1
        end_dt = datetime.fromtimestamp(ts, timezone.utc)
        stats["rows"] += 1
        yield [ticker, iso(ts), "" if bid is None else bid, "" if ask is None else ask,
               "" if price is None else price,
               candle.get("volume_fp", candle.get("volume")), candle.get("open_interest_fp", candle.get("open_interest")),
               round(ask - bid, 4) if has_quote else "", round((ask + bid) / 2, 4) if has_quote else "", has_quote,
               round((kick_dt - end_dt).total_seconds() / 60), end_dt <= kick_dt]


def write_sport(sport: str, markets: dict, out_dir: Path) -> dict:
    stats = new_stats()
    events: dict[str, list[str]] = {}
    for ticker, (market, _series, market_sport, _tier) in markets.items():
        if market_sport == sport:
            events.setdefault(market["event_ticker"], []).append(ticker)

    valid = []
    for event, tickers in events.items():
        milestone = find_milestone(event)
        kick_utc, kick_source = kickoff(event, milestone)
        roles = [outcome_role(sport, markets[t][0], milestone) for t in tickers]
        if kick_source == "missing" or "unmapped" in roles:
            stats["events_excluded"] += 1
            continue
        valid.append((event, sorted(tickers), milestone, kick_utc, kick_source))

    roles_by_event: dict[str, list[str]] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"kalshi_markets_{sport}.csv", "w", newline="", encoding="utf-8") as fm, \
         open(out_dir / f"kalshi_hourly_{sport}.csv", "w", newline="", encoding="utf-8") as fh:
        wm, wh = csv.writer(fm), csv.writer(fh)
        wm.writerow(MARKET_COLS)
        wh.writerow(HOURLY_COLS)
        for event, tickers, milestone, kick_utc, kick_source in sorted(valid, key=lambda v: v[0]):
            kick_dt = parse_dt(kick_utc)
            for ticker in tickers:
                market, series, _sport, tier = markets[ticker]
                candle_path = raw_dir() / "candles" / f"{ticker}.json"
                if not candle_path.exists():
                    stats["no_candle_file"] += 1
                    continue
                role = outcome_role(sport, market, milestone)
                roles_by_event.setdefault(event, []).append(role)
                wm.writerow([event, ticker, series, sport, tier, role, market.get("yes_sub_title", ""),
                             milestone.get("title", ""), kick_utc, kick_source,
                             market["open_time"], market["close_time"], market["result"]])
                stats["markets_written"] += 1
                candles = read_json(candle_path)["payload"].get("candlesticks") or []
                if not candles:
                    stats["no_candles"] += 1
                wh.writerows(hourly_rows(ticker, candles, kick_dt, stats))

    wrong = [e for e, roles in roles_by_event.items() if sorted(roles) != EXPECTED_ROLES[sport]]
    stats["events_bad_roles"] = len(wrong)
    stats["unmapped_roles"] = sum(r.count("unmapped") for r in roles_by_event.values())
    return stats


def build(build_from: dict[str, str] | None = None, out_dir: Path | None = None) -> dict:
    """Raw JSON -> four CSVs. Returns {'stats': {sport: {...}}, 'problems': int, 'out_dir': Path}.

    A problem is a duplicate hourly row, a bid above the ask, a market without a candle file,
    or an event that does not have exactly its expected outcome roles.
    """
    window = {**BUILD_FROM, **(build_from or {})}
    out_dir = out_dir or config.KALSHI_RAW
    markets = load_markets(window)
    log.info("settled markets in the build window: %d", len(markets))
    stats = {sport: write_sport(sport, markets, out_dir) for sport in ("football", "tennis")}
    problems = sum(s["duplicate_rows"] + s["bid_above_ask"] + s["no_candle_file"] + s["events_bad_roles"]
                   + s["unmapped_roles"] for s in stats.values())
    return {"stats": stats, "problems": problems, "out_dir": out_dir}

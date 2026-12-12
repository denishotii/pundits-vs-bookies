# Responsible: Beman Moqbel Maknoota
"""Tests for pvb.kalshi: the helpers, the table builder on small fake downloads, and download resuming."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
import requests

from pvb import config, kalshi

KICKOFF = datetime(2026, 8, 15, 14, 0, tzinfo=timezone.utc)
FOOTBALL_EVENT = "KXEPLGAME-26AUG15ARSCHE"
TENNIS_EVENT = "KXATPMATCH-26AUG15SINALC"


def ts(offset_hours: float) -> int:
    return int((KICKOFF + timedelta(hours=offset_hours)).timestamp())


def candle(offset_hours, bid=None, ask=None, price=None):
    c = {"end_period_ts": ts(offset_hours), "volume_fp": "10", "open_interest_fp": "5"}
    if bid is not None:
        c["yes_bid"] = {"close_dollars": str(bid)}
    if ask is not None:
        c["yes_ask"] = {"close_dollars": str(ask)}
    if price is not None:
        c["price"] = {"close_dollars": str(price)}
    return c


def market(event, suffix, strike_key, strike_id, result="no"):
    return {"ticker": f"{event}-{suffix}", "event_ticker": event, "result": result, "yes_sub_title": suffix,
            "open_time": "2026-08-10T00:00:00Z", "close_time": "2026-08-15T16:00:00Z",
            "custom_strike": {strike_key: strike_id}}


def football_milestone(start="2026-08-15T14:00:00Z"):
    return {"milestones": [{"primary_event_tickers": [FOOTBALL_EVENT], "start_date": start, "title": "Arsenal vs Chelsea",
                            "details": {"home_team_id": "h", "away_team_id": "a", "tie_id": "t"}}]}


def tennis_milestone():
    return {"milestones": [{"primary_event_tickers": [TENNIS_EVENT], "start_date": "2026-08-15T14:00:00Z",
                            "title": "Sinner vs Alcaraz",
                            "details": {"first_competitor_id": "p1", "second_competitor_id": "p2"}}]}


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """Points the Kalshi folder at a temporary one. Returns the folder with the downloaded JSON."""
    monkeypatch.setattr(config, "KALSHI_RAW", tmp_path / "kalshi")
    return tmp_path / "kalshi" / "history"


def put(raw, folder, name, payload):
    path = raw / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"payload": payload}), encoding="utf-8")


def add_football(raw, milestone=True, candles=None):
    markets = [market(FOOTBALL_EVENT, "ARS", "soccer_team", "h", "yes"),
               market(FOOTBALL_EVENT, "CHE", "soccer_team", "a"),
               market(FOOTBALL_EVENT, "TIE", "soccer_team", "t")]
    put(raw, "markets", "KXEPLGAME_historical_001.json", {"markets": markets})
    if milestone:
        put(raw, "milestones", f"{FOOTBALL_EVENT}.json", football_milestone())
    default = [candle(-2, 0.40, 0.45, 0.42), candle(-1, None, None), candle(1, 0.95, 0.97)]
    for m in markets:
        put(raw, "candles", f"{m['ticker']}.json", {"candlesticks": candles if candles is not None else default})


def add_tennis(raw, milestone=True):
    markets = [market(TENNIS_EVENT, "SIN", "tennis_competitor", "p1", "yes"),
               market(TENNIS_EVENT, "ALC", "tennis_competitor", "p2")]
    put(raw, "markets", "KXATPMATCH_live_001.json", {"markets": markets})
    if milestone:
        put(raw, "milestones", f"{TENNIS_EVENT}.json", tennis_milestone())
    for m in markets:
        put(raw, "candles", f"{m['ticker']}.json", {"candlesticks": [candle(-1, 0.5, 0.52, 0.5)]})


# Helpers ---------------------------------------------------------------------

def test_ticker_date():
    assert kalshi.ticker_date("KXEPLGAME-25AUG15ARSCHE").isoformat() == "2025-08-15"
    assert kalshi.ticker_date("KXWTAMATCH-26OCT21QURALK").isoformat() == "2026-10-21"


def test_kickoff_source_and_reschedule():
    event = "KXEPLGAME-26AUG15ARSCHE"
    assert kalshi.kickoff(event, {"start_date": "2026-08-15T14:00:00Z"}) == ("2026-08-15T14:00:00Z", "milestone")
    assert kalshi.kickoff(event, {"start_date": "2026-08-16T01:00:00Z"})[1] == "milestone"  # one day off is fine
    assert kalshi.kickoff(event, {"start_date": "2026-08-20T14:00:00Z"})[1] == "milestone_rescheduled"
    assert kalshi.kickoff(event, None) == ("", "missing")
    assert kalshi.kickoff(event, {}) == ("", "missing")


def test_outcome_roles():
    ms = football_milestone()["milestones"][0]
    roles = [kalshi.outcome_role("football", market(FOOTBALL_EVENT, x, "soccer_team", i), ms)
             for x, i in [("A", "h"), ("B", "a"), ("C", "t"), ("D", "other")]]
    assert roles == ["home", "away", "draw", "unmapped"]
    tennis = tennis_milestone()["milestones"][0]
    assert kalshi.outcome_role("tennis", market(TENNIS_EVENT, "S", "tennis_competitor", "p2"), tennis) == "player_2"
    assert kalshi.outcome_role("tennis", market(TENNIS_EVENT, "S", "tennis_competitor", "p2"), None) == "unmapped"


def test_find_milestone_picks_the_one_closest_to_the_ticker_date(raw):
    ms = football_milestone()
    ms["milestones"].append({**ms["milestones"][0], "start_date": "2026-09-30T14:00:00Z"})
    put(raw, "milestones", f"{FOOTBALL_EVENT}.json", ms)
    assert kalshi.find_milestone(FOOTBALL_EVENT)["start_date"] == "2026-08-15T14:00:00Z"
    assert kalshi.find_milestone("KXEPLGAME-26AUG16XXXYYY") is None


# Building the tables -------------------------------------------------------------

def test_build_football_tables(raw):
    add_football(raw)
    report = kalshi.build()
    assert report["problems"] == 0
    out = config.KALSHI_RAW
    markets = pd.read_csv(out / "kalshi_markets_football.csv")
    hourly = pd.read_csv(out / "kalshi_hourly_football.csv")
    assert list(markets.columns) == kalshi.MARKET_COLS
    assert list(hourly.columns) == kalshi.HOURLY_COLS
    assert sorted(markets["outcome_role"]) == ["away", "draw", "home"]
    assert set(markets["kickoff_source"]) == {"milestone"}
    assert len(hourly) == 9  # 3 markets x 3 candles

    first = hourly[hourly["market_ticker"] == f"{FOOTBALL_EVENT}-ARS"].reset_index(drop=True)
    assert first["minutes_to_kickoff"].tolist() == [120, 60, -60]
    assert first["pre_kickoff"].tolist() == [True, True, False]
    assert first["has_quote"].tolist() == [True, False, True]
    assert first.loc[0, "spread"] == pytest.approx(0.05)
    assert first.loc[0, "mid"] == pytest.approx(0.425)
    assert pd.isna(first.loc[1, "yes_bid_close"]) and pd.isna(first.loc[1, "mid"])


def test_no_quote_rows_leave_mid_and_spread_empty(raw):
    add_football(raw, candles=[candle(-1, 0.0, 0.01), candle(-2, None, 0.5), candle(-3, 0.4, 0.5)])
    kalshi.build()
    hourly = pd.read_csv(config.KALSHI_RAW / "kalshi_hourly_football.csv")
    one = hourly[hourly["market_ticker"] == f"{FOOTBALL_EVENT}-ARS"]
    no_quote = one[~one["has_quote"]]
    assert len(no_quote) == 2
    assert no_quote["mid"].isna().all() and no_quote["spread"].isna().all()
    assert no_quote["yes_bid_close"].notna().sum() == 1  # the raw bid of 0 is still there
    assert one[one["has_quote"]]["mid"].notna().all()


def test_csvs_land_next_to_the_raw_history_folder(raw):
    add_football(raw)
    add_tennis(raw)
    kalshi.build()
    for name in ["kalshi_markets_football", "kalshi_hourly_football", "kalshi_markets_tennis", "kalshi_hourly_tennis"]:
        assert (config.KALSHI_RAW / f"{name}.csv").exists()
    assert (raw / "markets").exists()


def test_build_tennis_tables_and_window(raw):
    add_tennis(raw)
    report = kalshi.build()
    markets = pd.read_csv(config.KALSHI_RAW / "kalshi_markets_tennis.csv")
    assert sorted(markets["outcome_role"]) == ["player_1", "player_2"]
    assert report["stats"]["tennis"]["markets_written"] == 2
    kalshi.build(build_from={"tennis": "2026-12-01T00:00:00Z"})  # window starts after the match
    assert len(pd.read_csv(config.KALSHI_RAW / "kalshi_markets_tennis.csv")) == 0


def test_event_without_milestone_is_excluded_not_written_blank(raw):
    add_football(raw, milestone=False)
    report = kalshi.build()
    assert report["stats"]["football"]["events_excluded"] == 1
    assert report["problems"] == 0
    assert len(pd.read_csv(config.KALSHI_RAW / "kalshi_markets_football.csv")) == 0


def test_unmapped_role_excludes_the_event(raw):
    add_football(raw)
    markets = [market(FOOTBALL_EVENT, "ARS", "soccer_team", "h"), market(FOOTBALL_EVENT, "CHE", "soccer_team", "a"),
               market(FOOTBALL_EVENT, "TIE", "soccer_team", "someone-else")]
    put(raw, "markets", "KXEPLGAME_historical_001.json", {"markets": markets})
    report = kalshi.build()
    assert report["stats"]["football"]["events_excluded"] == 1


def test_crossed_quote_is_a_problem(raw):
    add_football(raw, candles=[candle(-1, 0.60, 0.50)])
    report = kalshi.build()
    assert report["stats"]["football"]["bid_above_ask"] == 3
    assert report["problems"] == 3
    hourly = pd.read_csv(config.KALSHI_RAW / "kalshi_hourly_football.csv")
    assert not hourly["has_quote"].any()
    assert hourly["mid"].isna().all()


def test_duplicate_candle_is_dropped_and_counted(raw):
    add_football(raw, candles=[candle(-1, 0.4, 0.5), candle(-1, 0.4, 0.5)])
    report = kalshi.build()
    assert report["stats"]["football"]["duplicate_rows"] == 3
    assert report["problems"] == 3
    assert len(pd.read_csv(config.KALSHI_RAW / "kalshi_hourly_football.csv")) == 3


def test_missing_candle_file_is_a_problem(raw):
    add_football(raw)
    (raw / "candles" / f"{FOOTBALL_EVENT}-TIE.json").unlink()
    report = kalshi.build()
    assert report["stats"]["football"]["no_candle_file"] == 1
    assert report["problems"] >= 1  # and the event no longer has all three roles


def test_market_with_no_candles_is_kept(raw):
    add_football(raw, candles=[])
    report = kalshi.build()
    assert report["problems"] == 0
    assert report["stats"]["football"]["no_candles"] == 3
    assert len(pd.read_csv(config.KALSHI_RAW / "kalshi_markets_football.csv")) == 3


# Downloading -----------------------------------------------------------------

class FakeResponse:
    def __init__(self, url, payload):
        self.url, self._payload = url, payload

    def json(self):
        return self._payload


class FakeKalshi:
    """Answers the three endpoints from memory and counts the calls, so no internet is needed."""

    def __init__(self, fail_candles_for=()):
        self.calls = []
        self.fail_candles_for = fail_candles_for
        self.markets = [market(FOOTBALL_EVENT, "ARS", "soccer_team", "h", "yes")]

    def get(self, url, params=None):
        path = url.removeprefix(config.KALSHI_API)
        self.calls.append(path)
        if path == "/historical/markets":
            same = params["series_ticker"] == "KXEPLGAME"
            return FakeResponse(url, {"markets": self.markets if same else [], "cursor": ""})
        if path == "/markets":
            return FakeResponse(url, {"markets": [], "cursor": ""})
        if path == "/milestones":
            return FakeResponse(url, football_milestone())
        if path.endswith("/candlesticks"):
            if any(t in path for t in self.fail_candles_for):
                raise requests.HTTPError(response=type("R", (), {"status_code": 404})())
            return FakeResponse(url, {"candlesticks": [candle(-1, 0.4, 0.5)]})
        raise AssertionError(path)


def test_download_saves_raw_files_and_resumes(raw):
    fake = FakeKalshi()
    assert kalshi.download(fake, series=["KXEPLGAME"]) == []
    assert (raw / "milestones" / f"{FOOTBALL_EVENT}.json").exists()
    assert (raw / "candles" / f"{FOOTBALL_EVENT}-ARS.json").exists()
    assert (raw / "run_summary.json").exists()
    assert not list(raw.rglob("*.tmp"))
    first_calls = len(fake.calls)

    again = FakeKalshi()
    kalshi.download(again, series=["KXEPLGAME"])
    assert len(again.calls) < first_calls  # the milestone and candle files are not fetched again
    assert "/milestones" not in again.calls


def test_download_reports_a_failed_candle_file_and_carries_on(raw):
    fake = FakeKalshi(fail_candles_for=["ARS"])
    assert kalshi.download(fake, series=["KXEPLGAME"]) == [f"{FOOTBALL_EVENT}-ARS"]
    assert not (raw / "candles" / f"{FOOTBALL_EVENT}-ARS.json").exists()


def test_download_skips_markets_before_the_window(raw):
    fake = FakeKalshi()
    fake.markets[0]["close_time"] = "2025-01-01T00:00:00Z"  # football window starts 2025-07-01
    kalshi.download(fake, series=["KXEPLGAME"])
    assert "/milestones" not in fake.calls

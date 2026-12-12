# Responsible: Beman Moqbel Maknoota
"""Linking Kalshi's price history to our games (pvb/kalshi_prices.py)."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pvb import kalshi_prices as kp
from pvb.matching import FOOTBALL_CSV, TENNIS_CSV


def utc(text):
    return pd.Timestamp(text, tz="UTC")


def football_markets(event, series, kickoff, home, away, winner):
    """Kalshi's three markets for one game, as pvb/kalshi.py writes them."""
    names = {"home": home, "draw": "Tie", "away": away}
    return pd.DataFrame([{
        "event_ticker": event, "market_ticker": f"{event}-{role.upper()}", "series_ticker": series,
        "outcome_role": role, "outcome_name": name, "kickoff_utc": utc(kickoff),
        "result": "yes" if role == winner else "no",
    } for role, name in names.items()])


def tennis_markets(event, kickoff, player_1, player_2, winner):
    return pd.DataFrame([{
        "event_ticker": event, "market_ticker": f"{event}-{role[-1]}", "series_ticker": "KXATPMATCH",
        "outcome_role": role, "outcome_name": name, "kickoff_utc": utc(kickoff),
        "result": "yes" if name == winner else "no",
    } for role, name in [("player_1", player_1), ("player_2", player_2)]])


def game(article_id, league, kickoff, home, away, result, published=None):
    return {"article_id": article_id, "league": league, "kickoff": utc(kickoff), "home_team": home,
            "away_team": away, "result": result, "published": utc(published or kickoff) - pd.Timedelta(days=2)}


# Names -----------------------------------------------------------------------------

@pytest.mark.parametrize("kalshi, odds, same", [
    ("Leipzig", "RB Leipzig", True),
    ("PSG", "Paris SG", True),
    ("Paris", "Paris FC", True),
    ("Paris", "Paris SG", False),  # Paris FC is not PSG
    ("Stade Rennais", "Rennes", True),
    ("1. FC Cologne", "FC Koln", True),
    ("M´gladbach", "M'gladbach", True),
    ("Hamburg", "Hamburg", True),
    ("QPR", "QPR", True),
    ("Sheffield Wednesday", "Sheffield Weds", True),
    ("Sheffield United", "Sheffield Weds", False),
    ("Manchester United", "Man City", False),
    ("Inter", "Inter", True),
    ("Milan", "Inter", False),
])
def test_team_matches(kalshi, odds, same):
    assert kp.team_matches(kalshi, odds) is same


def test_pairs_within_keeps_only_close_times():
    left = pd.DataFrame({"id": [1, 2], "t": [utc("2026-01-10 23:00"), utc("2026-01-10 12:00")]})
    right = pd.DataFrame({"key": ["near", "edge", "far"],
                          "u": [utc("2026-01-12 01:00"), utc("2026-01-13 23:00"), utc("2026-01-14 00:00")]})
    pairs = kp.pairs_within(left, "t", right, "u", days=3)
    # id 1 (23:00 on the 10th) reaches 23:00 on the 13th; id 2 (noon) only noon on the 13th
    assert set(zip(pairs["id"], pairs["key"])) == {(1, "near"), (1, "edge"), (2, "near")}


# Linking football --------------------------------------------------------------------

def test_link_football_needs_league_teams_and_close_kickoff():
    markets = pd.concat([
        football_markets("PSGLEN", "KXLIGUE1GAME", "2026-02-01 20:00", "PSG", "Lens", "home"),
        football_markets("LEELIV", "KXEPLGAME", "2026-02-01 15:00", "Leeds United", "Liverpool", "away"),
        football_markets("ARSCHE", "KXEPLGAME", "2026-03-01 15:00", "Arsenal", "Chelsea", "draw"),
    ])
    games = pd.DataFrame([
        game(1, "F1", "2026-02-01 20:00", "Paris SG", "Lens", "H"),
        game(2, "E1", "2026-02-01 15:00", "Leeds", "Liverpool", "A"),  # Kalshi has it in another league
        game(3, "E0", "2026-03-05 15:00", "Arsenal", "Chelsea", "D"),  # 4 days from Kalshi's kick-off
    ])
    links = kp.link_football(kp.football_events(markets), games)
    assert list(links["article_id"]) == [1]
    assert links.iloc[0]["event_ticker"] == "PSGLEN"


def test_link_football_drops_wrong_results_and_ambiguous_links(caplog):
    markets = pd.concat([
        football_markets("A1", "KXEPLGAME", "2026-02-01 15:00", "Arsenal", "Chelsea", "home"),
        football_markets("B1", "KXEPLGAME", "2026-02-07 15:00", "Burnley", "Everton", "draw"),
        football_markets("B2", "KXEPLGAME", "2026-02-08 15:00", "Burnley", "Everton", "draw"),  # a second listing
    ])
    games = pd.DataFrame([
        game(1, "E0", "2026-02-01 15:00", "Arsenal", "Chelsea", "A"),  # Kalshi says home win
        game(2, "E0", "2026-02-07 15:00", "Burnley", "Everton", "D"),
    ])
    with caplog.at_level(logging.WARNING):
        links = kp.link_football(kp.football_events(markets), games)
    assert links.empty
    assert "ambiguous" in caplog.text and "result differs" in caplog.text


# Linking tennis ----------------------------------------------------------------------

def test_link_tennis_finds_each_players_market_in_either_order():
    markets = pd.concat([
        tennis_markets("SINALC", "2026-06-07 13:00", "Jannik Sinner", "Carlos Alcaraz", "Carlos Alcaraz"),
        tennis_markets("RUUFRI", "2026-06-07 13:00", "Casper Ruud", "Taylor Fritz", "Casper Ruud"),
    ])
    games = pd.DataFrame({
        "article_id": [1, 2], "date": [utc("2026-06-07"), utc("2026-06-07")],
        "player_a": ["Alcaraz C.", "Fritz T."], "player_b": ["Sinner J.", "Ruud C."],
        "a_won": [True, True],  # Fritz did not win: Kalshi disagrees, so match 2 is dropped
        "published": [utc("2026-06-06"), utc("2026-06-06")],
    })
    links = kp.link_tennis(markets, games)
    assert list(links["article_id"]) == [1]
    assert links.iloc[0]["market_a"] == "SINALC-2"  # Alcaraz is Kalshi's player 2
    assert links.iloc[0]["market_b"] == "SINALC-1"


# Prices --------------------------------------------------------------------------------

def hourly_rows(market, hours, mids, volumes, quoted=None):
    quoted = quoted or [True] * len(hours)
    return pd.DataFrame({
        "market_ticker": market, "end_period_utc": [utc(h) for h in hours], "mid": mids,
        "spread": 0.02, "has_quote": quoted, "volume": volumes,
    })


@pytest.fixture
def two_outcomes():
    hours = ["2026-01-01 09:00", "2026-01-01 10:00", "2026-01-01 11:00"]
    hourly = pd.concat([
        hourly_rows("A", hours, [0.40, 0.45, 0.60], [10, 20, 30]),
        hourly_rows("B", hours, [0.58, 0.005, 0.38], [5, 5, 5], quoted=[True, False, True]),
    ])
    links = pd.DataFrame({"article_id": [1], "event_ticker": ["E"], "kalshi_kickoff": [utc("2026-01-01 11:30")],
                          "market_a": ["A"], "market_b": ["B"]})
    return links, hourly


def test_prices_use_only_candles_closed_by_then(two_outcomes):
    links, hourly = two_outcomes
    moments = {"pub": pd.Series([utc("2026-01-01 09:30")]), "ko": pd.Series([utc("2026-01-01 10:59")])}
    row = kp.game_prices(links, {"a": "market_a", "b": "market_b"}, hourly, moments).iloc[0]
    assert row["pub_a"] == 0.40 and row["pub_b"] == 0.58  # the 10:00 candle had not closed at 9:30
    assert row["pub_age_hours"] == pytest.approx(0.5)
    assert row["ko_a"] == 0.45  # 10:00, not 11:00
    assert np.isnan(row["ko_b"])  # nobody quoting B at 10:00: no price
    assert np.isnan(row["ko_max_spread"])  # so the game fails any spread filter


def test_prices_at_exactly_the_candle_close_and_volume_in_between(two_outcomes):
    links, hourly = two_outcomes
    moments = {"pub": pd.Series([utc("2026-01-01 10:00")]), "ko": pd.Series([utc("2026-01-01 11:30")])}
    row = kp.game_prices(links, {"a": "market_a", "b": "market_b"}, hourly, moments).iloc[0]
    assert row["pub_a"] == 0.45 and row["pub_age_hours"] == 0
    assert row["ko_a"] == 0.60 and row["ko_b"] == 0.38 and row["ko_max_spread"] == 0.02
    assert row["volume_pub_to_ko"] == (60 + 15) - (30 + 10)


def test_no_price_before_the_market_opens(two_outcomes):
    links, hourly = two_outcomes
    moments = {"pub": pd.Series([utc("2025-12-30 12:00")]), "ko": pd.Series([utc("2026-01-01 11:30")])}
    row = kp.game_prices(links, {"a": "market_a", "b": "market_b"}, hourly, moments).iloc[0]
    assert np.isnan(row["pub_a"]) and np.isnan(row["pub_age_hours"])
    assert row["volume_pub_to_ko"] == 60 + 15  # everything traded up to kick-off


# The whole step ------------------------------------------------------------------------

@pytest.fixture
def kalshi_files(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {sport: {"markets": raw / f"m_{sport}.csv", "hourly": raw / f"h_{sport}.csv"} for sport in ("football", "tennis")}
    monkeypatch.setattr(kp, "KALSHI_FILES", files)
    monkeypatch.setattr(kp, "PRICES_CSV", {s: tmp_path / f"kalshi_{s}.csv" for s in ("football", "tennis")})
    monkeypatch.setattr(kp, "FOOTBALL_CSV", tmp_path / "matched_football.csv")
    monkeypatch.setattr(kp, "TENNIS_CSV", tmp_path / "matched_tennis.csv")

    pd.concat([
        football_markets("ARSCHE", "KXEPLGAME", "2026-02-01 14:00", "Arsenal", "Chelsea", "home"),
        football_markets("BUREVE", "KXEPLGAME", "2026-02-02 20:00", "Burnley", "Everton", "draw"),
    ]).to_csv(files["football"]["markets"], index=False)
    hours = ["2026-01-30 10:00", "2026-02-01 14:00", "2026-02-01 15:00"]
    pd.concat([hourly_rows(f"ARSCHE-{role}", hours, mids, [1, 1, 1]) for role, mids in
               [("HOME", [0.5, 0.55, 0.9]), ("DRAW", [0.3, 0.25, 0.08]), ("AWAY", [0.2, 0.2, 0.02])]]
              # Burnley v Everton: the market opened during the game, so there is no price before it
              + [hourly_rows(f"BUREVE-{role}", ["2026-02-02 21:00"], [0.3], [1]) for role in ("HOME", "DRAW", "AWAY")]
              ).to_csv(files["football"]["hourly"], index=False)
    # football-data says 15:00, Kalshi 14:00: the price is taken at the earlier time
    pd.DataFrame([game(7, "E0", "2026-02-01 15:00", "Arsenal", "Chelsea", "H"),
                  game(9, "E0", "2026-02-02 20:00", "Burnley", "Everton", "D")]
                 ).assign(published=utc("2026-01-30 10:30")).to_csv(tmp_path / "matched_football.csv", index=False)

    tennis_markets("SINALC", "2026-06-07 13:00", "Jannik Sinner", "Carlos Alcaraz", "Jannik Sinner"
                   ).to_csv(files["tennis"]["markets"], index=False)
    pd.concat([hourly_rows("SINALC-1", ["2026-06-07 12:00"], [0.6], [3]), hourly_rows("SINALC-2", ["2026-06-07 12:00"], [0.4], [3])]
              ).to_csv(files["tennis"]["hourly"], index=False)
    pd.DataFrame({"article_id": [8], "date": ["2026-06-07"], "player_a": ["Sinner J."], "player_b": ["Alcaraz C."],
                  "a_won": [True], "published": ["2026-06-06 09:00:00+00:00"]}).to_csv(tmp_path / "matched_tennis.csv", index=False)
    return tmp_path


def test_build_writes_one_row_per_linked_preview(kalshi_files):
    tables = kp.build()
    football = pd.read_csv(kalshi_files / "kalshi_football.csv")
    assert list(football["article_id"]) == [7]  # 9 is linked but has no price before kick-off
    row = football.iloc[0]
    assert (row["pub_home"], row["pub_draw"], row["pub_away"]) == (0.5, 0.3, 0.2)
    assert (row["ko_home"], row["ko_draw"], row["ko_away"]) == (0.55, 0.25, 0.2)  # 14:00, not 15:00
    tennis = pd.read_csv(kalshi_files / "kalshi_tennis.csv")
    assert list(tennis["article_id"]) == [8]
    assert np.isnan(tennis.iloc[0]["pub_a"])  # published before Kalshi's first candle
    assert (tennis.iloc[0]["ko_a"], tennis.iloc[0]["ko_b"]) == (0.6, 0.4)
    assert set(tables) == {"football", "tennis"}


def test_build_explains_missing_history(kalshi_files):
    kp.KALSHI_FILES["football"]["hourly"].unlink()
    with pytest.raises(FileNotFoundError, match="python -m pvb kalshi"):
        kp.build(["football"])


def test_build_names_missing_columns(kalshi_files):
    path = kp.KALSHI_FILES["football"]["hourly"]
    pd.read_csv(path).drop(columns="has_quote").to_csv(path, index=False)
    with pytest.raises(ValueError, match="has_quote"):
        kp.build(["football"])


# The real tables in data/processed/ (on GitHub, so CI checks them too) -------------------

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


@pytest.mark.parametrize("sport, matched, outcomes", [
    ("football", FOOTBALL_CSV.name, ["home", "draw", "away"]),
    ("tennis", TENNIS_CSV.name, ["a", "b"]),
])
def test_real_kalshi_tables(sport, matched, outcomes):
    path = PROCESSED / f"kalshi_{sport}.csv"
    if not path.exists():
        pytest.skip(f"no {path.name} yet; run `python -m pvb kalshi-prices`")
    table = pd.read_csv(path)
    games = pd.read_csv(PROCESSED / matched)
    assert table["article_id"].is_unique and table["event_ticker"].is_unique
    assert table["article_id"].isin(games["article_id"]).all()
    prices = table[[f"{m}_{o}" for m in ("pub", "ko") for o in outcomes]]
    assert ((prices >= 0) & (prices <= 1) | prices.isna()).all().all()
    assert (table[["pub_age_hours", "ko_age_hours"]].dropna() >= 0).all().all()  # never a candle from later
    assert (table["volume_pub_to_ko"] >= 0).all()

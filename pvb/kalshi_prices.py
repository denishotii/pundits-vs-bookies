"""Kalshi prices for our games: around the time each preview came out, and just before kick-off.

Kalshi is a prediction market. Each outcome of a game (home win, draw, away win;
or one player winning) is a contract that pays $1 if it happens, so a price of
0.62 says the market puts it at about 62%. `python -m pvb kalshi` downloads
Kalshi's hourly price history into data/raw/kalshi/ (pvb/kalshi.py). This module
links that history to our matched games and keeps four moments per game:

- pre:  24 hours before the preview came out
- pub:  the preview's publish time
- post: 24 hours after it came out, or kick-off if that is sooner
- ko:   kick-off. Kalshi and football-data disagree on it for a few games
       (by up to 3 hours), so we take the earlier of the two.

At each moment we use the last hourly candle that closed at or before it, so
nothing from after the moment leaks in. The price is the midpoint of the best
bid and ask. It is left empty when one side of the book was empty (Kalshi's
has_quote is false: nobody bidding, or nobody offering). `max_spread` is the
widest bid-ask spread among the game's outcomes and is empty if any outcome had
no quote, so `max_spread <= 0.05` keeps the games where every outcome had a tight
quote. The midpoints of a game's outcomes add up to about 1, not exactly 1.

Links: a football game needs the same league, both team names (`team_matches`)
and a Kalshi kick-off within 3 days of ours; a tennis match needs both players
(matching.same_player) and Kalshi's start within 2 days of tennis-data's date.
A link is kept only if it is the only candidate on both sides and Kalshi's
settled result agrees with ours. Games whose Kalshi market opened only after
kick-off have no price before the game and are left out.

Output, one row per linked preview, numbers only:
data/processed/kalshi_football.csv and data/processed/kalshi_tennis.csv.
"""

from __future__ import annotations

import logging

import pandas as pd

from . import config
from .matching import ALIASES, FOOTBALL_CSV, TENNIS_CSV, normalise_name, same_player

log = logging.getLogger(__name__)

KALSHI_FILES = {
    sport: {"markets": config.KALSHI_RAW / f"kalshi_markets_{sport}.csv",
            "hourly": config.KALSHI_RAW / f"kalshi_hourly_{sport}.csv"}
    for sport in config.SPORTS
}
PRICES_CSV = {sport: config.PROCESSED / f"kalshi_{sport}.csv" for sport in config.SPORTS}

# The columns we need from pvb/kalshi.py's tables (the full schema is in its docstring)
MARKET_COLUMNS = ["event_ticker", "market_ticker", "series_ticker", "outcome_role", "outcome_name", "kickoff_utc", "result"]
HOURLY_COLUMNS = ["market_ticker", "end_period_utc", "mid", "spread", "has_quote", "volume"]

SERIES_LEAGUE = {
    "KXEPLGAME": "E0", "KXEFLCHAMPIONSHIPGAME": "E1", "KXBUNDESLIGAGAME": "D1",
    "KXLALIGAGAME": "SP1", "KXSERIEAGAME": "I1", "KXLIGUE1GAME": "F1",
}
# Kalshi team names that need help to meet football-data's (matching.ALIASES does the rest)
TEAM_ALIASES = {
    "1. FC Cologne": "FC Koln",
    "M´gladbach": "M'gladbach",  # Kalshi writes an acute accent, not an apostrophe
    "Paris": "Paris FC",  # or it would also match Paris SG
    "PSG": "Paris SG",
    "Stade Rennais": "Rennes",
}
FOOTBALL_DAYS = 3
TENNIS_DAYS = 2
OUTCOMES = {"football": ("home", "draw", "away"), "tennis": ("a", "b")}
MOMENTS = ("pre", "pub", "post", "ko")
WINDOW = pd.Timedelta(hours=24)  # pre and post lie this far from the publish time


# Linking -----------------------------------------------------------------------

def _words(name: str) -> set[str]:
    return set(normalise_name(ALIASES.get(name, name)).split())


def team_matches(kalshi_name: str, odds_name: str) -> bool:
    """Kalshi's team name and football-data's name for the same club: one's words hold the other's.

    >>> team_matches("Leipzig", "RB Leipzig")
    True
    >>> team_matches("PSG", "Paris SG")
    True
    >>> team_matches("Paris", "Paris SG")  # Kalshi's "Paris" is Paris FC
    False
    >>> team_matches("Milan", "Inter")
    False
    """
    kalshi, odds = _words(TEAM_ALIASES.get(kalshi_name, kalshi_name)), _words(odds_name)
    return kalshi <= odds or odds <= kalshi


def pairs_within(left: pd.DataFrame, left_time: str, right: pd.DataFrame, right_time: str, days: int,
                 on: tuple[str, ...] = ()) -> pd.DataFrame:
    """Every (left, right) pair of rows whose times are at most `days` apart (and that agree on `on`).

    Joining on the day, shifted by -days ... +days, avoids building every possible pair.
    """
    right = right.assign(_day=right[right_time].dt.floor("D"))
    shifted = pd.concat([left.assign(_day=left[left_time].dt.floor("D") + pd.Timedelta(days=shift))
                         for shift in range(-days, days + 1)])
    pairs = shifted.merge(right, on=["_day", *on])
    near = (pairs[left_time] - pairs[right_time]).abs() <= pd.Timedelta(days=days)
    return pairs[near].drop(columns="_day").reset_index(drop=True)


def _keep_single(pairs: pd.DataFrame, what: str) -> pd.DataFrame:
    """Drop every link where a game or a Kalshi event has more than one candidate."""
    single = ~pairs["article_id"].duplicated(keep=False) & ~pairs["event_ticker"].duplicated(keep=False)
    if (~single).any():
        log.warning("%s: %d ambiguous links dropped", what, (~single).sum())
    return pairs[single]


def _keep_agreeing(pairs: pd.DataFrame, agree: pd.Series, what: str) -> pd.DataFrame:
    if (~agree).any():
        log.warning("%s: %d links dropped because Kalshi's result differs from ours: %s",
                    what, (~agree).sum(), list(pairs.loc[~agree, "event_ticker"][:5]))
    return pairs[agree]


def football_events(markets: pd.DataFrame) -> pd.DataFrame:
    """One row per Kalshi game: league, Kalshi kick-off, team names and the winning outcome (H, D or A)."""
    events = markets.pivot_table(index=["event_ticker", "series_ticker", "kickoff_utc"], columns="outcome_role",
                                 values="outcome_name", aggfunc="first").reset_index()
    winner = markets[markets["result"] == "yes"].set_index("event_ticker")["outcome_role"]
    events["kalshi_result"] = events["event_ticker"].map(winner.map({"home": "H", "draw": "D", "away": "A"}))
    events["league"] = events["series_ticker"].map(SERIES_LEAGUE)
    return events.rename(columns={"home": "kalshi_home", "away": "kalshi_away"})


def link_football(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Our matched football games -> Kalshi events: article_id, event_ticker, kalshi_kickoff."""
    pairs = pairs_within(games, "kickoff", events, "kickoff_utc", FOOTBALL_DAYS, on=("league",))
    same = [team_matches(kh, h) and team_matches(ka, a) for kh, h, ka, a in
            zip(pairs["kalshi_home"], pairs["home_team"], pairs["kalshi_away"], pairs["away_team"])]
    pairs = _keep_single(pairs[same], "football")
    pairs = _keep_agreeing(pairs, pairs["kalshi_result"] == pairs["result"], "football")
    return pairs[["article_id", "event_ticker"]].assign(kalshi_kickoff=pairs["kickoff_utc"])


def link_tennis(markets: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Our matched tennis matches -> Kalshi events: article_id, event_ticker, kalshi_kickoff,
    and the Kalshi market of each player (market_a, market_b)."""
    players = markets[["event_ticker", "kickoff_utc", "market_ticker", "outcome_name", "result"]]
    both_orders = players.merge(players, on=["event_ticker", "kickoff_utc"], suffixes=("_a", "_b"))
    both_orders = both_orders[both_orders["market_ticker_a"] != both_orders["market_ticker_b"]]
    pairs = pairs_within(games, "date", both_orders, "kickoff_utc", TENNIS_DAYS)
    same = [same_player(a, ka) and same_player(b, kb) for a, ka, b, kb in
            zip(pairs["player_a"], pairs["outcome_name_a"], pairs["player_b"], pairs["outcome_name_b"])]
    pairs = _keep_single(pairs[same], "tennis")
    pairs = _keep_agreeing(pairs, (pairs["result_a"] == "yes") == pairs["a_won"].astype(bool), "tennis")
    return pairs.rename(columns={"market_ticker_a": "market_a", "market_ticker_b": "market_b"})[
        ["article_id", "event_ticker", "market_a", "market_b"]].assign(kalshi_kickoff=pairs["kickoff_utc"])


# Prices --------------------------------------------------------------------------

def prices_at(outcomes: pd.DataFrame, hourly: pd.DataFrame, moment: str) -> pd.DataFrame:
    """For each (article_id, outcome, market_ticker) row, the last candle closed at or before `moment`.

    Returns article_id, outcome, price (midpoint), spread, end_period_utc and the volume traded
    in the market up to then.
    """
    left = outcomes.dropna(subset=[moment]).sort_values(moment)
    found = pd.merge_asof(left, hourly, left_on=moment, right_on="end_period_utc", by="market_ticker",
                          direction="backward", allow_exact_matches=True)
    quoted = found["has_quote"].astype("boolean").fillna(False).astype(bool)
    return found.assign(price=found["mid"].where(quoted), spread=found["spread"].where(quoted))


def game_prices(links: pd.DataFrame, outcome_markets: dict[str, str], hourly: pd.DataFrame,
                moments: dict[str, pd.Series]) -> pd.DataFrame:
    """One row per linked game: the price of each outcome, the widest spread and the candle age at each moment.

    `outcome_markets` names, for each outcome, the column of `links` that holds its market
    ticker. `moments` maps each moment's name ("pub" and "ko" at least) to a time for each row of `links`.
    """
    outcomes = pd.concat([
        pd.DataFrame({"article_id": links["article_id"], "outcome": outcome, "market_ticker": links[column],
                      **{name: times.to_numpy() for name, times in moments.items()}})
        for outcome, column in outcome_markets.items()
    ], ignore_index=True)
    hourly = hourly.sort_values(["market_ticker", "end_period_utc"])
    hourly = hourly.assign(traded=hourly.groupby("market_ticker")["volume"].cumsum()).sort_values("end_period_utc")

    table = links[["article_id", "event_ticker", "kalshi_kickoff"]].set_index("article_id")
    traded = {}
    for moment in moments:
        found = prices_at(outcomes, hourly, moment)
        wide = found.pivot(index="article_id", columns="outcome", values="price")
        for outcome in outcome_markets:
            table[f"{moment}_{outcome}"] = wide.get(outcome)
        spreads = found.pivot(index="article_id", columns="outcome", values="spread")
        table[f"{moment}_max_spread"] = spreads.max(axis=1, skipna=False)
        age = (found[moment] - found["end_period_utc"]).dt.total_seconds() / 3600
        table[f"{moment}_age_hours"] = age.groupby(found["article_id"]).max()
        traded[moment] = found.groupby("article_id")["traded"].sum(min_count=1)
    table["volume_pub_to_ko"] = traded["ko"] - traded["pub"].reindex(table.index).fillna(0)
    return table.reset_index()


# Build ---------------------------------------------------------------------------

def read_kalshi(sport: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = KALSHI_FILES[sport]
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(
                f"No {path}. Run `python -m pvb kalshi` first, or unzip kalshi_history_csvs.zip "
                f"(the Kalshi history release) into {config.KALSHI_RAW}.")
    markets = pd.read_csv(files["markets"])
    hourly = pd.read_csv(files["hourly"], usecols=lambda c: c in HOURLY_COLUMNS)
    for table, columns, path in [(markets, MARKET_COLUMNS, files["markets"]), (hourly, HOURLY_COLUMNS, files["hourly"])]:
        missing = set(columns) - set(table.columns)
        if missing:
            raise ValueError(f"{path.name} lacks the columns {sorted(missing)}")
    markets["kickoff_utc"] = pd.to_datetime(markets["kickoff_utc"], utc=True, format="ISO8601")
    hourly["end_period_utc"] = pd.to_datetime(hourly["end_period_utc"], utc=True, format="ISO8601")
    hourly["market_ticker"] = hourly["market_ticker"].astype(str)
    return markets, hourly


def read_games(sport: str) -> pd.DataFrame:
    path = FOOTBALL_CSV if sport == "football" else TENNIS_CSV
    if not path.exists():
        raise FileNotFoundError(f"No {path}. Run `python -m pvb match` first.")
    games = pd.read_csv(path)
    for column in ["published", "kickoff", "date"]:
        if column in games:
            games[column] = pd.to_datetime(games[column], utc=True)
    return games


def build_sport(sport: str) -> pd.DataFrame:
    markets, hourly = read_kalshi(sport)
    games = read_games(sport)
    if sport == "football":
        links = link_football(football_events(markets), games)
        roles = markets.pivot(index="event_ticker", columns="outcome_role", values="market_ticker")
        links = links.join(roles[list(OUTCOMES["football"])], on="event_ticker")
        outcome_markets = {outcome: outcome for outcome in OUTCOMES["football"]}
        kickoff = links["article_id"].map(games.set_index("article_id")["kickoff"])
        ko = pd.concat([kickoff, links["kalshi_kickoff"]], axis=1).min(axis=1)
    else:
        links = link_tennis(markets, games)
        outcome_markets = {"a": "market_a", "b": "market_b"}
        ko = links["kalshi_kickoff"]
    published = links["article_id"].map(games.set_index("article_id")["published"])
    post = pd.concat([published + WINDOW, ko], axis=1).min(axis=1)
    table = game_prices(links, outcome_markets, hourly, {"pre": published - WINDOW, "pub": published, "post": post, "ko": ko})
    in_play_only = table["ko_age_hours"].isna()  # no candle before kick-off: the market opened in play
    if in_play_only.any():
        log.info("%s: %d games dropped because Kalshi's market opened only after kick-off", sport, in_play_only.sum())
    table = table[~in_play_only]
    log.info("%s: %d of %d previews linked to a Kalshi market", sport, len(table), len(games))
    return table.sort_values("article_id", ignore_index=True)


def build(sports=config.SPORTS) -> dict[str, pd.DataFrame]:
    tables = {}
    for sport in sports:
        table = build_sport(sport)
        prices = [f"{m}_{c}" for m in MOMENTS for c in (*OUTCOMES[sport], "max_spread")]
        others = [f"{m}_age_hours" for m in MOMENTS] + ["volume_pub_to_ko"]
        table = table.round({**dict.fromkeys(prices, 4), **dict.fromkeys(others, 2)})
        config.PROCESSED.mkdir(parents=True, exist_ok=True)
        table.to_csv(PRICES_CSV[sport], index=False)
        tables[sport] = table
    return tables

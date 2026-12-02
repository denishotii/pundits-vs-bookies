"""Part 2: the three Kalshi tests, football only.

`python -m pvb kalshi-analyse` reads data/processed/ and writes to results/. The
rules were fixed in docs/plan.md ("Part 2: the Kalshi tests") before the first run.

1. kalshi_reaction: after a preview comes out, does Kalshi's price move towards
   the pick? The method is that of test 2 in analysis.py: the picked outcome is
   compared with unpicked outcomes of the same kind and a similar starting price.
   The main window is the first 24 hours after publication. A second one runs on
   to kick-off; it catches slow reactions but also much more unrelated news, so it
   is noisier. The 24 hours before publication are a placebo: nobody could have
   read the preview yet, so a move towards the pick there means that shared news,
   not the preview, moves prices.
2. kalshi_text: does the text say more than Kalshi's price just before kick-off?
   The models of test 1, fitted on the same four seasons, read Kalshi's price in
   place of the closing odds in 2025/26 and 2026/27.
3. kalshi_vs_bookmakers and kalshi_calibration: are Kalshi's prices as good as
   the closing odds, and do outcomes happen as often as their price says?

A game counts if every outcome had a bid-ask spread of at most 5 cents and a price
at most 2 hours old, at each moment a test uses. Prices are scaled to add up to 1.
Tennis is left out: only 158 matches have tight prices at both moments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis
from .analysis import RESULTS, brier, fit_and_predict, log_loss, mean_with_ci, outcome_moves, picked_effect, roi_with_ci
from .kalshi_prices import OUTCOMES, PRICES_CSV

MAX_SPREAD = 0.05  # dollars
MAX_AGE_HOURS = 2
WINDOWS = {
    "First 24 hours after publication (main test)": ("pub", "post"),
    "Publication to kick-off": ("pub", "ko"),
    "24 hours before publication (placebo)": ("pre", "pub"),
}
PRICE_BANDS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1]


def load() -> pd.DataFrame:
    """The football games of analysis.load, with Kalshi's prices where there are any (2025/26 on)."""
    path = PRICES_CSV["football"]
    if not path.exists():
        raise FileNotFoundError(f"No {path.name} yet. Run `python -m pvb kalshi-prices` first.")
    return analysis.load("football").merge(pd.read_csv(path), on="article_id", how="left", validate="one_to_one")


def has_prices(games: pd.DataFrame, *moments: str) -> np.ndarray:
    """True for games with a tight and fresh price for every outcome at each of `moments`."""
    keep = np.full(len(games), True)
    for moment in moments:  # an empty spread or age compares as False, so games without a price drop out
        keep &= (games[f"{moment}_max_spread"] <= MAX_SPREAD) & (games[f"{moment}_age_hours"] <= MAX_AGE_HOURS)
    return keep


def usable(games: pd.DataFrame, *moments: str) -> pd.DataFrame:
    return games[has_prices(games, *moments)].reset_index(drop=True)


def prices(games: pd.DataFrame, moment: str) -> np.ndarray:
    """Kalshi's probabilities of home, draw and away at `moment`, scaled so that each row adds up to 1."""
    raw = games[[f"{moment}_{outcome}" for outcome in OUTCOMES["football"]]].to_numpy(float)
    return raw / raw.sum(axis=1, keepdims=True)


# 1. Reaction to the preview -------------------------------------------------------

def reaction(games: pd.DataFrame, bands: int = 10) -> pd.DataFrame:
    """excess_pp: how much more the picked outcome gained than similar unpicked ones, in points."""
    rows = []
    for name, (start, end) in WINDOWS.items():
        here = usable(games, start, end)
        outcomes = outcome_moves(prices(here, start), prices(here, end), here["pick"].to_numpy(), bands)
        effect = picked_effect(outcomes)
        rows.append({
            "window": name, "games": len(here), "pick_move_pp": outcomes.loc[outcomes["picked"], "move"].mean(),
            "excess_pp": effect["mean"], "ci_low": effect["ci_low"], "ci_high": effect["ci_high"], "p_value": effect["p_value"],
        })
    return pd.DataFrame(rows)


# 2. Text beyond Kalshi's price ----------------------------------------------------

def text_predictions(games: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The models of test 1, reading Kalshi's last price in place of the closing odds.

    They are fitted on the training seasons with the odds, exactly as in test 1, so
    nothing is learned from a season that has Kalshi prices. Returns the games used
    (training games and games with a Kalshi price) and each model's probabilities.
    'Kalshi price' is the price as it is.
    """
    train = games["sample"] == "train"
    games = games[train | has_prices(games, "ko")].reset_index(drop=True)
    train = (games["sample"] == "train").to_numpy()
    market = analysis.implied_probabilities(analysis.odds(games, "football"))
    market[~train] = prices(games[~train], "ko")
    found = {"Kalshi price": market}
    for name, columns in analysis.models("football").items():
        found[name.replace("odds", "Kalshi")] = fit_and_predict(games, "football", columns, market)
    return games, found


def text_beyond_kalshi(games: pd.DataFrame) -> pd.DataFrame:
    """change_vs_kalshi is a model's log loss minus that of the 'Kalshi' model, which knows only the price.

    Below 0 means the pick or the text knows something Kalshi's price doesn't.
    """
    games, predicted = text_predictions(games)
    groups = {"2025/26 and 2026/27": games["sample"] != "train", "2025/26": games["sample"] == "test",
              "2026/27": games["sample"] == "check"}
    rows = []
    for group, keep in groups.items():
        keep = keep.to_numpy()
        y = games["y"].to_numpy()[keep]
        baseline = log_loss(predicted["Kalshi"][keep], y)
        for name, probabilities in predicted.items():
            p = probabilities[keep]
            change = mean_with_ci(log_loss(p, y) - baseline) if name != "Kalshi" else {}
            rows.append({
                "seasons": group, "model": name, "games": keep.sum(),
                "log_loss": log_loss(p, y).mean(), "brier": brier(p, y).mean(),
                "change_vs_kalshi": change.get("mean", np.nan), "ci_low": change.get("ci_low", np.nan),
                "ci_high": change.get("ci_high", np.nan), "p_value": change.get("p_value", np.nan),
            })
    return pd.DataFrame(rows)


# 3. Kalshi against the bookmakers -------------------------------------------------

def kalshi_vs_bookmakers(games: pd.DataFrame) -> pd.DataFrame:
    """Scores of Kalshi's last price and of the closing odds on the same games.

    log_loss_difference is Kalshi minus bookmakers: below 0 means Kalshi was better.
    Kalshi's price can be up to an hour older than the closing odds, so the last
    row keeps only the games where it is at most 15 minutes old.
    """
    games = usable(games, "ko")
    groups = {"All games": np.full(len(games), True)}
    for season in sorted(games["season"].unique()):
        groups[analysis.season_label(season, "football")] = (games["season"] == season).to_numpy()
    groups["Kalshi price at most 15 minutes old"] = (games["ko_age_hours"] <= 0.25).to_numpy()
    y = games["y"].to_numpy()
    kalshi, books = prices(games, "ko"), analysis.implied_probabilities(analysis.odds(games, "football"))
    rows = []
    for name, keep in groups.items():
        if not keep.any():
            continue
        difference = mean_with_ci(log_loss(kalshi[keep], y[keep]) - log_loss(books[keep], y[keep]))
        rows.append({
            "games": name, "n": keep.sum(),
            "log_loss_kalshi": log_loss(kalshi[keep], y[keep]).mean(), "log_loss_bookmakers": log_loss(books[keep], y[keep]).mean(),
            "brier_kalshi": brier(kalshi[keep], y[keep]).mean(), "brier_bookmakers": brier(books[keep], y[keep]).mean(),
            "log_loss_difference": difference["mean"], "ci_low": difference["ci_low"], "ci_high": difference["ci_high"],
            "p_value": difference["p_value"],
        })
    return pd.DataFrame(rows)


def calibration(games: pd.DataFrame) -> pd.DataFrame:
    """Per band of probabilities: how often the outcomes happened, against what the market said.

    `gap` is happened minus predicted. Long shots that win less often than their
    price says (gap below 0), and favourites that win more often, are the
    favourite-longshot bias. The interval is clustered by game.
    """
    games = usable(games, "ko")
    happened = np.eye(3)[games["y"]].ravel()
    game = np.repeat(np.arange(len(games)), 3)
    rows = []
    for source, p in [("Kalshi", prices(games, "ko")),
                      ("bookmakers", analysis.implied_probabilities(analysis.odds(games, "football")))]:
        p = p.ravel()
        band = pd.cut(p, PRICE_BANDS, labels=False)
        for i, (low, high) in enumerate(zip(PRICE_BANDS, PRICE_BANDS[1:])):
            here = band == i
            if not here.any():
                continue
            gap = roi_with_ci(np.bincount(game[here], (happened - p)[here], len(games)),
                              np.bincount(game[here], minlength=len(games)))
            rows.append({"source": source, "from": low, "to": high, "outcomes": here.sum(), "predicted": p[here].mean(),
                         "happened": happened[here].mean(), "gap": gap["roi"], "ci_low": gap["ci_low"], "ci_high": gap["ci_high"]})
    return pd.DataFrame(rows)


# Running it all -------------------------------------------------------------------

def make_tables(games: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "kalshi_reaction": reaction(games),
        "kalshi_text": text_beyond_kalshi(games),
        "kalshi_vs_bookmakers": kalshi_vs_bookmakers(games),
        "kalshi_calibration": calibration(games),
    }


def run(results: Path = RESULTS) -> dict[str, pd.DataFrame]:
    tables = make_tables(load())
    results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.round(6).to_csv(results / f"{name}.csv", index=False)
    chart = tables["kalshi_reaction"]
    analysis.forest_chart(chart["window"], chart["excess_pp"], chart["ci_low"], chart["ci_high"],
                          "Football: did Kalshi's price move towards the pick?",
                          "Extra change in the pick's probability, percentage points (above 0 = towards the pick)",
                          results / "kalshi_reaction.png")
    return tables

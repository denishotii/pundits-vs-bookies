# Responsible: Beman Moqbel Maknoota
"""The three Kalshi tests (pvb/kalshi_analysis.py), on made-up games where the right answer is known."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pvb import config, kalshi_analysis as ka
from pvb.analysis import PICK_FEATURES, TEXT_FEATURES
from pvb.features import split_of

RESULTS = Path(__file__).resolve().parents[1] / "results"


def simulate(n=3000, seed=0, drift_before=0.0, drift_after=0.0):
    """Games whose picked outcome gains `drift_*` before and after the preview; results follow the last price."""
    rng = np.random.default_rng(seed)
    start = rng.dirichlet([6, 4, 5], n)
    pick = np.array([rng.choice(3, p=p) for p in start])  # likely outcomes are picked more often

    def move(p, drift):
        p = p + rng.normal(0, 0.01, p.shape) + drift * (np.eye(3)[pick] - 1 / 3) * 1.5
        p = np.clip(p, 0.02, None)
        return p / p.sum(axis=1, keepdims=True)

    pub = move(start, drift_before)
    post = move(pub, drift_after)
    moments = {"pre": start, "pub": pub, "post": post, "ko": post}
    games = pd.DataFrame({"article_id": np.arange(n), "pick": pick, "season": np.where(np.arange(n) < 2 * n // 3, "2526", "2627"),
                          "y": [rng.choice(3, p=p) for p in post]})
    for moment, p in moments.items():
        games[[f"{moment}_{o}" for o in ("home", "draw", "away")]] = p
        games[f"{moment}_max_spread"], games[f"{moment}_age_hours"] = 0.02, 0.5
    games[[f"closing_odds_{o}" for o in ("home", "draw", "away")]] = 1 / post
    for column in PICK_FEATURES["football"] + TEXT_FEATURES["football"]:
        games[column] = rng.normal(size=n)
    return games


def with_training_seasons(games, seed=9):
    """Add as many 2024/25 games, which have odds but no Kalshi prices, as in the real data."""
    earlier = simulate(len(games), seed=seed).assign(season="2425")
    earlier["article_id"] += len(games)
    earlier[[c for c in earlier if c.startswith(("pre_", "pub_", "post_", "ko_"))]] = np.nan
    both = pd.concat([earlier, games], ignore_index=True)
    return both.assign(sample=split_of(both["season"], "football"))


# Which games count -------------------------------------------------------------------

def test_usable_needs_a_tight_and_fresh_price_at_every_moment():
    games = simulate(6)
    games.loc[0, "pub_max_spread"] = 0.06
    games.loc[1, "ko_age_hours"] = 2.5
    games.loc[2, "pub_max_spread"] = np.nan  # an outcome without a quote
    games.loc[3, "pre_max_spread"] = 0.50  # doesn't matter for this window
    assert list(ka.usable(games, "pub", "ko")["article_id"]) == [3, 4, 5]
    assert list(ka.usable(games, "ko")["article_id"]) == [0, 2, 3, 4, 5]


def test_prices_add_up_to_one():
    games = simulate(5)
    games[["ko_home", "ko_draw", "ko_away"]] *= 1.02  # Kalshi's midpoints add up to about 1, not exactly 1
    assert np.allclose(ka.prices(games, "ko").sum(axis=1), 1)


# 1. Reaction ---------------------------------------------------------------------------

def test_reaction_finds_a_move_after_the_preview_only():
    table = ka.reaction(simulate(drift_after=0.01)).set_index("window")
    main, placebo = table.iloc[0], table.iloc[2]
    assert main["ci_low"] > 0 and main["excess_pp"] == pytest.approx(1.5, abs=0.25)  # 1 point up, the others half a point down
    assert placebo["ci_low"] < 0 < placebo["ci_high"]


def test_reaction_shows_in_the_placebo_when_the_move_came_first():
    table = ka.reaction(simulate(drift_before=0.01)).set_index("window")
    assert table.iloc[2]["ci_low"] > 0  # moved before anyone could read the preview
    assert abs(table.iloc[0]["excess_pp"]) < 0.15


def test_reaction_rarely_cries_wolf():
    p_values = [ka.reaction(simulate(800, seed=seed)).iloc[0]["p_value"] for seed in range(40)]
    assert np.mean(np.array(p_values) < 0.05) <= 0.15  # about 5% expected when nothing happens


# 2. Text beyond Kalshi -------------------------------------------------------------------

def test_text_model_wins_only_if_the_text_is_informative():
    games = with_training_seasons(simulate(4000))
    text = ("2025/26 and 2026/27", "Kalshi + pick + text")
    noise = ka.text_beyond_kalshi(games).set_index(["seasons", "model"])
    assert abs(noise.loc[text, "change_vs_kalshi"]) < 0.01
    games["nb_home_vs_draw"] = (games["y"] == 0) + np.random.default_rng(1).normal(0, 1, len(games))  # knows the result
    told = ka.text_beyond_kalshi(games).set_index(["seasons", "model"])
    assert told.loc[text, "ci_high"] < 0
    counts = told["games"].groupby("seasons").first()
    assert counts["2025/26"] + counts["2026/27"] == counts["2025/26 and 2026/27"] == 4000  # no training games


def test_text_model_never_learns_from_a_season_with_kalshi_prices():
    games = with_training_seasons(simulate(900))
    _, before = ka.text_predictions(games)
    later = games["season"].isin([*config.SPLITS["football"]["test"], *config.SPLITS["football"]["check"]])
    games.loc[later, "y"] = (games.loc[later, "y"] + 1) % 3
    _, after = ka.text_predictions(games)
    for name in before:
        np.testing.assert_allclose(before[name], after[name])


def test_text_model_reads_kalshi_prices_and_drops_games_without_them():
    games = with_training_seasons(simulate(300))
    games.loc[games.index[-1], "ko_max_spread"] = 0.2
    used, predicted = ka.text_predictions(games)
    assert len(used) == len(games) - 1
    later = (used["sample"] != "train").to_numpy()
    np.testing.assert_allclose(predicted["Kalshi price"][later], ka.prices(used[later], "ko"))


# 3. Kalshi against the bookmakers -----------------------------------------------------------

def test_the_better_market_has_the_lower_loss():
    games = simulate(4000)
    same = ka.kalshi_vs_bookmakers(games).set_index("games")
    assert same.loc["All games", "log_loss_difference"] == pytest.approx(0, abs=1e-12)
    games[[f"closing_odds_{o}" for o in ("home", "draw", "away")]] = 3.0  # bookmakers who know nothing
    games.loc[:999, "ko_age_hours"] = 0.1
    table = ka.kalshi_vs_bookmakers(games).set_index("games")
    assert table.loc["All games", "ci_high"] < 0
    assert table.loc["Kalshi price at most 15 minutes old", "n"] == 1000
    assert table.loc["2025/26", "n"] + table.loc["2026/27", "n"] == 4000


def test_calibration_gap_is_zero_for_fair_prices_and_negative_for_dear_long_shots():
    games = simulate(6000)
    fair = ka.calibration(games)
    assert ((fair["ci_low"] <= 0.01) & (fair["ci_high"] >= -0.01)).all()
    assert fair.groupby("source")["outcomes"].sum().eq(3 * 6000).all()
    flat = 0.7 * ka.prices(games, "ko") + 0.1  # pulls every price towards 1/3: long shots cost too much
    games[["ko_home", "ko_draw", "ko_away"]] = flat
    kalshi = ka.calibration(games).query("source == 'Kalshi'")
    assert kalshi.iloc[0]["gap"] < 0 < kalshi.iloc[-1]["gap"]


# Files ---------------------------------------------------------------------------------------

def test_run_writes_every_table_and_the_chart(tmp_path, monkeypatch):
    monkeypatch.setattr(ka, "load", lambda: with_training_seasons(simulate(900)))
    tables = ka.run(tmp_path)
    assert {p.stem for p in tmp_path.glob("*.csv")} == set(tables)
    assert (tmp_path / "kalshi_reaction.png").exists()


def test_committed_kalshi_results_are_up_to_date(tmp_path):
    if not (RESULTS / "kalshi_reaction.csv").exists():
        pytest.skip("the Kalshi tests have not been run yet; their rules are in docs/plan.md")
    for name in ka.run(tmp_path):
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / f"{name}.csv"), pd.read_csv(RESULTS / f"{name}.csv"), atol=1e-5)

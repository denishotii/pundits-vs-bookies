# Responsible: Herman Dihtenko
import json

import numpy as np
import pandas as pd
import pytest

from pvb.advanced.final_evaluation import _fit_forecasts, _training_rows, load_freeze
from pvb.advanced.kalshi_dataset import (
    LINK_COLUMNS, QUOTE_COLUMNS, load_transfer, normalize_quotes, quote_failures, validate_links,
)
from pvb.advanced.kalshi_experiments import (
    SCHEMA, Paths, _validate_approval, integrity_screen, qualified_cohorts, run_original_kalshi, run_transfer,
)
from pvb.advanced.kalshi_features import chronological_nb
from pvb.advanced.kalshi_models import market_blocks, model_configurations, predict_models
from pvb.advanced.kalshi_reporting import holm, score_cohort
from pvb.advanced.market import CLASS_NAMES, market_probabilities
from pvb.advanced.preprocessing import TFIDF_CONFIG
from pvb.advanced.team_text import side_tfidf


def utc(values):
    return pd.to_datetime(values, utc=True, format="ISO8601")


@pytest.fixture
def quote_inputs():
    quotes = pd.DataFrame([
        ("1", "KXEPLGAME-25AUG16ABCXYZ", "2025-08-16T13:00:00Z", .69, .21, .19, .05, 2),
        ("2", "KXEPLGAME-25AUG17DEFXYZ", "2025-08-17T13:00:00Z", .41, .32, .24, .04, .25),
        ("3", "KXEPLGAME-26AUG16DEFABC", "2026-08-16T13:00:00Z", .16, .21, .66, .03, .25),
    ], columns=[*LINK_COLUMNS, *QUOTE_COLUMNS])
    matches = pd.DataFrame([
        ("1", "E0", "2526", "2025-08-16T14:00:00Z", "2025-08-16T12:45:00Z", "Alpha", "Beta"),
        ("2", "E0", "2526", "2025-08-17T14:00:00Z", "2025-08-17T13:00:00Z", "Gamma", "Beta"),
        ("3", "E0", "2627", "2026-08-16T13:00:00Z", "2026-08-15T12:00:00Z", "Gamma", "Alpha"),
    ], columns=["article_id", "league", "season", "kickoff", "published", "home_team", "away_team"])
    matches = matches.assign(pick_result="H", pick_home_goals=2, pick_away_goals=1,
                             closing_odds_home=1.5, closing_odds_draw=4, closing_odds_away=6)
    return quotes, matches


def test_normalization_and_quote_boundaries(quote_inputs):
    quotes, _ = quote_inputs
    probabilities = normalize_quotes(quotes)
    np.testing.assert_allclose(probabilities[0], np.array([.69, .21, .19]) / 1.09)
    assert probabilities.argmax(axis=1).tolist() == [0, 0, 2]
    assert quote_failures(quotes, max_age=.25)["invalid_age"].tolist() == [True, False, False]


@pytest.mark.parametrize(("column", "value"), [
    ("ko_home", 0), ("ko_draw", np.inf), ("ko_away", np.nan), ("ko_away", 1.01),
    ("ko_max_spread", .0501), ("ko_max_spread", -.01), ("ko_age_hours", 2.001), ("ko_age_hours", -.01),
])
def test_bad_quotes_fail_before_log(quote_inputs, column, value):
    quotes, _ = quote_inputs
    quotes = quotes.astype({"ko_age_hours": float})
    quotes.loc[0, column] = value
    with pytest.raises(ValueError, match="cannot normalize"):
        normalize_quotes(quotes)


@pytest.mark.parametrize("defect", ["duplicate_article", "duplicate_ticker", "missing_article", "league", "date"])
def test_verify_unique_event_and_fixture_alignment(quote_inputs, defect):
    quotes, matches = (table.set_index("article_id") for table in quote_inputs)
    if defect == "duplicate_article":
        quotes = pd.concat((quotes.iloc[:1], quotes))
    elif defect == "duplicate_ticker":
        quotes.loc["2", "event_ticker"] = quotes.loc["1", "event_ticker"]
    elif defect == "missing_article":
        matches = matches.drop("2")
    elif defect == "league":
        matches.loc["2", "league"] = "D1"
    else:
        matches.loc["2", "kickoff"] = "2025-08-22T13:00:00Z"
    with pytest.raises(ValueError):
        validate_links(quotes, matches)


def test_cutoffs_and_price_allowlist(tmp_path, quote_inputs):
    quotes, matches = quote_inputs
    quotes = quotes.assign(pub_home="ignored", post_home="ignored", volume_pub_to_ko="ignored", result="ignored")
    previews = matches[["article_id", "published"]].assign(
        sport="football", title="Preview", text_intro="", text_preview="An upcoming match",
        text_team_news="", text_head_to_head="", text_verdict="", text_other="",
    )
    paths = [tmp_path / f"{name}.csv" for name in ("matches", "previews", "kalshi")]
    for path, frame in zip(paths, (matches, previews, quotes), strict=True):
        frame.to_csv(path, index=False)
    data = load_transfer(*paths)
    assert data.metadata.index.tolist() == ["1", "3"]
    assert data.metadata["prediction_at"].tolist() == list(utc(quotes["kalshi_kickoff"]).iloc[[0, 2]])
    assert data.coverage["article_not_before_kalshi_cutoff"].tolist() == [1, 0]
    assert list(data.kalshi.columns) == list(CLASS_NAMES)
    assert set(data.numerical) == {"pick_home", "pick_draw", "pick_goal_diff"}


def test_integrity_uses_earlier_cutoff_and_preserves_quote_age_cohorts(tmp_path, quote_inputs):
    quotes, matches = quote_inputs
    matches = matches.set_index("article_id").iloc[[0, 2]]
    metadata = matches.assign(kickoff=utc(matches["kickoff"]), published=utc(matches["published"]),
                              prediction_at=utc(quotes.set_index("article_id")["kalshi_kickoff"]).loc[matches.index],
                              ko_age_hours=[2, .25])
    index = pd.MultiIndex.from_product([["closing"], metadata.index], names=["market", "article_id"])
    audit = pd.DataFrame({
        "metadata_status": "verified",
        "timestamp_conflict": "no",
        "confirmed_outcome_information_contamination": "no",
        "potential_post_prediction_content_modification": "no",
    }, index=index)
    sources = pd.DataFrame({
        "article_id": metadata.index, "published": metadata["published"],
        "modified": ["2025-08-16T13:30:00Z", "2026-08-16T13:30:00Z"],
        "site_wide_resave": ["false", "true"],
    })
    path = tmp_path / "dates.csv"
    sources.to_csv(path, index=False)
    screened, reasons = integrity_screen(metadata, audit, path)
    assert screened.tolist() == [False, True]
    assert reasons["additional_vs_closing_B"].tolist() == [True, False]
    assert qualified_cohorts(metadata, screened)["ko_15m_integrity_screened"].tolist() == [False, True]


def test_common_market_scaling_and_catboost_features():
    book = np.array([[.6, .2, .2], [.4, .3, .3], [.2, .3, .5]])
    kalshi = np.array([[.3, .3, .4]])
    picks = np.array([[1, 0, 1], [1, 0, 3], [0, 0, -2], [0, 1, 0]])
    train, held = market_blocks(book, picks, np.arange(3), np.array([3]),
                                {"bookmaker": book[:1], "kalshi": kalshi})
    np.testing.assert_allclose(train["market"].mean(axis=0), np.zeros(3), atol=1e-14)
    np.testing.assert_allclose(held["kalshi"]["book"], np.column_stack((kalshi, np.log(kalshi))))
    assert not np.allclose(held["kalshi"]["market"], held["bookmaker"]["market"])
    np.testing.assert_allclose(held["kalshi"]["market_and_picks"][:, :3], held["kalshi"]["market"])
    np.testing.assert_allclose(held["kalshi"]["market_and_picks"][:, 3:],
                               held["bookmaker"]["market_and_picks"][:, 3:])


@pytest.mark.usefixtures("frozen_versions")
def test_frozen_refit_matches_phase08_and_transfers_deterministically():
    train, valid = np.arange(24), np.arange(24, 27)
    idx = pd.Index([f"match{i}" for i in range(27)])
    rng = np.random.default_rng(42)
    values = rng.uniform(2, 5, (27, 3))
    numerical = pd.DataFrame(values, index=idx, columns=[f"closing_odds_{key}" for key in CLASS_NAMES])
    numerical = numerical.assign(pick_home=np.arange(27) % 3 == 0, pick_draw=np.arange(27) % 3 == 1,
                                 pick_goal_diff=rng.integers(-2, 3, 27))
    left = ["captain contract club"] * 12 + ["supporter sunshine sense"] * 12 + ["vocabularyleak"] * 3
    right = ["report rotation right"] * 14 + ["injury inspector ideals"] * 13
    docs = tuple(pd.Series(content, index=idx) for content in (left, right))
    frozen = load_freeze()
    labels = pd.Series(np.arange(len(train)) % 3, index=idx[train])
    base, _ = _fit_forecasts("closing", frozen["markets"]["closing"], numerical, labels, docs)
    configurations = model_configurations(frozen, 1)
    assert [list(configurations[key]["blocks"].values()) for key in ("F1", "F2", "F3")] == [[.1], [1], [1, 1]]
    assert all(configurations[f"blend_{key}"]["alpha"] == 0 for key in "ABCDE")
    configurations = {key: configurations[key] for key in ("F0", "F1", "F2", "F3")}
    all_book = market_probabilities(numerical, "closing")
    markets = {"bookmaker": all_book[valid], "kalshi": all_book[valid][:, [2, 1, 0]]}
    picks = numerical[["pick_home", "pick_draw", "pick_goal_diff"]].to_numpy(dtype=float)
    training, held = market_blocks(all_book[train], picks, train, valid, markets)
    vocabulary, training["side_tfidf"], held_side = side_tfidf(docs, train, valid)
    assert vocabulary.min_df == TFIDF_CONFIG["min_df"]
    assert "vocabularyleak" not in vocabulary.vocabulary_
    for features in held.values():
        features["side_tfidf"] = held_side
    forecast, _ = predict_models(configurations, training, held, all_book[train], markets, labels, {})
    replay, _ = predict_models(configurations, training, held, all_book[train], markets, labels, {})
    for model in configurations:
        np.testing.assert_allclose(forecast["bookmaker"][model], base[model], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(forecast["kalshi"][model], replay["kalshi"][model])
        assert not np.allclose(forecast["kalshi"][model], forecast["bookmaker"][model])


def test_released_development_cutoff_purges_equality():
    def frames(seasons, prediction, releases, names):
        dates = utc(prediction)
        return pd.DataFrame({"season": seasons, "prediction_at": dates, "kickoff": dates,
                             "outcome_available_at": utc(releases)}, index=names)

    dev = frames(["2122", "2223", "2324", "2425"], ["2021-08-02", "2022-08-02", "2023-08-02", "2025-08-01"],
                 ["2021-08-03", "2022-08-03", "2023-08-03", "2025-08-02"], list("abcd"))
    test = frames(["2526"], ["2025-08-02"], ["2025-08-03"], ["e"])
    check = frames(["2627"], ["2026-08-02"], ["2026-08-03"], ["f"])
    ids, stats = _training_rows(dev, test, check)
    assert ids.tolist() == list("abc")
    assert stats["purged_at_or_after_cutoff"] == 1


def test_nb_training_features_do_not_use_current_or_future_season(monkeypatch):
    from pvb import features

    monkeypatch.setattr(features, "NB_MIN_PREVIEWS", 1)
    n = 7
    cut = utc(["2021-08-01"] * 3 + ["2022-08-01"] * 3 + ["2023-08-01"])
    metadata = pd.DataFrame({"season": ["2122"] * 3 + ["2223"] * 3 + ["2324"], "prediction_at": cut,
                             "outcome_available_at": cut + pd.Timedelta(hours=3)})
    documents = pd.Series(["known baked", "drawn clear", "away fair", "known future", "drawn", "away", "future"])
    labels = pd.Series([0, 1, 2, 0, 1, 2])
    train, valid = np.arange(n - 1), np.array([n - 1])
    earlier, held = chronological_nb(metadata, documents, train, valid, labels)
    changed, later = chronological_nb(metadata, documents, train, valid, pd.Series([0, 1, 2, 2, 0, 1]))
    np.testing.assert_array_equal(earlier, changed)
    np.testing.assert_array_equal(earlier[:3], np.zeros((3, 2)))
    assert not np.allclose(held, later)


def test_same_ids_and_statistics():
    ids = pd.Index(["one", "two", "three"])
    target = pd.Series([0, 1, 2], index=ids)
    frame = pd.DataFrame([[.5, .3, .2], [.25, .6, .15], [.2, .15, .65]], index=ids, columns=CLASS_NAMES)
    forecasts = {market: {model: frame for model in ("F0", "F1", "F2", "F3")} for market in ("bookmaker", "kalshi")}
    metadata = pd.DataFrame({"season": "2526", "kickoff": utc(["2025-08-01", "2025-08-08", "2025-08-15"])}, index=ids)
    tables = score_cohort(target, forecasts, metadata)
    assert tables["metrics"]["matches"].eq(3).all()
    assert tables["classwise"]["f1"].eq(1).all()
    assert tables["confusion"]["matches"].sum() == 24
    assert tables["bootstrap"]["mean_log_loss_difference"].eq(0).all()
    assert set(tables["bootstrap"]["block_days"]) == {7, 14}
    assert holm(pd.Series([.02, .06, .02])).tolist() == pytest.approx([.06, .06, .06])
    forecasts["kalshi"]["F3"] = frame.iloc[::-1]
    with pytest.raises(ValueError, match="exact common fixture IDs"):
        score_cohort(target, forecasts, metadata)


def test_approval_is_required_and_binds_every_digest(tmp_path):
    with pytest.raises(ValueError, match="requires --transfer-approval"):
        run_transfer(Paths(), tmp_path, None)
    with pytest.raises(ValueError, match="Explicit researcher approval"):
        run_original_kalshi(Paths(), tmp_path, None)
    draft = {"status": "proposed", "experiment": SCHEMA, "protocol_sha256": "p",
             "configuration_sha256": "c", "input_sha256": "i", "audit_sha256": "a"}
    path = tmp_path / "approval.json"
    approval = {**draft, "status": "approved", "approved_by": "Synthetic test",
                "approved_at": "2021-01-01T10:00:00Z"}
    for key in ("experiment", "input_sha256", "protocol_sha256", "configuration_sha256", "audit_sha256"):
        path.write_text(json.dumps({**approval, key: "wrong"}), encoding="utf-8")
        with pytest.raises(ValueError, match="exact protocol"):
            _validate_approval(path, draft)
    path.write_text(json.dumps(approval), encoding="utf-8")
    assert _validate_approval(path, draft) == approval


def test_processed_team_orientation_can_be_checked_against_local_raw(tmp_path, quote_inputs):
    from pvb.advanced.kalshi_dataset import verify_raw_orientation

    links, matches = (table.set_index("article_id") for table in quote_inputs)
    kickoff = validate_links(links, matches)
    rows = []
    for article_id, link in links.iterrows():
        fixture = matches.loc[article_id]
        rows.extend({"event_ticker": link["event_ticker"], "outcome_role": role, "outcome_name": name,
                     "kickoff_utc": link["kalshi_kickoff"], "result": "not-read"}
                    for role, name in (("home", fixture.home_team), ("draw", "Draw"), ("away", fixture.away_team)))
    path = tmp_path / "markets.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    verify_raw_orientation(path, links, matches, kickoff)
    rows[0]["outcome_name"], rows[2]["outcome_name"] = rows[2]["outcome_name"], rows[0]["outcome_name"]
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="team orientation"):
        verify_raw_orientation(path, links, matches, kickoff)


def test_synthetic_execution_checks_approval_then_forecasts_then_reads_outcomes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pvb.advanced import kalshi_experiments as runner

    ids = pd.Index(list("abcdef"), name="article_id")
    metadata = pd.DataFrame({
        "season": ["2526"] * 3 + ["2627"] * 3,
        "kickoff": utc(["2025-08-02", "2025-08-09", "2025-08-16", "2026-08-02", "2026-08-09", "2026-08-16"]),
        "ko_age_hours": [.25] * 6,
    }, index=ids)
    coverage = pd.DataFrame({"season": ["2526", "2627"], "matched_input": [3, 3]})
    masks = qualified_cohorts(metadata, pd.Series(True, index=ids))
    configurations = {model: {} for model in ("F0", "F1", "F2", "F3")}
    checks = []
    approved = {"status": "approved", "approved_by": "Synthetic test", "approved_at": "2021-01-01T10:00:00Z",
                "experiment": SCHEMA, "configuration_sha256": "c", "input_sha256": "i"}

    def make_forecasts(*_):
        checks.append("forecast")
        frame = pd.DataFrame(np.tile([.5, .2, .3], (6, 1)), index=ids, columns=CLASS_NAMES)
        models = {name: frame for name in configurations}
        return {"bookmaker": models, "kalshi": models}, {
            "models": {name: {"status": "complete"} for name in models},
        }

    def get_outcomes(*_):
        checks.append("outcomes")
        return pd.Series(np.tile(np.arange(3), 2), index=ids)

    paths = Paths()
    monkeypatch.setattr(runner, "_scope", lambda *_: (
        {}, SimpleNamespace(metadata=metadata), masks, coverage, {}, {}, configurations, approved, {},
    ))
    monkeypatch.setattr(runner, "_forecast_transfer", make_forecasts)
    monkeypatch.setattr(runner, "_read_outcomes", get_outcomes)
    path = tmp_path / "approval.json"
    path.write_text(json.dumps({**approved, "status": "proposed"}), encoding="utf-8")
    with pytest.raises(ValueError, match="exact protocol"):
        run_transfer(paths, tmp_path, path)
    assert checks == []
    path.write_text(json.dumps(approved), encoding="utf-8")
    run_transfer(paths, tmp_path, path)
    assert checks == ["forecast", "outcomes"]
    root = tmp_path / "evaluation"
    assert (root / "calibration.pdf").stat().st_size > 0
    assert (root / "comparisons.png").stat().st_size > 0
    assert "Primary hypothesis and robustness" in (root / "report.md").read_text(encoding="utf-8")
    assert pd.read_csv(root / "metrics.csv")["matches"].eq(3).all()
    assert len(pd.read_csv(root / "coverage.csv")) == 8

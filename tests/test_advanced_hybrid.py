# Responsible: Herman Dihtenko
import json

import numpy as np
import pandas as pd
import pytest

from pvb.advanced.final_evaluation import load_freeze
from pvb.advanced.hybrid_experiments import dictionary_manifest, run_historical
from pvb.advanced.hybrid_models import comparisons, configurations, probability_pools, scores
from pvb.advanced.market import CLASS_NAMES


def test_equal_market_pools_are_normalized_and_symmetric():
    book = np.array([[.6, .2, .2], [.1, .3, .6]])
    kalshi = np.array([[.3, .3, .4], [.2, .5, .3]])
    result = probability_pools(book, kalshi)
    assert np.allclose(result["arithmetic"], [[.45, .25, .30], [.15, .40, .45]])
    geometric = np.sqrt(book * kalshi)
    assert np.allclose(result["geometric"], geometric / geometric.sum(axis=1, keepdims=True))
    for name in result:
        assert np.allclose(result[name], probability_pools(kalshi, book)[name])
    with pytest.raises(ValueError, match="same fixtures"):
        probability_pools(book, kalshi[:1])


@pytest.mark.usefixtures("frozen_versions")
def test_hybrid_configurations_distinguish_tone_and_ablations():
    freeze = load_freeze()
    phase06 = {"market": {"closing": {"selected_penalties": {
        "market_history_picks": {"history": 10.0}, "market_picks_team_minilm": {"team_minilm": 1.0},
    }}}}
    phase07 = {"markets": {"closing": {
        "linear": {"linear_picks_author": {"author": 10.0}},
        "catboost_and_blend": {"E": {"parameters": {"depth": 2}}},
    }}}
    with_tone = configurations(freeze, phase06, phase07, "closing", 10.0, True)
    no_tone = configurations(freeze, phase06, phase07, "closing", 10.0, False)
    assert set(with_tone["H5"]["blocks"]) - set(with_tone["H5_no_denis"]["blocks"]) == {"classical"}
    assert "H5" not in no_tone
    assert "H5_without_tone" in no_tone
    assert no_tone["F3"] == with_tone["F3"]
    assert ("bookmaker/H1_without_tone", "bookmaker/F2") in comparisons(
        {"bookmaker/H1_without_tone", "bookmaker/F2"})
    pool = comparisons({"bookmaker/F0", "kalshi/F0", "arithmetic/F0", "arithmetic/F1", "arithmetic/F3"})
    assert ("arithmetic/F0", "bookmaker/F0") in pool
    assert ("arithmetic/F0", "kalshi/F0") in pool
    assert ("arithmetic/F3", "arithmetic/F1") in pool


def test_scoring_paired_shared_ids_and_bootstrap():
    ids = pd.Index(["a", "b", "c"], name="fixture")
    target = pd.Series([0, 1, 2], index=ids)
    metadata = pd.DataFrame({"season": "2526", "kickoff": pd.date_range("2025-08-03", periods=3, freq="10D",
                                                                      tz="UTC")}, index=ids)
    book = pd.DataFrame([[.5, .25, .25], [.25, .5, .25], [.25, .25, .5]], index=ids, columns=CLASS_NAMES)
    model = pd.DataFrame([[.6, .2, .2], [.2, .6, .2], [.2, .2, .6]], index=ids, columns=CLASS_NAMES)
    predictions = {"bookmaker/F0": book, "bookmaker/F1": model}
    result = scores(target, predictions, metadata)
    assert set(result["bootstrap"]["block_days"]) == {7, 14}
    assert np.allclose(result["bootstrap"]["mean_log_loss_difference"], np.log(.5 / .6))
    assert np.allclose(result["bootstrap"]["relative_improvement_pct"], 100 * np.log(.6 / .5) / -np.log(.5))
    assert set(result["calibration"]["model"]) == {"F0", "F1"}
    with pytest.raises(ValueError, match="ordered fixture IDs"):
        scores(target, {**predictions, "bookmaker/F1": model.iloc[::-1]}, metadata)


def test_historical_gate_precedes_reading_scope(monkeypatch, tmp_path):
    def forbidden(*args):
        pytest.fail("The runner read historical inputs without an approval path")

    monkeypatch.setattr("pvb.advanced.hybrid_experiments._history_scope", forbidden)
    with pytest.raises(ValueError, match="hash-bound historical approval"):
        run_historical(None, tmp_path, None)


def test_mismatched_hash_cannot_reach_historical_scoring(monkeypatch, tmp_path):
    def forbidden(*args):
        pytest.fail("The runner made a forecast or read outcomes with a mismatched approval")

    monkeypatch.setattr("pvb.advanced.hybrid_experiments._historical_forecasts", forbidden)
    monkeypatch.setattr("pvb.advanced.hybrid_experiments._read_outcomes", forbidden)
    monkeypatch.setattr("pvb.advanced.hybrid_experiments._history_scope",
                        lambda *_: ({"input_sha256": "required"}, None, None, None, None, None, None))
    approval = tmp_path / "approval.json"
    approval.write_text(json.dumps({"approved_by": "Reviewer", "approved_at": "2025-01-01T10:00:00+00:00",
                                    "status": "approved", "input_sha256": "different"}), encoding="utf-8")
    with pytest.raises(ValueError, match="exact protocol and input hashes"):
        run_historical(None, tmp_path, approval)


def test_dictionary_absence_and_bad_format(tmp_path):
    path = tmp_path / "inqtabs.txt"
    assert dictionary_manifest(path)["available"] is False
    path.write_text("Entry\tPositiv\tNegativ\nHAPPY\tPositiv\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="11,788-entry"):
        dictionary_manifest(path)
